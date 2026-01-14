# model/moelora.py
import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, List, Optional, Tuple, Union
import logging
import os
import json
import logging
from Ablation.experiment_4.average_gate import AverageGate
from Ablation.experiment_5.multi_gate import MultiGate
from model.gate import DenseGate, SparseGate
from model.experts import LoraExpert
import copy
import signal
import time
import gc
import traceback

# Set NCCL timeout
os.environ["NCCL_TIMEOUT"] = "1800"  # 30 minutes
logger = logging.getLogger(__name__)

def get_actual_model(model):
    """Get the actual model, whether wrapped by DDP or not"""
    return model.module if hasattr(model, "module") else model

def get_unique_module_name(name):
    """Generate unique module name, ensuring modules of the same type in different hierarchies have different names"""
    # Remove possible "module." prefix (added by DDP)
    if name.startswith("module."):
        name = name[7:]
    
    parts = name.split(".")
    if len(parts) >= 3:
        # If module name has layer index, include it
        # e.g.: layers.0.self_attn -> layers_0_self_attn
        return "_".join(parts[-3:])
    elif len(parts) == 2:
        # For two-level structures
        return "_".join(parts)
    else:
        # If not deep enough hierarchy, use full name
        return name.replace(".", "_")

class MOELoraModel(nn.Module):
    """MOELora model implementation."""
    
    # Add weight delta cache
    _weight_delta_cache = {}  # Cache for loaded weight deltas
    
    def __init__(
        self,
        base_model,
        expert_num: int = 8,
        task_num: int = 3,
        task_embedding_dim: int = 64,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        target_modules: List[str] = ["q_proj", "k_proj", "v_proj", "o_proj"],
        gate_type: str = "dense",
        sparse_topk: Optional[int] = None
    ):
        super().__init__()
        self.base_model = base_model
        self.expert_num = expert_num
        self.task_num = task_num
        self.task_embedding_dim = task_embedding_dim
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules
        self.gate_type = gate_type
        
        # 任务嵌入矩阵 E ∈ R^(dT×|T|)，每一列代表一个任务的嵌入向量
        # 注意：为了符合PyTorch的惯例，我们存储其转置 E^T ∈ R^(|T|×dT)
        self.task_embedding = nn.Parameter(torch.Tensor(task_num, task_embedding_dim))
        nn.init.normal_(self.task_embedding, mean=0.0, std=0.01)
        
        # 创建门控网络
       # 创建门控网络
        if gate_type == "dense":
            self.gate = DenseGate(task_embedding_dim, expert_num)
        elif gate_type == "sparse":
            if sparse_topk is None:
                sparse_topk = 2
            if sparse_topk > expert_num:
                raise ValueError(f"sparse_topk ({sparse_topk}) cannot be larger than expert_num ({expert_num})")
            self.gate = SparseGate(task_embedding_dim, expert_num, sparse_topk)
        elif gate_type == "fixed":
            self.gate = DenseGate(task_embedding_dim, expert_num)
        elif gate_type == "average":
            if AverageGate is None:
                raise ValueError("AverageGate not found. Please ensure Ablation/experiment_4/average_gate.py is available.")
            self.gate = AverageGate(expert_num=expert_num)
        elif gate_type == "multi_dense":
            # 定义关键层
            key_layers = [0, 10, 20, 31]
            self.gate = MultiGate(task_embedding_dim, expert_num, key_layers)
        else:
            raise ValueError(f"Unsupported gate type: {gate_type}")
        
        # 找到所有目标模块并替换为MOE LoRA
        self.moe_lora_layers = {}
        self._find_and_replace_modules()
        
        # 冻结基础模型参数
        for param in self.base_model.parameters():
            param.requires_grad = False
            
        # 解冻任务嵌入矩阵
        self.task_embedding.requires_grad = True
        # 解冻门控网络参数
        for param in self.gate.parameters():
            param.requires_grad = True
    
    def _find_and_replace_modules(self):
        """Find all target modules and replace with MOE LoRA."""
        # Define key layers to replace - only select 4 key layers at different depths
        key_layers = [0, 10, 20, 31]  # 1st, 11th, 21st, and last layer
        
        for name, module in self.base_model.named_modules():
            # Add layer check logic
            if any(target_name in name for target_name in self.target_modules):
                # Extract layer index
                layer_idx = -1
                if "layers." in name:
                    try:
                        parts = name.split("layers.")[1].split(".")
                        if parts[0].isdigit():
                            layer_idx = int(parts[0])
                    except:
                        pass
                
                # Only replace key layers
                if layer_idx != -1 and layer_idx not in key_layers:
                    continue  # Skip non-key layers
                
                if isinstance(module, nn.Linear):
                    parent_name = name.rsplit(".", 1)[0]
                    child_name = name.rsplit(".", 1)[1]
                    parent = self.base_model.get_submodule(parent_name)
                    
                    # Output module data type for debugging
                    logger.info(f"Module {name} has dtype: {module.weight.dtype}")
                    
                    # Create MOE LoRA layer
                    moe_lora_layer = MOELoraLayer(
                        module=module,
                        expert_num=self.expert_num,
                        lora_rank=self.lora_rank,
                        lora_alpha=self.lora_alpha,
                        lora_dropout=self.lora_dropout
                    )
                    
                    # Replace the module
                    setattr(parent, child_name, moe_lora_layer)
                    
                    # Keep track of all MOE LoRA layers
                    self.moe_lora_layers[name] = moe_lora_layer
                    
                    logger.info(f"Replaced {name} with MOE LoRA layer")
    
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        task_id: torch.LongTensor,
        **kwargs
    ):
        # 1. 从任务嵌入矩阵E中获取对应任务的嵌入向量ej
        # 注意：由于我们存储的是E的转置，所以直接索引行就相当于获取列
        # task_id: [batch_size]
        # self.task_embedding: [|T|×dT] (实际上是E^T)
        task_id = task_id.to(self.task_embedding.device)
        
        # 获取任务嵌入向量 ej ∈ R^dT
        task_embed = self.task_embedding[task_id]  # [batch_size, dT]
        
        # 2. 通过门控网络计算专家权重 ωj = Softmax(WTej)
        # WT: [N×dT], ej: [batch_size, dT] -> ωj: [batch_size, N]
        expert_weights = self.gate(task_embed)
        
        # 3. 为所有MOE LoRA层设置专家权重
        for layer in self.moe_lora_layers.values():
            layer.set_expert_weights(expert_weights)
        
        # 4. 通过基础模型前向传播
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs
        )
        
        # 5. 添加专家选择信息到输出
        if isinstance(outputs, dict):
            outputs["expert_choices"] = torch.argmax(expert_weights, dim=1)
            outputs["expert_weights"] = expert_weights
        else:
            outputs_dict = outputs.to_dict()
            outputs_dict["expert_choices"] = torch.argmax(expert_weights, dim=1)
            outputs_dict["expert_weights"] = expert_weights
            for key, value in outputs_dict.items():
                setattr(outputs, key, value)
        
        return outputs
    def recover_parameters_for_task(self, task_id, precomputed_deltas_dir=None):
        """
        Recover model parameters for a specific task.
        
        Args:
            task_id (int): Task ID
            precomputed_deltas_dir (str, optional): Directory with precomputed weight delta files. If provided, deltas are loaded directly.
        
        Returns:
            dict: Mapping from original modules to recovered modules
        """
        # Check if task_id is valid
        if task_id < 0 or task_id >= self.task_num:
            raise ValueError(f"Task ID {task_id} out of range [0, {self.task_num-1}]")
            
        # If precomputed delta directory is provided, load delta files directly
        if precomputed_deltas_dir is not None:
            deltas = self.load_precomputed_weight_deltas(task_id, precomputed_deltas_dir)
            
            if not deltas:
                raise ValueError(f"Could not load precomputed weight delta files for task {task_id}")
            
            # Apply deltas to base model weights
            original_modules = {}
            
            for module_name, delta_weight in deltas.items():
                # Get original module
                module = self._find_module(module_name)
                if module is None:
                    continue
                    
                # Save original weights
                original_modules[module_name] = module.weight.data.clone()
                
                # Apply delta to original weights
                module.weight.data = module.weight.data + delta_weight.to(module.weight.device)
            
            return original_modules
        
        # If no precomputed delta directory provided, calculate expert weights for each MOELora layer
        original_modules = {}
        
        # Calculate gate outputs for current task
        gate_outputs = self.compute_gate_outputs_for_task(task_id)
        
        if not gate_outputs:
            raise ValueError(f"Gate output calculation failed for task {task_id}")
        
        # Iterate through all MOELora layers and apply gate outputs
        for name, module in self.named_modules():
            if isinstance(module, MOELoraLayer):
                # Set expert weights
                module_key = name.split('.')[-2]  # Get module name like "q_proj", "k_proj", etc.
                if module_key in gate_outputs:
                    # Save original weights
                    original_modules[name] = module.weight.data.clone()
                    
                    # Set expert weights and trigger weight recalculation
                    module.set_expert_weights(gate_outputs[module_key])
        
        return original_modules
    
    def post_training_process(self, save_dir: str):
        """
        Post-training processing, including precomputing weight deltas.
        
        Args:
            save_dir: Save directory
            
        Returns:
            Directory with precomputed weight deltas
        """
        import os
        import logging
        
        logger = logging.getLogger(__name__)
        
        logger.info("Starting post-training processing")
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Precompute weight deltas for all tasks
        weight_deltas_dir = self.precompute_and_save_weight_deltas(save_dir)
        
        logger.info(f"Post-training processing complete, weight deltas saved to {weight_deltas_dir}")
        
        return weight_deltas_dir
    
    
    # Add method to precompute and save weight deltas to MOELoraModel class
    def precompute_and_save_weight_deltas(self, save_dir: str):
        """
        Precompute weight deltas for each task and save to files.
        
        Uses the formula ΔW = (α/r) · ∑(i=1 to N) ωji · BiAi to calculate weight deltas
        
        Args:
            save_dir: Save directory
        """
        import os
        import torch
        import logging
        import gc
        import time
        import traceback
        
        logger = logging.getLogger(__name__)
        
        # Use the provided save_dir directly as weight_deltas_dir
        weight_deltas_dir = save_dir
        
        # Move model to CPU to avoid GPU memory issues
        logger.info("将模型移至CPU以避免GPU内存问题")
        original_device = next(self.parameters()).device
        self.to("cpu")
        
        try:
            # For each task, compute weight deltas
            for task_id in range(self.task_num):
                task_dir = os.path.join(weight_deltas_dir, f"task_{task_id}")
                os.makedirs(task_dir, exist_ok=True)
                
                logger.info(f"正在预计算任务 {task_id} 的权重差异 ({task_id+1}/{self.task_num})")
                
                try:
                    # Compute gate outputs
                    logger.info(f"计算任务 {task_id} 的门控输出...")
                    gate_outputs = self.compute_gate_outputs_for_task(task_id)
                    
                    if not gate_outputs:
                        logger.error(f"任务 {task_id} 的门控输出计算失败")
                        continue
                    
                    # Collect modules to process
                    modules_to_process = []
                    for name, module in self.named_modules():
                        if isinstance(module, MOELoraLayer):
                            module_name = get_unique_module_name(name)
                            if module_name in gate_outputs:
                                modules_to_process.append((name, module, module_name))
                    
                    total_modules = len(modules_to_process)
                    logger.info(f"任务 {task_id} 需要处理 {total_modules} 个模块")
                    
                    # Process each module individually for memory efficiency
                    for i, (name, module, module_name) in enumerate(modules_to_process):
                        try:
                            logger.info(f"处理模块 {i+1}/{total_modules}: {module_name}")
                            
                            # Get expert weights
                            expert_weights = gate_outputs[module_name]
                            
                            # 输出专家权重分布
                            weights_np = expert_weights[0].detach().cpu().numpy()
                            weights_str = ", ".join([f"{w:.4f}" for w in weights_np])
                            logger.info(f"模块 {module_name} 的专家权重: [{weights_str}]")
                            
                            # Create zero matrix for weight deltas
                            delta_W = torch.zeros_like(module.module.weight.data)
                            
                            # Calculate contribution from each expert and add to delta_W immediately
                            for i, expert in enumerate(module.experts):
                                # Get expert weight for current task
                                weight = expert_weights[0, i].item()
                                
                                # Only calculate for experts with significant contribution (weight > 0.01)
                                if weight > 0.01:
                                    # Efficiently calculate weight deltas
                                    A = expert.lora_A.weight.data.detach().float()  # Convert to float32 to reduce memory
                                    B = expert.lora_B.weight.data.detach().float()  # Convert to float32 to reduce memory
                                    
                                    # Efficiently calculate B·A
                                    BA = torch.matmul(B, A)
                                    
                                    # Accumulate weighted contribution
                                    scaling = module.lora_alpha / module.lora_rank
                                    delta_W += (weight * scaling) * BA
                                    
                                    logger.info(f"专家 {i} 的权重 {weight:.4f}，对delta增加了贡献")
                                    
                                    # Release temporary variables immediately
                                    del A, B, BA
                                    
                                    # Force garbage collection after each expert
                                    if i % 2 == 0:
                                        gc.collect()
                            
                            # Save in half precision to reduce file size
                            delta_file = os.path.join(task_dir, f"{module_name}.pt")
                            torch.save(delta_W.half(), delta_file)  # Save in half precision
                            
                            logger.info(f"已保存模块 {module_name} 的权重差异到 {delta_file}")
                            
                            # Free memory
                            del delta_W
                            gc.collect()
                            
                        except Exception as e:
                            logger.error(f"计算模块 {name} 的权重差异时出错: {e}")
                            logger.error(f"堆栈跟踪: {traceback.format_exc()}")
                            continue
                        
                        # Force garbage collection after every 5 modules
                        if (i + 1) % 5 == 0:
                            gc.collect()
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                    
                    logger.info(f"任务 {task_id} 的权重差异预计算完成")
                    
                except Exception as e:
                    logger.error(f"处理任务 {task_id} 时出错: {e}")
                    logger.error(f"堆栈跟踪: {traceback.format_exc()}")
                    continue
                
                # Force garbage collection between tasks
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # Sleep 2 seconds between tasks
                time.sleep(2)
            
            logger.info(f"所有任务的权重差异预计算完成，已保存到 {weight_deltas_dir}")
            
        except Exception as e:
            logger.error(f"预计算权重差异过程中出错: {e}")
            logger.error(f"堆栈跟踪: {traceback.format_exc()}")
        finally:
            # Restore model to original device
            logger.info(f"将模型恢复到原始设备: {original_device}")
            self.to(original_device)
        
        return weight_deltas_dir

    # Add method to load precomputed weight deltas
    def load_precomputed_weight_deltas(self, task_id: int, deltas_dir: str) -> Dict[str, torch.Tensor]:
        """
        Load precomputed weight deltas.
        
        Args:
            task_id: Task ID
            deltas_dir: Directory with precomputed weight deltas
            
        Returns:
            Dictionary with layer names and weight deltas
        """
        import os
        import logging
        
        logger = logging.getLogger(__name__)
        
        # Check cache to see if already loaded
        cache_key = f"{task_id}_{deltas_dir}"
        if cache_key in self._weight_delta_cache:
            logger.info(f"Using cached weight deltas: task {task_id}")
            return self._weight_delta_cache[cache_key]
        
        # Build task-specific directory path
        task_dir = os.path.join(deltas_dir, f"task_{task_id}")
        
        if not os.path.exists(task_dir):
            logger.error(f"Weight delta directory {task_dir} does not exist")
            return {}
        
        # Load all weight deltas
        weight_deltas = {}
        
        # Look for corresponding delta file for each module
        for name, module in self.named_modules():
            if isinstance(module, MOELoraLayer):
                # Use new function to extract unique module name
                module_name = get_unique_module_name(name)
                
                # Build delta file path
                delta_file = os.path.join(task_dir, f"{module_name}.pt")
                
                if os.path.exists(delta_file):
                    try:
                        # Load weight delta
                        delta_weight = torch.load(delta_file, map_location="cpu")
                        
                        # If saved in half precision, convert back to module's original precision
                        if delta_weight.dtype != module.module.weight.dtype:
                            delta_weight = delta_weight.to(module.module.weight.dtype)
                        
                        weight_deltas[name] = delta_weight
                        logger.info(f"Loaded weight delta for module {module_name}, shape: {delta_weight.shape}, type: {delta_weight.dtype}")
                    except Exception as e:
                        logger.error(f"Error loading weight delta file {delta_file}: {e}")
                else:
                    logger.warning(f"Weight delta file {delta_file} does not exist")
        
        # Save to cache
        self._weight_delta_cache[cache_key] = weight_deltas
        
        logger.info(f"Loaded and cached weight deltas for {len(weight_deltas)} modules")
        return weight_deltas
    
    # Add helper method to compute gate outputs for task
    def compute_gate_outputs_for_task(self, task_id: int) -> Dict[str, torch.Tensor]:
        """
        Compute gate outputs for a specific task.
        
        Args:
            task_id: Task ID
            
        Returns:
            Dictionary with module names and gate outputs
        """
        import logging
        logger = logging.getLogger(__name__)
        
        # Create result dictionary
        gate_outputs = {}
        
        try:
            # Get task embedding
            device = next(self.parameters()).device
            task_embed = self.task_embedding[torch.tensor([task_id], device=device)]
            
            # Get expert weights
            expert_weights = self.gate(task_embed)  # [1, expert_num]
            
            # Set same expert weights for each module
            for name, module in self.named_modules():
                if isinstance(module, MOELoraLayer):
                    module_name = get_unique_module_name(name)
                    gate_outputs[module_name] = expert_weights
            
            return gate_outputs
            
        except Exception as e:
            logger.error(f"Error computing gate outputs for task {task_id}: {e}")
            return {}
    
    # Add method for inference with precomputed weights
    def inference_with_precomputed_weights(
        self,
        task_id: int,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        precomputed_deltas_dir: str,
        **kwargs
    ):
        """
        Perform inference using precomputed weight deltas.
        
        Args:
            task_id: Task ID
            input_ids: Input IDs
            attention_mask: Attention mask
            precomputed_deltas_dir: Directory with precomputed weight deltas
            **kwargs: Other parameters
            
        Returns:
            Model outputs
        """
        import logging
        logger = logging.getLogger(__name__)
        
        logger.info(f"Performing inference for task {task_id} using precomputed weight deltas")
        
        # Get current device
        device = next(self.parameters()).device
        
        # Recover task parameters (apply precomputed weight deltas) - use cache
        original_modules = self.recover_parameters_for_task(task_id, precomputed_deltas_dir)
        
        try:
            # Perform inference
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **kwargs
            )
            
            # Add expert choice information to output for visualization analysis
            # Get expert weights by computing gate outputs for the task
            gate_outputs = self.compute_gate_outputs_for_task(task_id)
            if gate_outputs:
                # Choose weights from first module as representative
                first_key = next(iter(gate_outputs.keys()))
                expert_weights = gate_outputs[first_key]
                
                # Get index of expert with maximum weight
                expert_choices = torch.argmax(expert_weights, dim=1)
                
                # Add to output
                outputs.expert_choices = expert_choices
        
        finally:
            # Restore original weights
            for module_name, original_weight in original_modules.items():
                module = self._find_module(module_name)
                if module is not None:
                    module.weight.data = original_weight
        
        return outputs
    
    def batch_inference_with_precomputed_weights(
        self,
        batch_data: dict,
        precomputed_deltas_dir: str,
        **kwargs
    ):
        """
        Batch inference - process data grouped by task ID for efficiency.
        
        Args:
            batch_data: Dictionary containing input_ids, attention_mask, task_id, etc.
            precomputed_deltas_dir: Directory with precomputed weight deltas
            **kwargs: Other parameters
            
        Returns:
            Dictionary with outputs for each sample
        """
        import logging
        import torch
        logger = logging.getLogger(__name__)
        
        # Get current device
        device = next(self.parameters()).device
        
        # Reorganize input data
        input_ids = batch_data["input_ids"]
        attention_mask = batch_data["attention_mask"]
        task_ids = batch_data["task_id"]
        batch_size = input_ids.size(0)
        
        # Get unique task IDs
        unique_task_ids = torch.unique(task_ids).cpu().numpy()
        
        # Only output detailed information at DEBUG log level
        if logger.level <= logging.DEBUG:
            logger.debug(f"Batch processing {batch_size} samples containing {len(unique_task_ids)} different tasks")
        
        # Create result containers - only return necessary information, exclude logits
        all_outputs = {
            "hidden_states": None,
            "expert_choices": torch.zeros((batch_size,), device=device, dtype=torch.long),
            "expert_weights": torch.zeros((batch_size, self.expert_num), device=device, dtype=torch.float)
        }
        
        # Process by task ID
        for task_id in unique_task_ids:
            # Find sample indices for current task
            task_indices = (task_ids == task_id).nonzero(as_tuple=True)[0]
            
            # Only output detailed information at DEBUG log level
            if logger.level <= logging.DEBUG:
                logger.debug(f"Processing task {task_id}, {len(task_indices)} samples")
            
            # Extract data for current task
            task_input_ids = input_ids[task_indices]
            task_attention_mask = attention_mask[task_indices]
            
            # Recover task parameters (apply precomputed weight deltas) - use cache
            original_modules = self.recover_parameters_for_task(task_id, precomputed_deltas_dir)
            
            try:
                # Perform inference
                outputs = self.base_model(
                    input_ids=task_input_ids,
                    attention_mask=task_attention_mask,
                    **kwargs
                )
                
                # Get gate outputs
                gate_outputs = self.compute_gate_outputs_for_task(task_id)
                expert_weights = None
                
                if gate_outputs:
                    # Choose weights from first module as representative
                    first_key = next(iter(gate_outputs.keys()))
                    expert_weights = gate_outputs[first_key]
                    
                    # For batch_size of 1, expand to actual size
                    if expert_weights.size(0) == 1 and len(task_indices) > 1:
                        expert_weights = expert_weights.expand(len(task_indices), -1)
                        
                    # Get index of expert with maximum weight
                    task_expert_choices = torch.argmax(expert_weights, dim=1)
                    
                    # Save to results
                    all_outputs["expert_choices"][task_indices] = task_expert_choices
                    all_outputs["expert_weights"][task_indices] = expert_weights
                
                # Save hidden states (if first task)
                if all_outputs["hidden_states"] is None and hasattr(outputs, "hidden_states"):
                    all_outputs["hidden_states"] = outputs.hidden_states
                
            finally:
                # Restore original weights
                for module_name, original_weight in original_modules.items():
                    module = self._find_module(module_name)
                    if module is not None:
                        module.weight.data = original_weight
        
        return all_outputs
    
    def _find_module(self, module_name):
        """Find module by specified name"""
        for name, module in self.named_modules():
            if name == module_name:
                return module
        return None

    def save_pretrained(self, save_dir: str):
        """Save the MOE LoRA model."""
        
        logger = logging.getLogger(__name__)
        
        os.makedirs(save_dir, exist_ok=True)
        
        # Save model weights
        torch.save(self.state_dict(), os.path.join(save_dir, "pytorch_model.bin"))
        
        # Save configuration file - ensure all necessary config parameters are saved
        config_dict = {
            "gate_type": self.gate_type,
            "expert_num": self.expert_num,
            "task_num": self.task_num,
            "task_embedding_dim": self.task_embedding_dim,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": self.target_modules,
            "model_name_or_path": getattr(self, "model_name_or_path", None)
        }
        
        # For sparse gating, save topk value
        if self.gate_type == "sparse":
            config_dict["sparse_topk"] = getattr(self.gate, "topk", None)
        
        # Save configuration file
        config_path = os.path.join(save_dir, "moe_lora_config.json")
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)
        
        logger.info(f"MOE-LoRA configuration saved to {config_path}")
        
        # Save expert parameters
        for name, layer in self.moe_lora_layers.items():
            layer_dir = os.path.join(save_dir, f"moe_lora_{name.replace('.', '_')}")
            os.makedirs(layer_dir, exist_ok=True)
            
            # Save each expert
            for i, expert in enumerate(layer.experts):
                torch.save(expert.state_dict(), os.path.join(layer_dir, f"expert_{i}.pt"))
        
        logger.info(f"MOE-LoRA model saved to {save_dir}")
    
    @classmethod
    def from_pretrained(cls, model_path):
        """Load from pretrained model"""
        import os
        import json
        import logging
        
        logger = logging.getLogger(__name__)
        
        # Try to load configuration file
        config_path = os.path.join(model_path, "moe_lora_config.json")
        
        if os.path.exists(config_path):
            # If config file exists, load from it
            with open(config_path, "r") as f:
                config_dict = json.load(f)
            
            # Load base model
            from transformers import LlamaForCausalLM
            base_model_path = config_dict.get("model_name_or_path", "meta-llama/Llama-2-7b-hf")
            base_model = LlamaForCausalLM.from_pretrained(base_model_path)
            
            # Create MOELora model
            model = cls(
                base_model=base_model,
                expert_num=config_dict["expert_num"],
                task_num=config_dict["task_num"],
                task_embedding_dim=config_dict["task_embedding_dim"],
                lora_rank=config_dict["lora_rank"],
                lora_alpha=config_dict["lora_alpha"],
                lora_dropout=config_dict["lora_dropout"],
                target_modules=config_dict["target_modules"],
                gate_type=config_dict["gate_type"],
                sparse_topk=config_dict.get("sparse_topk", None)
            )
            
            # Load model weights
            model_weights_path = os.path.join(model_path, "pytorch_model.bin")
            if os.path.exists(model_weights_path):
                model.load_state_dict(torch.load(model_weights_path, map_location="cpu"))
            else:
                logger.warning(f"Model weights file not found at {model_weights_path}")
            
            return model
        else:
            raise ValueError(f"Config file not found at {config_path}")

class MOELoraLayer(nn.Module):
    """MOE LoRA layer that replaces a Linear layer."""
    
    def __init__(
        self,
        module: nn.Linear,
        expert_num: int,
        lora_rank: int,
        lora_alpha: int,
        lora_dropout: float
    ):
        super().__init__()
        self.module = module
        self.expert_num = expert_num
        self.in_features = module.in_features
        self.out_features = module.out_features
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        
        # Ensure module parameters use float32
        self.dtype = torch.float32
        
        # Calculate rank for each expert
        expert_rank = lora_rank // expert_num
        
        # Create experts
        self.experts = nn.ModuleList([
            LoraExpert(
                in_features=self.in_features,
                out_features=self.out_features,
                rank=expert_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
                dtype=self.dtype  # Use float32
            )
            for _ in range(expert_num)
        ])
        
        # Initialize expert weights
        self.expert_weights = None
        
        # Unified scaling factor
        self.scaling = lora_alpha / lora_rank
    
    # Add weight property accessor
    @property
    def weight(self):
        """Provide access to original module weight"""
        if hasattr(self, 'module') and hasattr(self.module, 'weight'):
            return self.module.weight
        else:
            # Return None instead of raising exception for better error handling
            logger.warning(f"MOELoraLayer cannot access module.weight attribute")
            return None
    
    def set_expert_weights(self, expert_weights: torch.Tensor):
        """Set expert weights for the current forward pass."""
        self.expert_weights = expert_weights
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward implementation for MOELoraLayer.
        
        Formula: h = W₀x + (α/r) · ∑(i=1 to N) ωᵢ · BᵢAᵢx
        
        Args:
            x: Input tensor [batch_size, ...., in_features]
            
        Returns:
            Output tensor [batch_size, ...., out_features]
        """
        # Save original data type for output
        orig_dtype = x.dtype
        
        # Ensure input data type matches model
        if hasattr(self, 'dtype') and self.dtype is not None and x.dtype != self.dtype:
            x = x.to(self.dtype)
        
        # Get batch size
        batch_size = x.size(0)
        
        # Calculate output from original module W₀xⱼ
        original_output = self.module(x)
        
        # If expert weights not set, return original output
        if self.expert_weights is None:
            return original_output
        
        # Ensure expert weights match batch size
        if self.expert_weights.size(0) != batch_size:
            if self.expert_weights.size(0) == 1:
                # If single expert weight, expand to batch size
                self.expert_weights = self.expert_weights.expand(batch_size, -1)
            else:
                raise ValueError(f"Expert weights batch size ({self.expert_weights.size(0)}) does not match input batch size ({batch_size})")
        
        # Ensure expert weights match model data type
        if self.expert_weights.dtype != self.dtype:
            weights = self.expert_weights.to(self.dtype)
        else:
            weights = self.expert_weights
        
        # Initialize weighted sum
        weighted_sum = torch.zeros_like(original_output)
        
        # Process each expert and accumulate weighted outputs
        for i, expert in enumerate(self.experts):
            # Get expert weight for current expert
            expert_weight = weights[:, i:i+1]  # [batch_size, 1]
            
            # Apply LoRA expert
            expert_output = expert(x)  # [batch_size, ..., out_features]
            
            # Add weighted expert output to sum
            # Reshape expert_weight to match expert_output dimensions
            weight_shape = [batch_size] + [1] * (len(expert_output.shape) - 2) + [1]
            expert_weight = expert_weight.view(*weight_shape)
            
            weighted_sum += expert_weight * expert_output
        
        # Apply scaling factor (α/r) and add to original output
        result = original_output + weighted_sum * self.scaling
        
        # Ensure output data type matches input
        if result.dtype != orig_dtype:
            result = result.to(orig_dtype)
        
        return result
        
        