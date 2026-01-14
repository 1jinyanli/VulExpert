# training/trainer.py
import os
import json
import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple, Union

from evaluation.metrics import compute_metrics
from utils.distributed_utils import is_distributed, is_main_process, get_rank, get_world_size, synchronize, reduce_dict
from model.moelora import get_actual_model

logger = logging.getLogger(__name__)

class MOELoraTrainer:
    """Trainer for MOELora model."""
    
    def __init__(
        self,
        model,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        test_dataloader: Optional[DataLoader] = None,
        optimizer = None,
        scheduler = None,
        config = None,
        device: Optional[torch.device] = None,
        output_dir: str = "outputs",
        fp16_scaler = None
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.output_dir = output_dir
        self.fp16_scaler = fp16_scaler
        
        # 添加num_epochs属性
        self.num_epochs = 40  # 默认值
        
        # Modify autocast initialization method
        self.amp_dtype = torch.float16 if fp16_scaler is not None else torch.float32
        self.autocast_context = torch.amp.autocast(device_type='cuda', dtype=self.amp_dtype)
        
        # Ensure model parameters are float32
        if next(self.model.parameters()).dtype != torch.float32:
            self.model = self.model.to(torch.float32)
        
        # Check if model is on the correct device
        if next(self.model.parameters()).device != self.device:
            self.model = self.model.to(self.device)
        
        # Create output directories
        if is_main_process():
            os.makedirs(os.path.join(output_dir, "train_outputs"), exist_ok=True)
            os.makedirs(os.path.join(output_dir, "valid_outputs"), exist_ok=True)
            os.makedirs(os.path.join(output_dir, "test_outputs"), exist_ok=True)
            os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)
        
        # Set up distributed training
        self.is_distributed = is_distributed()
        self.world_size = get_world_size()
        self.local_rank = get_rank()
        
        # If distributed training, wrap model with DistributedDataParallel
        if self.is_distributed:
            # First get the actual model
            actual_model = get_actual_model(self.model)
            
            # Save original attributes
            if hasattr(actual_model, 'moe_lora_model'):
                self._original_moe_lora_model = actual_model.moe_lora_model
            if hasattr(actual_model, 'classifier_head'):
                self._original_classifier_head = actual_model.classifier_head
            elif hasattr(actual_model, 'classifier'):  # Compatible with old code
                self._original_classifier_head = actual_model.classifier
                logger.info("Renaming classifier to classifier_head")
            
            # Wrap with DDP
            self.model = nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=False  # Changed from True to False
            )
            logger.info(f"Model wrapped with DistributedDataParallel on rank {self.local_rank}")
            
            # Restore attributes
            actual_model = get_actual_model(self.model)
            if hasattr(self, '_original_moe_lora_model'):
                actual_model.moe_lora_model = self._original_moe_lora_model
                logger.info("Restored moe_lora_model attribute ✓")
            if hasattr(self, '_original_classifier_head'):
                actual_model.classifier_head = self._original_classifier_head
                logger.info("Restored classifier_head attribute ✓")
        
        # Get model instance - using get_actual_model function to ensure correct attribute access regardless of DDP wrapping
        actual_model = get_actual_model(self.model)
        if is_main_process():
            logger.info(f"Model type: {type(actual_model).__name__}")
            
            # Record model attributes
            model_attrs = [attr for attr in dir(actual_model) if not attr.startswith('_')]
            logger.info(f"Model attributes list: {model_attrs}")
            
            # Check moe_lora_model attribute
            if hasattr(actual_model, 'moe_lora_model'):
                logger.info("Model has moe_lora_model attribute ✓")
            else:
                logger.warning("Model doesn't have moe_lora_model attribute ✗")
                # Add a harmless empty implementation to prevent subsequent errors
                from types import SimpleNamespace
                actual_model.moe_lora_model = SimpleNamespace()
                # Add necessary methods
                actual_model.moe_lora_model.post_training_process = lambda x: x
                logger.info("Added empty moe_lora_model implementation")
            
            # Check classifier_head attribute
            if hasattr(actual_model, 'classifier_head'):
                logger.info("Model has classifier_head attribute ✓")
            else:
                logger.warning("Model doesn't have classifier_head attribute ✗")
                # Add a harmless empty implementation to prevent subsequent errors
                from types import SimpleNamespace
                actual_model.classifier_head = SimpleNamespace()
                actual_model.classifier_head.state_dict = lambda: {}
                logger.info("Added empty classifier_head implementation")
        
        # Initialize training state
        self.global_step = 0
        self.best_val_metric = 0.0
        
        # Add early stopping parameters
        self.best_val_loss = float('inf')
        self.patience = 3  # Number of epochs to wait before early stopping
        self.patience_counter = 0
        self.min_delta = 0.001  # Minimum change in validation loss to qualify as an improvement
        
        # Add gradient clipping value
        self.max_grad_norm = 1.0
        
        logger.info(f"Trainer initialized with device={self.device}, fp16={self.fp16_scaler is not None}, "
                    f"distributed={self.is_distributed}, world_size={self.world_size}, rank={self.local_rank}")
    
    def train(self, num_epochs: int, resume_checkpoint: Optional[str] = None):
        """Train the model."""
        # 更新num_epochs
        self.num_epochs = num_epochs
        
        # If resume checkpoint path is provided, try to resume training
        if resume_checkpoint:
            self.resume_from_checkpoint(resume_checkpoint)
        
        # Set model to training mode
        self.model.train()
        
        # Track best model
        best_val_metric = self.best_val_metric  # Use instance variable instead of local variable
        best_model_path = None
        
        # Training loop
        for epoch in range(num_epochs):
            # Track current epoch
            self.current_epoch = epoch
            
            if is_main_process():
                logger.info(f"Epoch {epoch+1}/{num_epochs}")
            
            # Set epoch for distributed sampler
            if self.is_distributed and hasattr(self.train_dataloader.sampler, "set_epoch"):
                self.train_dataloader.sampler.set_epoch(epoch)
            
            # Train for one epoch
            epoch_loss = self._train_epoch()
            
            # Synchronize before evaluation
            synchronize()
            
            # Evaluate after each epoch
            if self.val_dataloader is not None:
                if is_main_process():
                    logger.info(f"Evaluating after epoch {epoch+1}")
                val_metrics, _ = self.evaluate(self.val_dataloader, split="valid")
                val_metric = val_metrics["f1"]
                
                if val_metric > best_val_metric:
                    best_val_metric = val_metric
                    
                    # Only save model state on main process
                    if is_main_process():
                        # Save best model
                        best_model_path = os.path.join(self.output_dir, "checkpoints", "best_model")
                        self.save_checkpoint(best_model_path)
                        logger.info(f"Saved best model to {best_model_path}")
                        
                        # Update best validation metric
                        self.best_val_metric = best_val_metric
                        logger.info(f"New best validation F1: {best_val_metric:.4f}")
            
            # Save model every 30 epochs or at the last epoch (reduced frequency to save disk space)
            if is_main_process() and ((epoch + 1) % 30 == 0 or epoch == num_epochs - 1):
                epoch_model_path = os.path.join(self.output_dir, "checkpoints", f"epoch_{epoch+1}")
                self.save_checkpoint(epoch_model_path)
                logger.info(f"Saved epoch {epoch+1} model to {epoch_model_path}")
        
        # Calculate final metrics on test set if available
        if self.test_dataloader is not None:
            if is_main_process():
                logger.info("Evaluating on test set using best model")
            
            # 保存当前模型状态以便稍后恢复
            if is_main_process():
                logger.info("Saving current model state before loading best model")
                current_model_path = os.path.join(self.output_dir, "checkpoints", "final_model_temp")
                self.save_checkpoint(current_model_path)
            
            # 同步进程
            synchronize()
            
            # 加载最佳模型
            if best_model_path:
                if is_main_process():
                    logger.info(f"Loading best model from {best_model_path}")
                self.resume_from_checkpoint(best_model_path)
            else:
                if is_main_process():
                    logger.warning("No best model path found, using current model for testing")
            
            # 同步进程
            synchronize()
            
            # 清理GPU内存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # 使用最佳模型进行测试
            test_metrics = self.evaluate(self.test_dataloader, split="test")
            if is_main_process():
                logger.info(f"Test metrics: {test_metrics}")
        
        if is_main_process():
            logger.info("Training completed, starting post-processing...")
            
            # Get model instance - using get_actual_model function
            actual_model = get_actual_model(self.model)
            
            # Create weight deltas directory
            weight_deltas_dir = os.path.join(self.output_dir, "weight_deltas")
            os.makedirs(weight_deltas_dir, exist_ok=True)
            
            # Call model's post-processing method
            if hasattr(actual_model, 'moe_lora_model'):
                try:
                    # Check if it's our placeholder implementation
                    if hasattr(actual_model.moe_lora_model, 'post_training_process') and callable(actual_model.moe_lora_model.post_training_process):
                        # Check if it's the default lambda function (placeholder implementation)
                        if actual_model.moe_lora_model.post_training_process.__code__.co_code == (lambda x: x).__code__.co_code:
                            logger.warning("moe_lora_model.post_training_process is a placeholder implementation, weight delta calculation will be skipped")
                        else:
                            logger.info(f"Starting precomputation of weight deltas and saving to {weight_deltas_dir}")
                            actual_model.moe_lora_model.post_training_process(weight_deltas_dir)
                            logger.info("Weight delta precomputation completed ✓")
                    else:
                        logger.warning("moe_lora_model does not have post_training_process method or it is not callable")
                except Exception as e:
                    logger.error(f"Error occurred during post_training_process execution: {e}")
                    import traceback
                    logger.error(traceback.format_exc())
            else:
                logger.warning("Model does not have moe_lora_model attribute, cannot perform post-processing")
            
            # Create a file pointing to the weight deltas directory in the best model directory
            best_model_path = os.path.join(self.output_dir, "checkpoints", "best_model")
            # Ensure the best model directory exists
            os.makedirs(best_model_path, exist_ok=True)
            with open(os.path.join(best_model_path, "weight_deltas_path.txt"), "w") as f:
                f.write(os.path.abspath(weight_deltas_dir))
            logger.info(f"Added weight deltas path file in the best model directory")
        
        return best_val_metric
            
    def _train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        # 在训练开始时检查参数
        model_instance = get_actual_model(self.model)
        
        # 1. 检查参数是否在优化器中
        optimizer_params = set()
        for param_group in self.optimizer.param_groups:
            for param in param_group['params']:
                optimizer_params.add(param)
                
        # 检查任务嵌入
        task_embedding = model_instance.moe_lora_model.task_embedding
        if task_embedding in optimizer_params:
            logger.info("Task embedding is in optimizer ✓")
        else:
            logger.warning("Task embedding is NOT in optimizer ✗")
            
        # 检查门控网络参数
        gate_wt = model_instance.moe_lora_model.gate.WT
        if gate_wt in optimizer_params:
            logger.info("Gate WT is in optimizer ✓")
        else:
            logger.warning("Gate WT is NOT in optimizer ✗")
            
        # 打印参数的requires_grad状态
        logger.info(f"Task embedding requires_grad: {task_embedding.requires_grad}")
        logger.info(f"Gate WT requires_grad: {gate_wt.requires_grad}")
        
        # 收集专家选择和任务ID信息
        all_expert_choices = []
        all_task_ids = []
        all_expert_weights = []
        all_sample_ids = []
        all_sample_details = {}
        
        # 保存这些变量到实例中，供_generate_expert_heatmap使用
        self.collected_expert_choices = []
        self.collected_task_ids = []
        self.collected_expert_weights = []
        self.collected_sample_ids = []
        
        # Use tqdm to display progress
        progress_bar = tqdm(
            enumerate(self.train_dataloader),
            total=len(self.train_dataloader),
            desc="Training",
            disable=not is_main_process()
        )
        
        for step, batch in enumerate(progress_bar):
            # Move batch to device and handle tuple format
            if isinstance(batch, tuple):
                # 我们收到的是 (int, dict) 格式
                _, batch_dict = batch  # 忽略第一个整数值，直接使用字典
                batch = batch_dict  # batch_dict已经包含了所有需要的数据
            
            # Move tensors to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}
            
            # Get labels
            labels = batch.pop("labels")
            
            # Prepare model inputs
            model_inputs = {
                "input_ids": batch["input_ids"],
                "attention_mask": batch["attention_mask"],
                "task_id": batch["task_id"]
            }
            
            # Clear gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(**model_inputs)
            
            # Calculate task loss (cross entropy)
            logits = outputs["logits"]
            loss_fct = nn.CrossEntropyLoss()
            classification_loss = loss_fct(logits.view(-1, 2), labels.view(-1))
            
            # 添加辅助损失来训练门控网络
            expert_weights = outputs.get("expert_weights", None)
            if expert_weights is not None:
                # 计算当前温度（从1.0逐渐降低到0.1）
                current_epoch = self.current_epoch
                total_epochs = self.num_epochs
                temperature = max(1.0 * (1 - current_epoch / total_epochs), 0.1)
                
                # 1. 熵正则化损失：根据温度动态调整目标分布
                expert_num = expert_weights.size(-1)
                # 目标分布从均匀(1/N)逐渐变为集中(0.9)
                main_weight = min(0.9, 1.0/expert_num + (0.9 - 1.0/expert_num) * (1 - temperature))
                other_weight = (1 - main_weight) / (expert_num - 1)
                
                target_dist = torch.ones_like(expert_weights) * other_weight
                max_indices = torch.argmax(expert_weights, dim=-1)
                target_dist.scatter_(1, max_indices.unsqueeze(-1), main_weight)
                entropy_loss = F.kl_div(expert_weights.log(), target_dist, reduction='batchmean')
                
                # 2. 负载均衡损失：权重随温度变化
                expert_usage = expert_weights.mean(dim=0)  # [expert_num]
                ideal_usage = torch.ones_like(expert_usage) / expert_usage.size(0)
                load_balance_loss = F.kl_div(expert_usage.log(), ideal_usage, reduction='sum')
                
                # 3. 任务分离损失：权重随温度变化
                task_ids = batch["task_id"]
                unique_tasks = torch.unique(task_ids)
                task_expert_usage = torch.zeros(len(unique_tasks), expert_num, device=self.device)
                
                for i, task_id in enumerate(unique_tasks):
                    task_mask = (task_ids == task_id)
                    task_weights = expert_weights[task_mask]
                    task_expert_usage[i] = task_weights.mean(dim=0)
                
                # 计算任务间的专家使用相似度
                task_sim = torch.matmul(task_expert_usage, task_expert_usage.t())
                mask = ~torch.eye(len(unique_tasks), dtype=torch.bool, device=self.device)
                separation_loss = task_sim[mask].mean()
                
                # 根据温度动态调整损失权重
                gate_loss = (
                    0.05 * entropy_loss +        # 适中的熵损失权重
                    0.05 * load_balance_loss +   # 适中的负载均衡权重
                    0.05 * separation_loss       # 适中的任务分离权重
                )
                loss = classification_loss + gate_loss
                
                # 记录各项损失和温度信息
                if step % 100 == 0:
                    logger.info(f"\nTraining progress:")
                    logger.info(f"Epoch: {current_epoch}/{total_epochs}, Temperature: {temperature:.4f}")
                    logger.info(f"Target main weight: {main_weight:.4f}, other weight: {other_weight:.4f}")
                    logger.info(f"\nLoss components:")
                    logger.info(f"Classification loss: {classification_loss.item():.4f}")
                    logger.info(f"Entropy loss: {entropy_loss.item():.4f} (weight: {(0.05):.4f})")
                    logger.info(f"Load balance loss: {load_balance_loss.item():.4f} (weight: {(0.05):.4f})")
                    logger.info(f"Separation loss: {separation_loss.item():.4f} (weight: {(0.05):.4f})")
                    logger.info(f"Total loss: {loss.item():.4f}")
                    
                    # 添加专家使用统计
                    with torch.no_grad():
                        task_expert_stats = {}
                        for i, task_id in enumerate(unique_tasks):
                            task_mask = (task_ids == task_id)
                            task_weights = expert_weights[task_mask]
                            task_mean = task_weights.mean(dim=0)
                            top2_values, top2_indices = task_mean.topk(2)
                            task_expert_stats[int(task_id.item())] = {
                                "primary": int(top2_indices[0].item()),
                                "primary_weight": float(top2_values[0].item()),
                                "secondary": int(top2_indices[1].item()),
                                "secondary_weight": float(top2_values[1].item())
                            }
                        logger.info(f"Task expert usage: {task_expert_stats}")
            else:
                loss = classification_loss
            
            # Backward pass
            if self.fp16_scaler is not None:
                self.fp16_scaler.scale(loss).backward()
                self.fp16_scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                # 在backward之后，optimizer.step之前检查梯度
                if step % 100 == 0:
                    logger.info("\nGradient check after backward:")
                    if task_embedding.grad is not None:
                        logger.info(f"Task embedding grad norm: {task_embedding.grad.norm().item()}")
                        # 添加梯度分布信息
                        grad_abs = task_embedding.grad.abs()
                        logger.info(f"Task embedding grad stats: min={grad_abs.min().item():.6f}, "
                                  f"max={grad_abs.max().item():.6f}, mean={grad_abs.mean().item():.6f}")
                    else:
                        logger.warning("Task embedding has no gradient!")
                        
                    if gate_wt.grad is not None:
                        logger.info(f"Gate WT grad norm: {gate_wt.grad.norm().item()}")
                        # 添加梯度分布信息
                        grad_abs = gate_wt.grad.abs()
                        logger.info(f"Gate WT grad stats: min={grad_abs.min().item():.6f}, "
                                  f"max={grad_abs.max().item():.6f}, mean={grad_abs.mean().item():.6f}")
                    else:
                        logger.warning("Gate WT has no gradient!")
                
                self.fp16_scaler.step(self.optimizer)
                self.fp16_scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                # 在backward之后，optimizer.step之前检查梯度
                if step % 100 == 0:
                    logger.info("\nGradient check after backward:")
                    if task_embedding.grad is not None:
                        logger.info(f"Task embedding grad norm: {task_embedding.grad.norm().item()}")
                        # 添加梯度分布信息
                        grad_abs = task_embedding.grad.abs()
                        logger.info(f"Task embedding grad stats: min={grad_abs.min().item():.6f}, "
                                  f"max={grad_abs.max().item():.6f}, mean={grad_abs.mean().item():.6f}")
                    else:
                        logger.warning("Task embedding has no gradient!")
                        
                    if gate_wt.grad is not None:
                        logger.info(f"Gate WT grad norm: {gate_wt.grad.norm().item()}")
                        # 添加梯度分布信息
                        grad_abs = gate_wt.grad.abs()
                        logger.info(f"Gate WT grad stats: min={grad_abs.min().item():.6f}, "
                                  f"max={grad_abs.max().item():.6f}, mean={grad_abs.mean().item():.6f}")
                    else:
                        logger.warning("Gate WT has no gradient!")
                
                self.optimizer.step()
            
            # 在optimizer.step之后检查参数是否更新
            if step % 100 == 0:
                logger.info("\nParameter check after optimization:")
                logger.info(f"Task embedding norm: {task_embedding.norm().item()}")
                logger.info(f"Gate WT norm: {gate_wt.norm().item()}")
            
            # Get predictions
            predictions = torch.argmax(logits, dim=-1)
            
            # Collect expert choice information
            if 'expert_choices' in outputs:
                batch_expert_choices = outputs['expert_choices'].cpu().numpy().tolist()
                batch_task_ids = batch["task_id"].cpu().numpy().tolist()
                batch_expert_weights = outputs['expert_weights'].cpu().detach().numpy().tolist() if 'expert_weights' in outputs else None
                
                for sample_idx in range(len(batch_expert_choices)):
                    sample_id = f"batch_{step}_sample_{sample_idx}"
                    # 更新全局列表
                    all_expert_choices.append(batch_expert_choices[sample_idx])
                    all_task_ids.append(batch_task_ids[sample_idx])
                    all_sample_ids.append(sample_id)
                    if batch_expert_weights:
                        all_expert_weights.append(batch_expert_weights[sample_idx])
                    
                    # 同时更新实例变量
                    self.collected_expert_choices.append(batch_expert_choices[sample_idx])
                    self.collected_task_ids.append(batch_task_ids[sample_idx])
                    self.collected_sample_ids.append(sample_id)
                    if batch_expert_weights:
                        self.collected_expert_weights.append(batch_expert_weights[sample_idx])
                    
                    # 保存样本的详细信息
                    all_sample_details[sample_id] = {
                        "task_id": batch_task_ids[sample_idx],
                        "expert_choice": batch_expert_choices[sample_idx],
                        "expert_weights": batch_expert_weights[sample_idx] if batch_expert_weights else None,
                        "label": labels[sample_idx].item(),
                        "prediction": predictions[sample_idx].item(),
                        "logits": logits[sample_idx].cpu().tolist()
                    }
            
            # Update total loss
            total_loss += loss.item()
            
            # Update progress bar
            progress_bar.set_postfix({
                "loss": total_loss / (step + 1),
            })
            
            # Save detailed batch data to train_details directory
            if step % 100 == 0:
                self._save_detailed_batch_data(
                    batch=batch,
                    outputs=outputs,
                    logits=logits,
                    labels=labels,
                    loss=loss.item(),
                    split="train"
                )
            
            # Update learning rate scheduler
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Update global step
            self.global_step += 1
        
        # 保存专家使用情况数据到train_outputs目录
        if is_main_process():
            output_dir = os.path.join(self.output_dir, "train_outputs")
            os.makedirs(output_dir, exist_ok=True)
            
            # 1. 保存专家使用数据
            expert_usage_data = {
                "expert_choices": all_expert_choices,
                "task_ids": all_task_ids,
                "expert_weights": all_expert_weights,
                "sample_ids": all_sample_ids,
                "sample_details": all_sample_details
            }
            expert_usage_path = os.path.join(output_dir, f"expert_usage_data_train_epoch_{self.current_epoch}.json")
            with open(expert_usage_path, "w") as f:
                json.dump(expert_usage_data, f, indent=2)
            logger.info(f"保存专家使用数据到 {expert_usage_path}")
            
            # 2. 生成并保存专家使用热力图和相关数据
            try:
                import matplotlib.pyplot as plt
                import numpy as np
                
                # 创建图表
                plt.figure(figsize=(14, 8))
                
                # 获取唯一的任务ID
                unique_task_ids = np.unique(all_task_ids)
                expert_num = len(all_expert_weights[0]) if all_expert_weights else 8
                
                # 计算每个任务的专家权重平均值
                weight_matrix = np.zeros((len(unique_task_ids), expert_num))
                for i, task_id in enumerate(unique_task_ids):
                    task_mask = np.array(all_task_ids) == task_id
                    task_weights = np.array([w for w, m in zip(all_expert_weights, task_mask) if m])
                    if len(task_weights) > 0:
                        weight_matrix[i] = task_weights.mean(axis=0)
                
                # 设置颜色
                colors = plt.cm.viridis(np.linspace(0, 1, expert_num))
                
                # 创建x轴位置
                x = np.arange(len(unique_task_ids))
                width = 0.8
                
                # 绘制堆叠条形图
                bottom = np.zeros(len(unique_task_ids))
                for i in range(expert_num):
                    plt.bar(x, weight_matrix[:, i], bottom=bottom, width=width, 
                           label=f'Expert {i}', color=colors[i], edgecolor='white')
                    bottom += weight_matrix[:, i]
                
                # 设置图表标签
                plt.xlabel('Task ID')
                plt.ylabel('Expert Weight')
                plt.title(f'Expert Weight Distribution Per Task - Epoch {self.current_epoch}')
                plt.xticks(x, [f'Task {int(tid)}' for tid in unique_task_ids])
                plt.legend(loc='upper right')
                plt.ylim(0, 1.05)
                
                # 添加权重数值标签
                for task_idx in range(len(unique_task_ids)):
                    bottom = 0
                    for expert_idx in range(expert_num):
                        weight = weight_matrix[task_idx, expert_idx]
                        if weight > 0.05:  # 只显示权重大于5%的标签
                            plt.text(task_idx, bottom + weight/2, f"{weight:.2f}", 
                                    ha='center', va='center', color='white', fontweight='bold')
                        bottom += weight
                
                plt.tight_layout()
                
                # 保存图表
                weights_path = os.path.join(output_dir, f"expert_weights_train_epoch_{self.current_epoch}.png")
                plt.savefig(weights_path, dpi=300, bbox_inches='tight')
                logger.info(f"保存专家权重分布图到 {weights_path}")
                
                # 关闭图表
                plt.close()
                
            except Exception as e:
                logger.error(f"生成专家权重分布图时出错: {e}")
                import traceback
                logger.error(traceback.format_exc())
            
            # 3. 保存门控网络参数
            model_instance = get_actual_model(self.model)
            if hasattr(model_instance, 'moe_lora_model') and hasattr(model_instance.moe_lora_model, 'gate'):
                gate_params = {}
                for name, param in model_instance.moe_lora_model.gate.named_parameters():
                    gate_params[name] = param.data.norm().item()
                
                gate_params_path = os.path.join(output_dir, f"gate_params_train_epoch_{self.current_epoch}.json")
                with open(gate_params_path, "w") as f:
                    json.dump(gate_params, f, indent=2)
                logger.info(f"保存门控网络参数到 {gate_params_path}")
            
            # 4. 保存模型权重矩阵
            try:
                weight_matrix = self._compute_model_weight_matrix(model_instance)
                if weight_matrix is not None:
                    weight_matrix_path = os.path.join(output_dir, f"model_weight_matrix_train_epoch_{self.current_epoch}.json")
                    with open(weight_matrix_path, "w") as f:
                        json.dump(weight_matrix.tolist(), f, indent=2)
                    logger.info(f"保存模型权重矩阵到 {weight_matrix_path}")
            except Exception as e:
                logger.warning(f"保存模型权重矩阵时出错: {e}")
        
        return total_loss / len(self.train_dataloader)

    def _compute_model_weight_matrix(self, model_instance):
        """计算模型权重矩阵"""
        if not hasattr(model_instance, 'moe_lora_model'):
            return None
        
        try:
            # 获取任务数量和专家数量
            task_num = model_instance.moe_lora_model.task_num
            expert_num = model_instance.moe_lora_model.expert_num
            
            # 初始化权重矩阵
            weight_matrix = torch.zeros((task_num, expert_num), device=self.device)
            
            # 对每个任务计算专家权重
            for task_id in range(task_num):
                # 创建任务ID张量
                task_tensor = torch.tensor([task_id], device=self.device)
                # 获取任务嵌入向量
                task_embed = model_instance.moe_lora_model.task_embedding[task_tensor]
                # 计算专家权重
                expert_weights = model_instance.moe_lora_model.gate(task_embed)
                # 保存到矩阵
                weight_matrix[task_id] = expert_weights[0]
            
            return weight_matrix.detach().cpu()
        except Exception as e:
            logger.warning(f"计算模型权重矩阵时出错: {e}")
            return None

    def evaluate(self, dataloader, split="val"):
        """Evaluate the model."""
        import signal
        import time
        import gc
        import traceback
        
        # Set up timeout handling
        class TimeoutException(Exception):
            pass
        
        def timeout_handler(signum, frame):
            raise TimeoutException("Evaluation process timed out, possible performance issue")
        
        # Set timeout (seconds) - can be adjusted as needed
        timeout = 600  # 10 minutes
        
        # Register signal handler
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout)
        
        try:
            # Set model to evaluation mode
            self.model.eval()
            
            # Get actual model
            actual_model = get_actual_model(self.model)
            if is_main_process():
                logger.info(f"Evaluation model type: {type(actual_model).__name__}")
                
                # Check model attributes
                if hasattr(actual_model, 'moe_lora_model'):
                    logger.info("Model has moe_lora_model attribute during evaluation")
                else:
                    logger.warning("Model doesn't have moe_lora_model attribute during evaluation")
            
            all_predictions = []
            all_labels = []
            all_expert_choices = []  # Record expert choices
            all_task_ids = []  # Record task IDs
            error_samples = []  # Record prediction errors
            
            # Create detailed output directory
            eval_details_dir = os.path.join(self.output_dir, f"{split}_details")
            if is_main_process():
                os.makedirs(eval_details_dir, exist_ok=True)
            
            # Use tqdm to display progress
            with torch.no_grad():
                for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Evaluating on {split}")):
                    # Move data to device, but exclude labels
                    inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                              for k, v in batch.items() if k != "labels"}
                    
                    # Get labels but don't pass to model
                    labels = batch["labels"].to(self.device)
                    task_ids = batch["task_id"].to(self.device)
                    
                    # Forward pass (without labels)
                    outputs = self.model(**inputs)
                    
                    # Get prediction results
                    logits = outputs["logits"]
                    predictions = torch.argmax(logits, dim=-1)
                    
                    # Save detailed input/output data to {split}_details directory
                    if is_main_process():
                        self._save_detailed_batch_data(
                            batch=batch,
                            outputs=outputs,
                            logits=logits,
                            labels=labels,
                            split=split
                        )
                    
                    # Collect expert choice information
                    if 'expert_choices' in outputs:
                        all_expert_choices.extend(outputs['expert_choices'].cpu().numpy())
                    
                    # Collect predictions and labels
                    all_predictions.extend(predictions.cpu().numpy().tolist())
                    all_labels.extend(labels.cpu().numpy().tolist())
                    all_task_ids.extend(task_ids.cpu().numpy().tolist())
                    
                    # Record error samples
                    for i, (pred, label) in enumerate(zip(predictions, labels)):
                        if pred != label:
                            error_samples.append({
                                "input_ids": batch["input_ids"][i].cpu().numpy().tolist(),
                                "prediction": pred.item(),
                                "label": label.item(),
                                "task_id": batch["task_id"][i].item(),
                                "logits": logits[i].cpu().numpy().tolist()
                            })
                
                # Calculate evaluation metrics
                metrics = compute_metrics(all_predictions, all_labels, all_task_ids)
                
                # Save evaluation results to {split}_outputs directory
                if is_main_process():
                    output_dir = os.path.join(self.output_dir, f"{split}_outputs")
                    os.makedirs(output_dir, exist_ok=True)
                    
                    # Save metrics
                    metrics_path = os.path.join(output_dir, f"metrics_epoch_{self.current_epoch}.json")
                    with open(metrics_path, "w") as f:
                        json.dump(metrics, f, indent=2)
                    
                    # Generate and save expert usage visualization
                    self._generate_expert_heatmap(
                        expert_choices=all_expert_choices,
                        task_ids=all_task_ids,
                        save_dir=output_dir,
                        prefix=f"{split}_epoch_{self.current_epoch}"
                    )
                    
                    logger.info(f"{split} metrics: {metrics}")
                
                # Cancel timeout alarm
                signal.alarm(0)
                
                # Early stopping check
                avg_loss = metrics["f1"]
                if avg_loss < self.best_val_loss - self.min_delta:
                    self.best_val_loss = avg_loss
                    self.patience_counter = 0
                    return metrics, False  # Continue training
                else:
                    self.patience_counter += 1
                    if self.patience_counter >= self.patience:
                        return metrics, True  # Stop training
                    return metrics, False  # Continue training
                
        except TimeoutException as e:
            logger.error(f"Evaluation timed out: {e}")
            # Try to free memory
            gc.collect()
            torch.cuda.empty_cache()
            return {"error": "timeout"}, False
        
        except Exception as e:
            logger.error(f"Error during evaluation: {e}")
            logger.error(traceback.format_exc())
            return {"error": str(e)}
        
        finally:
            # Ensure timeout alarm is cancelled
            signal.alarm(0)

    def _save_detailed_batch_data(self, batch, outputs, logits, labels, loss=None, output_dir=None, batch_idx=0, split="train"):
        """Save detailed input and output data for each sample to file"""
        if not is_main_process():
            return
        
        # 修改：将详细样本数据保存到 {split}_details 目录
        details_dir = os.path.join(self.output_dir, f"{split}_details")
        os.makedirs(details_dir, exist_ok=True)
        
        # Get batch size
        batch_size = batch["input_ids"].size(0)
        
        # Get prediction results
        predictions = torch.argmax(logits, dim=-1)
        
        # Save detailed information for each sample in the batch
        for i in range(batch_size):
            sample_data = {
                "input_ids": batch["input_ids"][i].cpu().tolist(),
                "attention_mask": batch["attention_mask"][i].cpu().tolist(),
                "task_id": batch["task_id"][i].cpu().item(),
                "label": labels[i].cpu().item(),
                "prediction": predictions[i].cpu().item(),
                "logits": logits[i].cpu().tolist()
            }
            
            # Add loss (if any)
            if loss is not None:
                sample_data["loss"] = loss
            
            # Add expert choice information (if any)
            if 'expert_choices' in outputs:
                sample_data["expert_choices"] = outputs['expert_choices'][i].cpu().tolist() if isinstance(outputs['expert_choices'], torch.Tensor) else outputs['expert_choices'][i]
            
            # Save to details directory
            file_path = os.path.join(details_dir, f"batch_{batch_idx}_sample_{i}.json")
            with open(file_path, "w") as f:
                json.dump(sample_data, f, indent=2)
    
    def save_checkpoint(self, step_or_path):
        """Save model checkpoint
        
        Args:
            step_or_path: Can be step number (int) or save path (str)
        """
        if not is_main_process():
            return
        
        # If input is an integer, convert it to a path string
        if isinstance(step_or_path, int):
            path = os.path.join(self.output_dir, f"checkpoint-{step_or_path}")
        else:
            path = step_or_path
                
        os.makedirs(path, exist_ok=True)
        
        # Get base model - using get_actual_model function
        actual_model = get_actual_model(self.model)
        
        # Print model type and attributes
        logger.info(f"保存模型，类型: {type(actual_model).__name__}")
        
        try:
            # 1. 保存分类器头部
            classifier_attr = 'classifier'
            if hasattr(actual_model, 'classifier_head'):
                classifier_attr = 'classifier_head'
                
            if hasattr(actual_model, classifier_attr):
                torch.save(getattr(actual_model, classifier_attr).state_dict(), os.path.join(path, "classifier_head.bin"))
                logger.info(f"已保存分类器头部到 {path}/classifier_head.bin ✓")
            else:
                logger.warning("模型没有classifier_head或classifier属性 ✗")
            
            # 2. 保存MOE-LoRA模型
            if hasattr(actual_model, 'moe_lora_model'):
                # 检查moe_lora_model是否是占位对象
                if hasattr(actual_model.moe_lora_model, 'state_dict'):
                    # 保存MOE-LoRA模型状态
                    torch.save(actual_model.moe_lora_model.state_dict(), os.path.join(path, "pytorch_model.bin"))
                    logger.info(f"已保存moe_lora_model状态字典到 {path}/pytorch_model.bin ✓")
                else:
                    logger.warning("moe_lora_model是占位对象，无法保存状态字典 ✗")
                    # 保存整个模型状态字典作为备份
                    torch.save(actual_model.state_dict(), os.path.join(path, "pytorch_model.bin"))
                    logger.info(f"已保存整个模型状态字典作为备份 ⚠️")
                
                # 保存MOE-LoRA配置
                config_dict = {
                    "gate_type": self.config.gate_type,
                    "expert_num": self.config.expert_num,
                    "task_num": self.config.task_num,
                    "task_embedding_dim": self.config.task_embedding_dim,
                    "lora_rank": self.config.lora_rank,
                    "lora_alpha": self.config.lora_alpha,
                    "lora_dropout": self.config.lora_dropout,
                    "target_modules": self.config.target_modules,
                    "model_name_or_path": getattr(self.config, "model_name_or_path", "codellama/CodeLlama-7b-hf"),
                }
                
                # 只在gate_type是sparse时添加sparse_topk
                if self.config.gate_type == "sparse" and hasattr(self.config, "sparse_topk"):
                    config_dict["sparse_topk"] = self.config.sparse_topk
                
                with open(os.path.join(path, "moe_lora_config.json"), "w") as f:
                    json.dump(config_dict, f, indent=2)
                logger.info(f"已保存MOE-LoRA配置到 {path}/moe_lora_config.json ✓")
            else:
                logger.warning("模型没有moe_lora_model属性 ✗")
                # 保存整个模型
                torch.save(actual_model.state_dict(), os.path.join(path, "pytorch_model.bin"))
                logger.warning("已保存整个模型状态字典 ⚠️")
        except Exception as e:
            logger.error(f"保存模型时出错: {e}")
            import traceback
            logger.error(traceback.format_exc())
            # 尝试保存整个模型作为备份
            try:
                torch.save(actual_model.state_dict(), os.path.join(path, "full_model.bin"))
                logger.info(f"已保存完整模型作为备份到 {path}/full_model.bin")
            except Exception as e2:
                logger.error(f"备份模型保存也失败: {e2}")
        
        # 3. 保存训练状态
        state_dict = {
            "global_step": self.global_step,
            "best_val_metric": self.best_val_metric,
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler": self.fp16_scaler.state_dict() if self.fp16_scaler is not None else None
        }
        torch.save(state_dict, os.path.join(path, "training_state.pt"))
        
        logger.info(f"检查点已保存到 {path} ✓")

    def resume_from_checkpoint(self, checkpoint_path: str):
        """Resume training from checkpoint"""
        if not os.path.exists(checkpoint_path):
            logger.warning(f"Checkpoint path {checkpoint_path} does not exist, will start training from scratch")
            return False
        
        logger.info(f"Resuming training from checkpoint {checkpoint_path}")
        
        # 确保所有进程同步等待
        synchronize()
        
        # Load model - using get_actual_model function
        actual_model = get_actual_model(self.model)
        
        # 1. 加载classifier_head
        classifier_path = os.path.join(checkpoint_path, "classifier_head.bin")
        if os.path.exists(classifier_path):
            # 确定要加载的分类器属性名称
            classifier_attr = 'classifier'
            if hasattr(actual_model, 'classifier_head'):
                classifier_attr = 'classifier_head'
                
            # 加载分类器状态
            classifier_state = torch.load(classifier_path, map_location=self.device)
            getattr(actual_model, classifier_attr).load_state_dict(classifier_state)
            logger.info(f"加载分类器头部成功: {classifier_path}")
        else:
            logger.warning(f"找不到分类器头部文件: {classifier_path}")
        
        # 2. 加载MOE-LoRA模型
        if hasattr(actual_model, 'moe_lora_model'):
            # 检查pytorch_model.bin文件
            model_weights_path = os.path.join(checkpoint_path, "pytorch_model.bin")
            if os.path.exists(model_weights_path):
                try:
                    # 加载权重
                    model_state = torch.load(model_weights_path, map_location=self.device)
                    actual_model.moe_lora_model.load_state_dict(model_state)
                    logger.info(f"成功加载MOE-LoRA模型权重: {model_weights_path}")
                except Exception as e:
                    logger.error(f"加载MOE-LoRA模型权重出错: {e}")
                    # 尝试加载整个模型
                    try:
                        if os.path.exists(model_weights_path):
                            missing_keys, unexpected_keys = actual_model.load_state_dict(model_state, strict=False)
                            logger.warning(f"通过非严格模式加载整个模型。缺失键: {len(missing_keys)}, 意外键: {len(unexpected_keys)}")
                    except Exception as e2:
                        logger.error(f"加载整个模型出错: {e2}")
            else:
                logger.error(f"找不到模型权重文件: {model_weights_path}")
        else:
            logger.warning("模型没有moe_lora_model属性，无法加载MOE-LoRA权重")
        
        # 3. 加载训练状态
        training_state_path = os.path.join(checkpoint_path, "training_state.pt")
        if os.path.exists(training_state_path):
            state_dict = torch.load(training_state_path, map_location=self.device)
            
            # 只在测试/验证以外的场景恢复优化器和学习率调度器状态
            if "optimizer" in state_dict and self.optimizer is not None:
                self.optimizer.load_state_dict(state_dict["optimizer"])
                logger.info("恢复优化器状态")
            
            # 恢复学习率调度器状态
            if "scheduler" in state_dict and self.scheduler is not None and state_dict["scheduler"] is not None:
                self.scheduler.load_state_dict(state_dict["scheduler"])
                logger.info("恢复学习率调度器状态")
            
            # 恢复FP16缩放器状态
            if "scaler" in state_dict and self.fp16_scaler is not None and state_dict["scaler"] is not None:
                self.fp16_scaler.load_state_dict(state_dict["scaler"])
                logger.info("恢复FP16缩放器状态")
            
            # 恢复全局步骤和最佳验证指标
            if "global_step" in state_dict:
                self.global_step = state_dict["global_step"]
                logger.info(f"恢复全局步骤: {self.global_step}")
            
            if "best_val_metric" in state_dict:
                self.best_val_metric = state_dict["best_val_metric"]
                logger.info(f"恢复最佳验证指标: {self.best_val_metric}")
            
            return True
        else:
            logger.warning(f"训练状态文件 {training_state_path} 不存在，只恢复了模型权重")
            return False
    
    def save_evaluation_data(self, split, metrics=None, error_samples=None, expert_choices=None, 
                             task_ids=None, batch_inputs_outputs=None, step=None):
        """
        Save evaluation data, including:
        1. Evaluation metrics
        2. Error samples
        3. Expert usage heatmap
        4. Batch inputs and outputs
        """
        if not is_main_process():
            return
        
        # Ensure output directory exists
        output_dir = os.path.join(self.output_dir, f"{split}_outputs")
        os.makedirs(output_dir, exist_ok=True)
        
        # Save evaluation metrics
        if metrics is not None:
            step_suffix = f"_step_{step}" if step is not None else ""
            metrics_path = os.path.join(output_dir, f"metrics{step_suffix}.json")
            with open(metrics_path, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
            logger.info(f"Evaluation metrics saved to {metrics_path}")
        
        # Save error samples
        if error_samples:
            step_suffix = f"_step_{step}" if step is not None else ""
            error_samples_path = os.path.join(output_dir, f"error_samples{step_suffix}.json")
            with open(error_samples_path, 'w', encoding='utf-8') as f:
                json.dump(error_samples, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved {len(error_samples)} error samples to {error_samples_path}")
        
        # Generate and save expert usage heatmap
        if expert_choices and task_ids:
            prefix = f"{split}_{step}" if step is not None else split
            self._generate_expert_heatmap(expert_choices, task_ids, output_dir, prefix)
        
        # Save batch inputs and outputs
        if batch_inputs_outputs:
            step_suffix = f"_step_{step}" if step is not None else ""
            path = os.path.join(output_dir, f"{split}{step_suffix}.json")
            with open(path, "w") as f:
                json.dump(batch_inputs_outputs, f, indent=2)
            logger.info(f"Saved {split} inputs and outputs to {path}")

    def _generate_expert_heatmap(self, expert_choices, task_ids, save_dir, prefix):
        """Generate expert usage heatmap and other expert visualizations"""
        # Only generate heatmap in the main process
        if not is_main_process():
            return
            
        import numpy as np
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        try:
            # Get actual model to check configuration
            actual_model = get_actual_model(self.model)
            
            # 使用类中存储的数据，而不是参数传入的数据
            expert_choices = np.array(self.collected_expert_choices)
            task_ids = np.array(self.collected_task_ids)
            
            # Get unique task IDs
            unique_task_ids = np.unique(task_ids)
            
            # Get number of experts - using self.config
            num_experts = self.config.expert_num
            logger.info(f"Generating heatmap: num_experts={num_experts}, unique_task_ids={unique_task_ids}")
            
            # Create expert usage count matrix [task_id, expert_id]
            usage_matrix = np.zeros((len(unique_task_ids), num_experts))
            
            # Count how many times each task uses each expert
            for task_idx, task_id in enumerate(unique_task_ids):
                task_mask = (task_ids == task_id)
                for expert_idx in range(num_experts):
                    # Ensure values in expert_choices are within valid range
                    valid_choices = expert_choices[task_mask]
                    valid_choices = valid_choices[valid_choices < num_experts]
                    usage_matrix[task_idx, expert_idx] = np.sum(valid_choices == expert_idx)
            
            # Calculate expert usage proportion for each task
            row_sums = usage_matrix.sum(axis=1, keepdims=True)
            usage_matrix = np.divide(usage_matrix, row_sums, out=np.zeros_like(usage_matrix), where=row_sums!=0)
            
            # 尝试获取专家权重信息
            expert_weights = None
            expert_weights_available = False
            weight_matrix = None

            try:
                # 创建任务专家权重矩阵
                weight_matrix = np.zeros((len(unique_task_ids), num_experts))
                
                # 获取模型实例
                model_instance = get_actual_model(self.model)
                
                # 记录门控网络参数 - 用于调试
                if hasattr(model_instance, 'moe_lora_model') and hasattr(model_instance.moe_lora_model, 'gate'):
                    gate_params = {}
                    for name, param in model_instance.moe_lora_model.gate.named_parameters():
                        gate_params[name] = param.data.norm().item()
                    
                    # 记录门控网络参数统计
                    logger.info(f"门控网络参数统计 - epoch {self.current_epoch if hasattr(self, 'current_epoch') else 'unknown'}, prefix {prefix}:")
                    for name, norm in gate_params.items():
                        logger.info(f"  {name} 范数: {norm:.6f}")
                    
                    # 将门控参数保存到文件
                    gate_params_path = os.path.join(save_dir, f"gate_params_{prefix}" + 
                                                  (f"_epoch_{self.current_epoch}" if hasattr(self, 'current_epoch') else "") + 
                                                  ".json")
                    
                    # 尝试加载上一次的参数进行比较
                    prev_gate_params = None
                    if hasattr(self, 'current_epoch') and self.current_epoch > 0:
                        prev_epoch = self.current_epoch - 1
                        prev_gate_params_path = os.path.join(save_dir, f"gate_params_{prefix}_epoch_{prev_epoch}.json")
                        if os.path.exists(prev_gate_params_path):
                            try:
                                with open(prev_gate_params_path, 'r') as f:
                                    prev_gate_params = json.load(f)
                                logger.info(f"已加载前一轮 (epoch {prev_epoch}) 的门控参数进行比较")
                                
                                # 比较参数变化
                                logger.info("门控参数变化：")
                                for name, norm in gate_params.items():
                                    if name in prev_gate_params:
                                        prev_norm = prev_gate_params[name]
                                        change = norm - prev_norm
                                        change_pct = (change / prev_norm) * 100 if prev_norm != 0 else float('inf')
                                        logger.info(f"  {name}: {prev_norm:.6f} -> {norm:.6f} (变化: {change:.6f}, {change_pct:.2f}%)")
                            except Exception as e:
                                logger.warning(f"加载前一轮门控参数失败: {e}")
                    
                    with open(gate_params_path, "w") as f:
                        json.dump({k: float(v) for k, v in gate_params.items()}, f, indent=2)
                    logger.info(f"门控网络参数保存到 {gate_params_path}")
                
                # 对每个任务计算门控输出，用于生成参考图表
                for idx, task_id in enumerate(unique_task_ids):
                    # 创建任务ID张量
                    task_tensor = torch.tensor([task_id], device=self.device)
                    # 获取任务嵌入向量 ej，通过提取E的第j列
                    task_embed = model_instance.moe_lora_model.task_embedding.t()[:, task_tensor]  # [task_embedding_dim, 1]
                    # 转置以匹配期望的形状
                    task_embed = task_embed.t()  # [1, task_embedding_dim]
                    # 计算专家权重
                    task_expert_weights = model_instance.moe_lora_model.gate(task_embed)
                    # 保存到矩阵
                    weight_matrix[idx] = task_expert_weights.detach().cpu().numpy()
                
                # 现在，优先使用真实训练/验证数据中收集的专家权重数据
                if hasattr(self, 'collected_expert_weights') and self.collected_expert_weights is not None and prefix == "train":
                    logger.info(f"使用实际训练中收集的专家权重数据 ({len(self.collected_expert_weights)} 样本)")
                    expert_weights = np.array(self.collected_expert_weights)
                    
                    # 使用收集的实际权重重新计算weight_matrix
                    real_weight_matrix = np.zeros((len(unique_task_ids), num_experts))
                    for task_idx, task_id in enumerate(unique_task_ids):
                        # 找到该任务的所有样本
                        task_mask = np.array(task_ids) == task_id
                        if np.sum(task_mask) > 0:
                            # 计算该任务的专家权重平均值
                            task_weights = expert_weights[task_mask]
                            real_weight_matrix[task_idx] = np.mean(task_weights, axis=0)
                            
                    # 保存参考weight_matrix (基于模型直接推断)
                    model_weight_matrix_path = os.path.join(save_dir, f"model_weight_matrix_{prefix}" + 
                                                          (f"_epoch_{self.current_epoch}" if hasattr(self, 'current_epoch') else "") + 
                                                          ".json")
                    with open(model_weight_matrix_path, "w") as f:
                        json.dump(weight_matrix.tolist(), f, indent=2)
                    logger.info(f"模型推断的权重矩阵保存到 {model_weight_matrix_path}")
                    
                    # 使用实际训练数据的权重覆盖模型预测的权重
                    weight_matrix = real_weight_matrix
                    logger.info(f"使用实际训练数据计算的权重矩阵: \n{weight_matrix}")
                
                elif hasattr(self, 'eval_expert_weights') and self.eval_expert_weights is not None:
                    expert_weights = np.array(self.eval_expert_weights)
                
                expert_weights_available = True
            except Exception as e:
                logger.warning(f"无法获取专家权重: {e}")
                # 使用专家使用计数作为权重的近似
                weight_matrix = usage_matrix
            
            # 生成专家权重分布图
            plt.figure(figsize=(14, 8))
            
            # 设置颜色
            colors = plt.cm.viridis(np.linspace(0, 1, num_experts))
            
            # 创建x轴位置
            x = np.arange(len(unique_task_ids))
            width = 0.8
            
            # 绘制堆叠条形图
            bottom = np.zeros(len(unique_task_ids))
            for i in range(num_experts):
                plt.bar(x, weight_matrix[:, i], bottom=bottom, width=width, 
                        label=f'Expert {i}', color=colors[i], edgecolor='white')
                bottom += weight_matrix[:, i]
            
            # 设置图表标签
            plt.xlabel('Task ID')
            plt.ylabel('Expert Weight')
            plt.title(f'Expert Weight Distribution Per Task - {prefix}\n(Average contribution weight of each expert)')
            plt.xticks(x, [f'Task {int(tid)}' for tid in unique_task_ids])
            plt.legend(loc='upper right')
            plt.ylim(0, 1.05)  # 设置y轴范围，略大于1以便看清楚
            
            # 添加权重数值标签
            for task_idx, task_id in enumerate(unique_task_ids):
                bottom = 0
                for expert_idx in range(num_experts):
                    weight = weight_matrix[task_idx, expert_idx]
                    if weight > 0.05:  # 只显示权重大于5%的标签
                        plt.text(task_idx, bottom + weight/2, f"{weight:.2f}", 
                                ha='center', va='center', color='white', fontweight='bold')
                    bottom += weight
            
            plt.tight_layout()
            
            # 根据不同的prefix和是否有epoch信息来保存图表
            if prefix == "train" and hasattr(self, "current_epoch"):
                # 训练时保存带epoch的版本
                weights_path = os.path.join(save_dir, f"expert_weights_{prefix}_epoch_{self.current_epoch}.png")
                plt.savefig(weights_path)
                logger.info(f"Saved epoch-specific expert weight distribution to {weights_path}")
            elif prefix == "valid":
                # 验证时保存带epoch的版本
                weights_path = os.path.join(save_dir, f"expert_weights_{prefix}_0_epoch_{self.current_epoch}.png")
                plt.savefig(weights_path)
                logger.info(f"Saved validation expert weight distribution to {weights_path}")
            
            plt.close()
            
            # 保存原始数据
            save_data = {
                "samples": [
                    {
                        "sample_id": sample_id,
                        "expert_choice": int(self.collected_expert_choices[i]),
                        "task_id": int(self.collected_task_ids[i]),
                        "expert_weight": [float(w) for w in self.collected_expert_weights[i]] if self.collected_expert_weights else None
                    }
                    for i, sample_id in enumerate(self.collected_sample_ids)
                ],
                "usage_matrix": [[float(x) for x in row] for row in usage_matrix.tolist()],
                "weight_matrix": [[float(x) for x in row] for row in weight_matrix.tolist()] if weight_matrix is not None else []
            }
            
            # 添加调试日志
            logger.info(f"Sample data check for batch_0_sample_3:")
            if "batch_0_sample_3" in self.collected_sample_ids:
                idx = self.collected_sample_ids.index("batch_0_sample_3")
                logger.info(f"  Expert choice: {self.collected_expert_choices[idx]}")
                logger.info(f"  Task ID: {self.collected_task_ids[idx]}")
                if self.collected_expert_weights:
                    logger.info(f"  Expert weights: {self.collected_expert_weights[idx]}")
            
            # 根据不同的prefix和是否有epoch信息来保存数据
            if prefix == "train" and hasattr(self, "current_epoch"):
                # 训练时保存带epoch的版本
                data_path = os.path.join(save_dir, f"expert_usage_data_{prefix}_epoch_{self.current_epoch}.json")
            else:
                # 其他情况保存普通版本
                data_path = os.path.join(save_dir, f"expert_usage_data_{prefix}.json")
            
            with open(data_path, "w") as f:
                json.dump(save_data, f, indent=2)
            
            logger.info(f"Expert usage raw data saved to {data_path}")
            
        except Exception as e:
            logger.error(f"Error generating expert heatmap: {e}")
            import traceback
            logger.error(traceback.format_exc())