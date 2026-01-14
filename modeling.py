# model/modeling.py
import json
import os
import torch
import torch.nn as nn
from transformers import LlamaForCausalLM, LlamaConfig
from typing import Dict, List, Optional, Tuple, Union
import logging  # 添加 logging 模块导入
import torch.nn.functional as F

# 添加 logger 定义
logger = logging.getLogger(__name__)

from model.moelora import MOELoraModel, get_actual_model
from model.classifier_head import VulnerabilityClassifier

# 在 MOELoraForVulnerabilityClassification 类中添加 save_pretrained 方法
class MOELoraForVulnerabilityClassification(nn.Module):
    """MOELora model for vulnerability classification."""
    
    def __init__(
        self,
        base_model: LlamaForCausalLM,
        config,
    ):
        super().__init__()
        self.config = config
        
        # 确保base_model的dtype与预期一致
        self.dtype = next(base_model.parameters()).dtype
        
        # Wrap the base model with MOELora
        self.moe_lora_model = MOELoraModel(
            base_model=base_model,
            expert_num=config.expert_num,
            task_num=config.task_num,
            task_embedding_dim=config.task_embedding_dim,
            lora_rank=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.target_modules,
            gate_type=config.gate_type,
            sparse_topk=config.sparse_topk if config.gate_type == "sparse" else None
        )
        
        # Add classifier head
        hidden_size = base_model.config.hidden_size
        self.classifier = VulnerabilityClassifier(hidden_size=hidden_size)
        
        # 确保分类器参数dtype与基础模型一致
        self.classifier = self.classifier.to(dtype=self.dtype)
        
        # 获取基础模型的数据类型并应用于分类器的所有参数
        base_model_dtype = next(base_model.parameters()).dtype
        for param in self.classifier.parameters():
            param.data = param.data.to(base_model_dtype)
        
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        task_id: torch.LongTensor,
        labels: Optional[torch.LongTensor] = None,
        **kwargs
    ) -> Dict:
        """
        模型的前向传播。
        
        Args:
            input_ids: 输入ID
            attention_mask: 注意力掩码
            task_id: 任务ID
            labels: 标签（可选）
            **kwargs: 其他参数
            
        Returns:
            包含loss、logits和hidden_states的字典
        """
        # 添加output_hidden_states=True参数，确保返回隐藏状态
        outputs = self.moe_lora_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            task_id=task_id,
            output_hidden_states=True,
            **kwargs
        )
        
        # 使用最后一层的hidden_states
        last_hidden_state = outputs.hidden_states[-1]
        
        # 确保 attention_mask 与 last_hidden_state 具有相同的数据类型
        if attention_mask.dtype != last_hidden_state.dtype:
            attention_mask = attention_mask.to(last_hidden_state.dtype)
        
        # 使用分类器
        logits = self.classifier(last_hidden_state, attention_mask)
        
        loss = None
        if labels is not None:
            # 确保 labels 具有正确的数据类型
            if labels.dtype != torch.long:
                labels = labels.long()
                
            # 1. 分类损失
            loss_fct = nn.CrossEntropyLoss()
            classification_loss = loss_fct(logits.view(-1, 2), labels.view(-1))
            
            # 2. 门控网络辅助损失
            if hasattr(outputs, "expert_weights"):
                expert_weights = outputs.expert_weights  # [batch_size, expert_num]
                
                # 计算每个任务的专家使用情况
                unique_task_ids = torch.unique(task_id)
                task_specific_loss = 0.0
                
                for t_id in unique_task_ids:
                    # 获取该任务的所有样本的专家权重
                    task_mask = (task_id == t_id)
                    task_weights = expert_weights[task_mask]  # [task_batch_size, expert_num]
                    
                    # 计算该任务的专家使用分布
                    task_expert_usage = task_weights.mean(0)  # [expert_num]
                    
                    # 计算该任务的专家选择集中度
                    # 我们希望每个任务主要使用2-3个专家
                    target_entropy = torch.tensor(1.0).to(task_weights.device)  # log(2) ≈ 0.693 表示使用2个专家
                    current_entropy = -(task_expert_usage * torch.log(task_expert_usage + 1e-10)).sum()
                    task_specific_loss += torch.abs(current_entropy - target_entropy)
                
                # 平均每个任务的损失
                task_specific_loss = task_specific_loss / len(unique_task_ids)
                
                # 使用较小的权重
                gate_loss = 0.01 * task_specific_loss
                loss = classification_loss + gate_loss
            else:
                loss = classification_loss
        
        # 创建返回字典
        return_dict = {
            "loss": loss,
            "logits": logits,
            "hidden_states": outputs.hidden_states if hasattr(outputs, "hidden_states") else None,
        }
        
        # 添加expert_choices和expert_weights（如果有）
        if hasattr(outputs, "expert_choices"):
            return_dict["expert_choices"] = outputs.expert_choices
        if hasattr(outputs, "expert_weights"):
            return_dict["expert_weights"] = outputs.expert_weights
        
        return return_dict
    
    def save_pretrained(self, save_dir: str):
        """保存模型到指定目录"""
        import os
        import json
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 获取实际模型（处理DDP包装）
        actual_model = get_actual_model(self)
        
        # 保存MOELora模型
        actual_model.moe_lora_model.save_pretrained(save_dir)
        
        # 保存分类器
        torch.save(actual_model.classifier.state_dict(), os.path.join(save_dir, "classifier_head.bin"))
        
        # 确保配置文件存在
        config_path = os.path.join(save_dir, "moe_lora_config.json")
        if not os.path.exists(config_path):
            # 如果moe_lora_model没有正确保存配置，手动保存一份
            config_dict = {
                "gate_type": actual_model.config.gate_type,
                "expert_num": actual_model.config.expert_num,
                "task_num": actual_model.config.task_num,
                "task_embedding_dim": actual_model.config.task_embedding_dim,
                "lora_rank": actual_model.config.lora_rank,
                "lora_alpha": actual_model.config.lora_alpha,
                "lora_dropout": actual_model.config.lora_dropout,
                "target_modules": actual_model.config.target_modules,
                "model_name_or_path": getattr(actual_model.config, "model_name_or_path", None)
            }
            
            # 如果是稀疏门控，保存topk值
            if actual_model.config.gate_type == "sparse":
                config_dict["sparse_topk"] = actual_model.config.sparse_topk
            
            with open(config_path, "w") as f:
                json.dump(config_dict, f, indent=2)
            
            logger.info(f"手动保存配置文件到 {config_path}")
        
        logger.info(f"模型已保存到 {save_dir}")
    
    # 修改 from_pretrained 方法以确保正确加载模型
    
    @classmethod
    def from_pretrained(cls, model_path, config):
        logger.info(f"Loading model from {model_path}")
        
        try:
            # 尝试加载配置文件
            config_path = os.path.join(model_path, "moe_lora_config.json")
            if os.path.exists(config_path):
                logger.info(f"找到配置文件 {config_path}")
                with open(config_path, "r") as f:
                    loaded_config = json.load(f)
                    logger.info(f"加载的配置: {loaded_config}")
                    
                    # 使用加载的配置更新传入的配置
                    for key, value in loaded_config.items():
                        if not hasattr(config, key) or getattr(config, key) is None:
                            setattr(config, key, value)
                            logger.info(f"从加载的配置设置 {key}={value}")
            
            # 加载基础模型
            model_name_or_path = getattr(config, "model_name_or_path", "codellama/CodeLlama-7b-hf")
            logger.info(f"加载基础模型 {model_name_or_path}")
            base_model = LlamaForCausalLM.from_pretrained(model_name_or_path)
            
            # 创建模型实例
            model = cls(base_model=base_model, config=config)
            
            # 加载MOELora模型
            try:
                # 尝试加载MOELora模型
                logger.info(f"尝试加载MOELora模型")
                moe_lora_model = MOELoraModel.from_pretrained(model_path)
                model.moe_lora_model = moe_lora_model
            except Exception as e:
                logger.error(f"加载MOELora模型失败: {e}")
                logger.warning("将尝试手动重建MOELora模型并加载状态")
                
                # 加载模型权重
                weights_path = os.path.join(model_path, "pytorch_model.bin")
                if os.path.exists(weights_path):
                    # 加载模型状态
                    state_dict = torch.load(weights_path, map_location="cpu")
                    
                    # 尝试加载到现有模型
                    missing, unexpected = model.load_state_dict(state_dict, strict=False)
                    logger.info(f"加载模型权重，缺失键: {len(missing)}, 意外键: {len(unexpected)}")
                else:
                    logger.error(f"无法找到模型权重文件: {weights_path}")
            
            # 加载分类器
            classifier_path = os.path.join(model_path, "classifier_head.bin")
            if os.path.exists(classifier_path):
                logger.info(f"加载分类器 {classifier_path}")
                model.classifier.load_state_dict(torch.load(classifier_path, map_location="cpu"))
            else:
                logger.warning(f"分类器权重文件未在 {classifier_path} 找到")
                
            return model
            
        except Exception as e:
            logger.error(f"加载模型时发生错误: {e}")
            raise

    def inference_with_precomputed_weights(
        self,
        task_id: int,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        precomputed_deltas_dir: str,
        labels: Optional[torch.LongTensor] = None,
        **kwargs
    ) -> Dict:
        """
        使用预计算的权重差异进行推理。
        
        Args:
            task_id: 任务ID
            input_ids: 输入ID
            attention_mask: 注意力掩码
            precomputed_deltas_dir: 预计算权重差异目录
            labels: 标签（可选）
            **kwargs: 其他参数
            
        Returns:
            包含logits和predictions的字典
        """
        # 获取实际模型（处理DDP包装）
        actual_model = get_actual_model(self)
        
        # 确保输出隐藏状态
        kwargs["output_hidden_states"] = True
        
        try:
            # 使用预计算的权重差异进行推理
            outputs = actual_model.moe_lora_model.inference_with_precomputed_weights(
                task_id=task_id,
                input_ids=input_ids,
                attention_mask=attention_mask,
                precomputed_deltas_dir=precomputed_deltas_dir,
                **kwargs
            )
            
            # 使用最后一层的hidden_states
            last_hidden_state = outputs.hidden_states[-1]
            
            # 确保 attention_mask 与 last_hidden_state 具有相同的数据类型
            if attention_mask.dtype != last_hidden_state.dtype:
                attention_mask = attention_mask.to(last_hidden_state.dtype)
            
            # 使用分类器
            logits = actual_model.classifier(last_hidden_state, attention_mask)
            predictions = torch.argmax(logits, dim=-1)
            
            # 计算损失（如果提供了标签）
            loss = None
            if labels is not None:
                if labels.dtype != torch.long:
                    labels = labels.long()
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, 2), labels.view(-1))
            
            # 保留专家选择信息
            expert_choices = getattr(outputs, "expert_choices", None)
            
            return {
                "loss": loss,
                "logits": logits,
                "predictions": predictions,
                "hidden_states": outputs.hidden_states,
                "expert_choices": expert_choices
            }
            
        except Exception as e:
            logger.error(f"推理时发生错误: {e}")
            raise

    def batch_inference_with_precomputed_weights(
        self,
        batch_data: dict,
        precomputed_deltas_dir: str,
        **kwargs
    ) -> Dict:
        """
        针对批次数据的推理，使用预计算的权重差异。
        
        Args:
            batch_data: 包含input_ids, attention_mask, task_id等的数据字典
            precomputed_deltas_dir: 预计算权重差异的目录路径
            **kwargs: 其他参数
            
        Returns:
            包含预测结果的字典
        """
        # 调用MOE LoRA模型的批量推理方法
        outputs = self.moe_lora_model.batch_inference_with_precomputed_weights(
            batch_data=batch_data,
            precomputed_deltas_dir=precomputed_deltas_dir,
            **kwargs
        )
        
        # 使用模型的分类器头进行预测
        if "hidden_states" in outputs and outputs["hidden_states"] is not None:
            hidden_states = outputs["hidden_states"][-1]  # 使用最后一层的隐藏状态
        else:
            # 如果没有隐藏状态，则使用最后一个token的表示
            if hasattr(outputs, "last_hidden_state"):
                hidden_states = outputs.last_hidden_state
            else:
                # 处理无法获取隐藏状态的情况
                raise ValueError("无法获取隐藏状态用于分类")
        
        # 确定使用的分类器头
        classifier = self.classifier_head if hasattr(self, "classifier_head") else self.classifier
        
        # 获取分类器输入
        logits = classifier(
            hidden_states, 
            batch_data["attention_mask"]
        )
        
        # 获取预测结果
        predictions = torch.argmax(logits, dim=-1)
        
        # 构建返回结果
        result = {
            "logits": logits,
            "predictions": predictions
        }
        
        # 添加专家选择信息，如果可用
        if "expert_choices" in outputs:
            result["expert_choices"] = outputs["expert_choices"]
        
        # 添加专家权重信息，如果可用
        if "expert_weights" in outputs:
            result["expert_weights"] = outputs["expert_weights"]
        
        return result