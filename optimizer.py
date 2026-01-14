# training/optimizer.py
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR
from typing import List, Optional
import math

def create_optimizer(model, lr: float = 5e-5, weight_decay: float = 0.01, eps: float = 1e-8):
    # 获取所有可训练参数
    if hasattr(model, 'module'):
        # 如果是DDP模型，获取内部模型
        model_to_optimize = model.module
    else:
        model_to_optimize = model
        
    # 收集需要优化的参数组
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {
            'params': [p for n, p in model_to_optimize.named_parameters() 
                     if p.requires_grad and not any(nd in n for nd in no_decay)],
            'weight_decay': weight_decay
        },
        {
            'params': [p for n, p in model_to_optimize.named_parameters() 
                     if p.requires_grad and any(nd in n for nd in no_decay)],
            'weight_decay': 0.0
        }
    ]
    
    # 创建优化器
    optimizer = AdamW(
        optimizer_grouped_parameters,
        lr=lr,
        eps=eps
    )
    
    return optimizer

def create_scheduler(optimizer, num_training_steps: int, warmup_ratio: float = 0.1, warmup_steps: int = 0, lr_scheduler_type: str = "linear"):
    """Create learning rate scheduler.
    
    Args:
        optimizer: The optimizer to use
        num_training_steps: Total number of training steps
        warmup_ratio: Ratio of warmup steps to total steps (ignored if warmup_steps > 0)
        warmup_steps: Absolute number of warmup steps (overrides warmup_ratio if > 0)
        lr_scheduler_type: Type of scheduler ("linear" or "cosine")
    """
    # 确定预热步数，优先使用绝对步数
    if warmup_steps > 0:
        num_warmup_steps = warmup_steps
    else:
        num_warmup_steps = int(num_training_steps * warmup_ratio)
    
    # 创建学习率调度函数
    if lr_scheduler_type == "cosine":
        # 余弦退火调度器的包装器
        def lr_lambda(current_step: int):
            # 预热阶段
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            # 余弦退火阶段
            progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    else:
        # 默认线性调度器
        def lr_lambda(current_step: int):
            if current_step < num_warmup_steps:
                return float(current_step) / float(max(1, num_warmup_steps))
            return max(
                0.0, float(num_training_steps - current_step) / float(max(1, num_training_steps - num_warmup_steps))
            )
    
    return LambdaLR(optimizer, lr_lambda)