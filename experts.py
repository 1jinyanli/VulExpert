# model/experts.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

class LoraExpert(nn.Module):
    """LoRA expert implementation for MOE Lora."""
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: int = 1,
        dropout: float = 0.0,
        dtype: torch.dtype = None
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.dtype = dtype
        
        # Initialize LoRA matrices
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self.reset_parameters()
    
    def reset_parameters(self):
        """Initialize the weights for LoRA matrices."""
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        
        # Convert weights to match dtype if specified
        if self.dtype is not None:
            self.lora_A.weight.data = self.lora_A.weight.data.to(self.dtype)
            self.lora_B.weight.data = self.lora_B.weight.data.to(self.dtype)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        应用LoRA专家的前向传播。
        
        计算公式: BᵢAᵢx (与缩放因子在MOELoraLayer层应用)
        
        Args:
            x: 输入张量 [batch_size, ...., in_features]
                
        Returns:
            输出张量 [batch_size, ...., out_features]
        """
        # 处理不同形状的输入
        orig_shape = x.shape
        orig_dtype = x.dtype
        
        # 确保数据类型匹配
        if self.dtype is not None and x.dtype != self.dtype:
            x = x.to(self.dtype)
        
        # 处理多维输入 (例如 [batch_size, seq_len, in_features])
        if len(orig_shape) > 2:
            batch_size = orig_shape[0]
            # 合并除批次维度外的所有前导维度
            x_reshaped = x.reshape(-1, self.in_features)
            
            # 应用LoRA: Aᵢx 然后 BᵢAᵢx
            x_reshaped = self.dropout(x_reshaped)
            a_out = self.lora_A(x_reshaped)  # [-1, rank]
            lora_output = self.lora_B(a_out)  # [-1, out_features]
            
            # 恢复原始形状
            output_shape = list(orig_shape)
            output_shape[-1] = self.out_features
            lora_output = lora_output.reshape(output_shape)
        else:
            # 处理标准二维输入 [batch_size, in_features]
            x = self.dropout(x)
            a_out = self.lora_A(x)  # [batch_size, rank]
            lora_output = self.lora_B(a_out)  # [batch_size, out_features]
        
        # 确保输出数据类型与输入一致
        if lora_output.dtype != orig_dtype:
            lora_output = lora_output.to(orig_dtype)
            
        return lora_output