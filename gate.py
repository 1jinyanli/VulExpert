# model/gate.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import math

class DenseGate(nn.Module):
    """
    Dense gate for MOE Lora.
    计算公式: ωj = Softmax(WTej)
    
    其中:
    - ej ∈ R^dT: 任务j的嵌入向量，是任务嵌入矩阵E的第j列
    - WT ∈ R^(N×dT): 变换矩阵
    - ωj ∈ R^N: 专家权重向量
    """
    
    def __init__(self, task_embedding_dim: int, expert_num: int):
        """
        初始化稠密门控网络
        
        Args:
            task_embedding_dim: 任务嵌入维度 (dT)
            expert_num: 专家数量 (N)
        """
        super().__init__()
        # 变换矩阵 WT ∈ R^(N×dT)
        self.WT = nn.Parameter(torch.Tensor(expert_num, task_embedding_dim))
        
        # 初始化WT为小值
        nn.init.normal_(self.WT, mean=0.0, std=0.01)
    
    def forward(self, task_embedding: torch.Tensor) -> torch.Tensor:
        """
        计算专家权重: ωj = Softmax(WTej)
        
        Args:
            task_embedding (ej): [batch_size, task_embedding_dim] 任务嵌入向量
            
        Returns:
            专家权重 (ωj): [batch_size, expert_num]
        """
        # 确保task_embedding启用了梯度计算
        if not task_embedding.requires_grad:
            task_embedding.requires_grad_(True)
            
        # 1. 计算 WTej
        # WT: [N×dT], ej: [batch_size, dT] -> [batch_size, N]
        logits = torch.matmul(task_embedding, self.WT.t())
        
        # 2. 应用softmax得到专家权重 ωj
        # ωj: [batch_size, N]
        weights = F.softmax(logits, dim=-1)
        
        return weights

class SparseGate(nn.Module):
    """
    Sparse gate for MOE Lora.
    计算公式: ωj = Softmax(Top(WTej, K))
    
    其中:
    - ej ∈ R^dT: 任务j的嵌入向量
    - WT ∈ R^(N×dT): 变换矩阵
    - K: top-k专家数量
    - ωj ∈ R^N: 专家权重向量
    
    Top(x, K) = {
        xi  if xi in top K elements of x
        0   otherwise
    }
    """
    
    def __init__(self, task_embedding_dim: int, expert_num: int, top_k: int = 2):
        super().__init__()
        # 变换矩阵 WT ∈ R^(N×dT)
        self.WT = nn.Parameter(torch.Tensor(expert_num, task_embedding_dim))
        self.top_k = top_k
        
        # 初始化WT为小值
        nn.init.normal_(self.WT, mean=0.0, std=0.01)
    
    def forward(self, task_embedding: torch.Tensor) -> torch.Tensor:
        """
        Args:
            task_embedding (ej): [batch_size, task_embedding_dim]
            
        Returns:
            ωj: [batch_size, expert_num]
        """
        # 1. 计算 WTej
        logits = F.linear(task_embedding, self.WT)  # [batch_size, expert_num]
        
        # 2. 找到前K个最大值并创建掩码
        top_k_values, top_k_indices = torch.topk(logits, self.top_k, dim=-1)
        
        # 3. 创建掩码矩阵，实现Top函数
        mask = torch.zeros_like(logits)
        mask.scatter_(-1, top_k_indices, 1.0)
        
        # 4. 应用Top函数：保留top-k位置的值，其他位置设为0
        masked_logits = logits * mask
        
        # 5. 应用softmax得到ωj
        weights = F.softmax(masked_logits, dim=-1)
        
        return weights