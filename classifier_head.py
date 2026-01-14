# model/classifier_head.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class VulnerabilityClassifier(nn.Module):
    """Classifier head for vulnerability detection."""
    
    def __init__(self, hidden_size: int, dropout_prob: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(hidden_size, 2)  # Binary classification
    
    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        # 获取 hidden_states 的数据类型，确保分类器权重匹配
        weight_dtype = self.classifier.weight.dtype
        if hidden_states.dtype != weight_dtype:
            hidden_states = hidden_states.to(weight_dtype)
        
        # Get the representation of the [CLS] token or use sequence pooling
        if attention_mask is not None:
            # 确保 attention_mask 也具有正确的数据类型
            if attention_mask.dtype != hidden_states.dtype:
                attention_mask = attention_mask.to(hidden_states.dtype)
                
            # Use masked pooling
            masked_hidden = hidden_states * attention_mask.unsqueeze(-1)
            pool_states = masked_hidden.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True)
        else:
            # Use mean pooling
            pool_states = hidden_states.mean(dim=1)
        
        pool_states = self.dropout(pool_states)
        logits = self.classifier(pool_states)
        
        return logits