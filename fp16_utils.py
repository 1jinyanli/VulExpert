# utils/fp16_utils.py
import torch
from typing import Optional, Tuple

def init_fp16():
    """检查是否可以使用FP16训练"""
    if torch.cuda.is_available():
        # 检查CUDA是否支持FP16
        if torch.cuda.get_device_capability()[0] >= 7:
            return True
        else:
            print("Warning: GPU does not support FP16 training. Using FP32 instead.")
            return False
    else:
        print("Warning: CUDA not available. Using CPU with FP32.")
        return False

# We'll use PyTorch's native AMP instead of a custom scaler
# This class is kept for backward compatibility but will delegate to torch.cuda.amp.GradScaler
class FP16Scaler:
    """
    FP16 gradient scaler wrapper for PyTorch's native AMP.
    """
    
    def __init__(self, init_scale: float = 2**16, scale_factor: float = 2.0, backoff_factor: float = 0.5, growth_interval: int = 2000):
        self.scaler = torch.cuda.amp.GradScaler(
            init_scale=init_scale,
            growth_factor=scale_factor,
            backoff_factor=backoff_factor,
            growth_interval=growth_interval
        )
    
    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        """Scale the loss."""
        return self.scaler.scale(loss)
    
    def step(self, optimizer):
        """Update weights using the optimizer."""
        self.scaler.step(optimizer)
    
    def update(self):
        """Update the scale factor."""
        self.scaler.update()
    
    def unscale_(self, optimizer):
        """Unscale gradients."""
        self.scaler.unscale_(optimizer)
    
    def state_dict(self):
        """Get state dictionary."""
        return self.scaler.state_dict()
    
    def load_state_dict(self, state_dict):
        """Load state dictionary."""
        self.scaler.load_state_dict(state_dict)