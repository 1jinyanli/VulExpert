# utils/checkpoint_utils.py
import os
import torch
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch: int,
    step: int,
    metrics: Dict[str, float],
    output_dir: str,
    is_best: bool = False,
    save_optimizer: bool = True
):
    """Save model checkpoint."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(output_dir, f"checkpoint-{epoch}-{step}")
    os.makedirs(model_path, exist_ok=True)
    
    # Save model state
    model.save_pretrained(model_path)
    
    # Save training state
    training_state = {
        "epoch": epoch,
        "step": step,
        "metrics": metrics
    }
    
    if save_optimizer:
        training_state["optimizer"] = optimizer.state_dict()
        training_state["scheduler"] = scheduler.state_dict() if scheduler else None
    
    torch.save(training_state, os.path.join(model_path, "training_state.pt"))
    
    # Save best model separately
    if is_best:
        best_path = os.path.join(output_dir, "best_model")
        os.makedirs(best_path, exist_ok=True)
        
        # Save model state
        model.save_pretrained(best_path)
        
        # Save metrics
        torch.save({"metrics": metrics}, os.path.join(best_path, "best_metrics.pt"))
        
        logger.info(f"Saved best model to {best_path}")
    
    logger.info(f"Saved checkpoint to {model_path}")
    
    return model_path

def load_checkpoint(
    model,
    optimizer = None,
    scheduler = None,
    checkpoint_path: str = None
):
    """Load model checkpoint."""
    if not os.path.exists(checkpoint_path):
        logger.warning(f"Checkpoint path {checkpoint_path} does not exist")
        return 0, 0, {}
    
    # Load model
    model.load_pretrained(checkpoint_path)
    
    # Load training state
    training_state_path = os.path.join(checkpoint_path, "training_state.pt")
    if os.path.exists(training_state_path):
        training_state = torch.load(training_state_path, map_location="cpu")
        epoch = training_state.get("epoch", 0)
        step = training_state.get("step", 0)
        metrics = training_state.get("metrics", {})
        
        # Load optimizer and scheduler
        if optimizer is not None and "optimizer" in training_state:
            optimizer.load_state_dict(training_state["optimizer"])
        
        if scheduler is not None and "scheduler" in training_state:
            scheduler.load_state_dict(training_state["scheduler"])
        
        logger.info(f"Loaded checkpoint from {checkpoint_path} at epoch {epoch}, step {step}")
        return epoch, step, metrics
    
    logger.warning(f"No training state found in {checkpoint_path}")
    return 0, 0, {}