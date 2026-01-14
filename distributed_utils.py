# utils/distributed_utils.py
import os
import torch
import torch.distributed as dist
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)

def setup_distributed(backend: str = "gloo") -> Tuple[int, int]:
    """
    Initialize distributed training.
    
    Args:
        backend: Distributed backend to use
        
    Returns:
        Tuple of (local_rank, world_size)
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        # Initialize process group
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        
        # Initialize process group if not already initialized
        if not dist.is_initialized():
            logger.info(f"Initializing distributed training with backend={backend}, rank={rank}, world_size={world_size}")
            # Initialize process group
            if backend == "nccl" and not torch.cuda.is_available():
                logger.warning("NCCL backend requested but CUDA is not available. Falling back to gloo backend.")
                backend = "gloo"
            dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        
        # Set device only if CUDA is available
        if torch.cuda.is_available():
            if backend == "nccl":
                torch.cuda.set_device(local_rank)
            else:
                # For gloo backend, we can use any available GPU
                torch.cuda.set_device(local_rank % torch.cuda.device_count())
        
        logger.info(f"Distributed training initialized: rank={rank}, local_rank={local_rank}, world_size={world_size}, backend={backend}")
        return local_rank, world_size
    else:
        # Not in distributed environment
        logger.info("No distributed environment detected, running in single process mode")
        return 0, 1

def is_distributed() -> bool:
    """Check if distributed training is initialized."""
    return dist.is_available() and dist.is_initialized()

def get_rank() -> int:
    """Get process rank."""
    if is_distributed():
        return dist.get_rank()
    return 0

def get_world_size() -> int:
    """Get world size."""
    if is_distributed():
        return dist.get_world_size()
    return 1

def is_main_process() -> bool:
    """Check if this is the main process."""
    return get_rank() == 0

def synchronize():
    """Synchronize all processes."""
    if is_distributed():
        dist.barrier()

def broadcast_object(obj, src=0):
    """
    Broadcast an object from src to all processes.
    
    Args:
        obj: Python object to broadcast
        src: Source rank
        
    Returns:
        Object on all ranks
    """
    if not is_distributed():
        return obj
    
    obj_list = [obj]
    dist.broadcast_object_list(obj_list, src=src)
    return obj_list[0]

def reduce_dict(input_dict, average=True):
    """
    Reduce dictionary values across all processes.
    
    Args:
        input_dict: Dictionary with torch tensor values
        average: Whether to average or sum the values
        
    Returns:
        Reduced dictionary
    """
    if not is_distributed():
        return input_dict
    
    world_size = get_world_size()
    
    # Convert dict to list of key-value pairs
    names = []
    values = []
    for k, v in sorted(input_dict.items()):
        names.append(k)
        values.append(v)
    
    # Reduce all values
    values = torch.stack(values, dim=0)
    dist.all_reduce(values)
    
    if average:
        values /= world_size
    
    # Return to dictionary format
    reduced_dict = {k: v for k, v in zip(names, values)}
    
    return reduced_dict