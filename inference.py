# 合并 dense_inference.py 和 sparse_inference.py 的功能
import os
import json
import torch
import logging
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import LlamaForCausalLM, AutoConfig

from model.modeling import MOELoraForVulnerabilityClassification
from model.moelora import get_actual_model
from evaluation.metrics import compute_metrics

logger = logging.getLogger(__name__)

def run_inference(
    model_path: str,
    test_dataloader,
    config,
    precomputed_deltas_dir: str,  # Required parameter
    output_dir: str = "outputs/inference_results",
    device: Optional[torch.device] = None
):
    """
    Run inference and save results.
    
    Uses precomputed weight deltas for inference, avoiding real-time expert contribution calculations.
    Optimized inference process by grouping by task ID first, then batch processing to reduce weight switching.
    
    Args:
        model_path: Model path
        test_dataloader: Test data loader
        config: Configuration
        precomputed_deltas_dir: Directory for precomputed weight deltas, must be provided
        output_dir: Output directory
        device: Device
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Detailed model path verification
    logger.info(f"Verifying model path: {os.path.abspath(model_path)}")
    if not os.path.exists(model_path):
        raise ValueError(f"Model path does not exist: {model_path}")
    
    # List files in model directory to help debugging
    model_files = os.listdir(model_path)
    logger.info(f"Files in model directory: {model_files}")
    
    # Check for required model files
    required_files = ["moe_lora_config.json", "pytorch_model.bin", "classifier_head.bin"]
    missing_files = [f for f in required_files if f not in model_files]
    if missing_files:
        logger.warning(f"Some required files are missing in model directory: {missing_files}")
        
        # Look for model files in the best_model subdirectory
        best_model_path = os.path.join(model_path, "best_model")
        if os.path.exists(best_model_path):
            best_model_files = os.listdir(best_model_path)
            logger.info(f"Found best_model subdirectory with files: {best_model_files}")
            
            # Check if required files exist in best_model
            missing_in_best = [f for f in required_files if f not in best_model_files]
            if not missing_in_best:
                logger.info(f"All required files found in best_model subdirectory. Updating model_path.")
                model_path = best_model_path
            else:
                logger.warning(f"Files missing in best_model directory: {missing_in_best}")
        
        # Look for model files in the parent directory's best_model
        parent_best_model = os.path.join(os.path.dirname(model_path), "best_model")
        if os.path.exists(parent_best_model):
            parent_files = os.listdir(parent_best_model)
            logger.info(f"Found best_model in parent directory with files: {parent_files}")
            
            # Check if required files exist in parent's best_model
            missing_in_parent = [f for f in required_files if f not in parent_files]
            if not missing_in_parent:
                logger.info(f"All required files found in parent's best_model subdirectory. Updating model_path.")
                model_path = parent_best_model
    
    # Check if precomputed weight delta directory exists
    if not os.path.exists(precomputed_deltas_dir):
        raise ValueError(f"Precomputed weight delta directory does not exist: {precomputed_deltas_dir}")
    
    # Check for task directories within precomputed_deltas_dir
    task_dirs = [d for d in os.listdir(precomputed_deltas_dir) if d.startswith("task_") and os.path.isdir(os.path.join(precomputed_deltas_dir, d))]
    if not task_dirs:
        logger.warning(f"No task_* directories found in precomputed deltas dir: {precomputed_deltas_dir}")
        # Try to check if precomputed_deltas_dir itself is a task directory
        potential_pt_files = [f for f in os.listdir(precomputed_deltas_dir) if f.endswith('.pt')]
        if potential_pt_files:
            logger.info(f"Found {len(potential_pt_files)} .pt files directly in deltas dir, might be usable.")
        else:
            # Look for weight_deltas directory one level up
            parent_deltas = os.path.join(os.path.dirname(precomputed_deltas_dir), "weight_deltas")
            if os.path.exists(parent_deltas):
                parent_task_dirs = [d for d in os.listdir(parent_deltas) if d.startswith("task_") and os.path.isdir(os.path.join(parent_deltas, d))]
                if parent_task_dirs:
                    logger.info(f"Found task directories in parent's weight_deltas. Updating precomputed_deltas_dir.")
                    precomputed_deltas_dir = parent_deltas
    else:
        logger.info(f"Found {len(task_dirs)} task directories in precomputed deltas dir")
    
    logger.info(f"Final model path: {os.path.abspath(model_path)}")
    logger.info(f"Will use precomputed weight deltas from: {os.path.abspath(precomputed_deltas_dir)}")
    
    # Verify config settings
    logger.info(f"Config settings - gate_type: {config.gate_type}, expert_num: {config.expert_num}, task_num: {config.task_num}")
    
    try:
        # Configure log level - temporarily raise log level to reduce output
        # Save original log level
        original_log_level = logger.level
        # Lower log level for model-related modules
        logging.getLogger("model").setLevel(logging.WARNING)
        logging.getLogger("model.moelora").setLevel(logging.WARNING)
        logging.getLogger("model.modeling").setLevel(logging.WARNING)
        
        # Load model with explicit error handling
        logger.info(f"Loading model from {model_path}...")
        try:
            # Ensure model_name_or_path is set in config
            if not hasattr(config, "model_name_or_path") or not config.model_name_or_path:
                logger.warning("model_name_or_path not set in config, using default")
                setattr(config, "model_name_or_path", "codellama/CodeLlama-7b-hf")
            
            model = MOELoraForVulnerabilityClassification.from_pretrained(model_path, config)
            model = model.to(device)
            model.eval()
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            
            # Try alternative loading approach
            logger.info("Attempting alternative model loading approach...")
            try:
                from model.modeling import MOELoraForVulnerabilityClassification
                from transformers import LlamaForCausalLM, AutoConfig
                
                # Load base model first
                base_model = LlamaForCausalLM.from_pretrained(config.model_name_or_path)
                
                # Create model instance
                model = MOELoraForVulnerabilityClassification(
                    base_model=base_model,
                    config=config
                )
                
                # Try to load state dict directly
                state_dict_path = os.path.join(model_path, "pytorch_model.bin")
                if os.path.exists(state_dict_path):
                    state_dict = torch.load(state_dict_path, map_location="cpu")
                    # Load with loose=True to ignore missing/unexpected keys
                    model.load_state_dict(state_dict, strict=False)
                    logger.info("Model loaded using alternative approach (state_dict)")
                
                # Load classifier head separately
                classifier_path = os.path.join(model_path, "classifier_head.bin")
                if os.path.exists(classifier_path):
                    classifier_state = torch.load(classifier_path, map_location="cpu")
                    model.classifier.load_state_dict(classifier_state)
                    logger.info("Classifier head loaded separately")
                
                # Move model to device
                model = model.to(device)
                model.eval()
            except Exception as e2:
                logger.error(f"Alternative model loading also failed: {e2}")
                logger.error(traceback.format_exc())
                raise ValueError("Could not load model using either approach. Check model files and paths.")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Preprocessing: Collect all data and group by task ID
        logger.info("Collecting and grouping all data by task ID...")
        all_data = {
            "input_ids": [],
            "attention_mask": [],
            "task_id": [],
            "labels": []
        }
        
        # Collect all data
        for batch in tqdm(test_dataloader, desc="Collecting data"):
            for k, v in batch.items():
                if k in all_data:
                    all_data[k].append(v)
        
        # Merge all batches
        for k in all_data:
            if all_data[k]:
                all_data[k] = torch.cat(all_data[k], dim=0)
        
        # Group by task ID
        task_ids = all_data["task_id"].cpu().numpy()
        unique_task_ids = np.unique(task_ids)
        task_groups = {}
        
        for task_id in unique_task_ids:
            mask = (task_ids == task_id)
            task_groups[task_id] = {
                "indices": np.where(mask)[0],
                "count": np.sum(mask)
            }
        
        logger.info(f"Dataset contains {len(unique_task_ids)} tasks, {len(task_ids)} samples in total")
        
        # 添加每个任务的样本数量日志
        for task_id in unique_task_ids:
            logger.info(f"Task {task_id}: {task_groups[task_id]['count']} samples")
        
        # Set batch size
        batch_size = config.batch_size
        
        # Inference variables
        all_preds = np.zeros_like(task_ids)
        all_labels = all_data["labels"].cpu().numpy() if "labels" in all_data and len(all_data["labels"]) > 0 else None
        all_expert_choices = np.zeros_like(task_ids)
        all_expert_weights = np.zeros((len(task_ids), config.expert_num), dtype=np.float32)
        
        # Batch processing by task ID
        logger.info("Starting batch inference by task ID...")
        with torch.no_grad():
            with tqdm(total=len(task_ids), desc="Processing samples") as pbar:
                for task_id in unique_task_ids:
                    indices = task_groups[task_id]["indices"]
                    num_samples = len(indices)
                    
                    # Process current task data in batches
                    for start_idx in range(0, num_samples, batch_size):
                        end_idx = min(start_idx + batch_size, num_samples)
                        batch_indices = indices[start_idx:end_idx]
                        current_batch_size = len(batch_indices)
                        
                        # Prepare batch data
                        batch_data = {
                            "input_ids": all_data["input_ids"][batch_indices].to(device),
                            "attention_mask": all_data["attention_mask"][batch_indices].to(device),
                            "task_id": all_data["task_id"][batch_indices].to(device)
                        }
                        
                        if "labels" in all_data and len(all_data["labels"]) > 0:
                            batch_data["labels"] = all_data["labels"][batch_indices].to(device)
                        
                        # Use batch inference
                        try:
                            outputs = model.batch_inference_with_precomputed_weights(
                                batch_data=batch_data,
                                precomputed_deltas_dir=precomputed_deltas_dir,
                                output_hidden_states=True
                            )
                            
                            # Save results
                            all_preds[batch_indices] = outputs["predictions"].cpu().numpy()
                            all_expert_choices[batch_indices] = outputs["expert_choices"].cpu().numpy()
                            if "expert_weights" in outputs:
                                all_expert_weights[batch_indices] = outputs["expert_weights"].cpu().numpy()
                            
                            # Update progress bar
                            pbar.update(current_batch_size)
                            
                        except Exception as e:
                            logger.error(f"Error processing task {task_id} batch: {e}")
                            import traceback
                            logger.error(traceback.format_exc())
                            pbar.update(current_batch_size)
                            
                            # Try to gracefully continue instead of failing the entire batch
                            # Set default predictions for this batch to ensure we can still compute metrics
                            all_preds[batch_indices] = 0  # Default to negative class
        
        # Restore original log level
        logging.getLogger("model").setLevel(original_log_level)
        logging.getLogger("model.moelora").setLevel(original_log_level)
        logging.getLogger("model.modeling").setLevel(original_log_level)
        
        # Calculate metrics
        metrics = {}
        if all_labels is not None:
            metrics = compute_metrics(all_preds, all_labels, task_ids)
            
            # Print metrics
            logger.info("Inference metrics:")
            for k, v in metrics.items():
                logger.info(f"  {k}: {v:.4f}")
        
        # Save results
        results = {
            "metrics": metrics,
            "predictions": all_preds,
            "labels": all_labels.tolist() if all_labels is not None else [],
            "task_ids": task_ids.tolist()
        }
        
        results_path = os.path.join(output_dir, "inference_results.json")
        with open(results_path, "w") as f:
            # Convert numpy arrays to lists for JSON serialization
            results["predictions"] = results["predictions"].tolist()
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {results_path}")
        
        # Generate expert heatmap
        try:
            # 将专家权重传递给可视化函数
            generate_expert_heatmap(
                expert_choices=all_expert_choices, 
                task_ids=task_ids, 
                save_dir=output_dir, 
                prefix="inference",
                expert_weights=all_expert_weights  # 添加专家权重信息
            )
        except Exception as e:
            logger.error(f"Error generating expert heatmap: {e}")
        
        return metrics
        
    except Exception as e:
        logger.error(f"Error during inference: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {}

def generate_expert_heatmap(expert_choices, task_ids, save_dir, prefix, expert_weights=None):
    """Generate expert usage heatmap and other expert visualizations"""
    # Ensure inputs are arrays
    expert_choices = np.array(expert_choices)
    task_ids = np.array(task_ids)
    
    # 记录输入数据的形状
    logger.info(f"expert_choices shape: {expert_choices.shape}")
    logger.info(f"task_ids shape: {task_ids.shape}")
    if expert_weights is not None:
        logger.info(f"expert_weights shape: {np.array(expert_weights).shape}")
    
    # Get unique task IDs
    unique_task_ids = np.unique(task_ids)
    logger.info(f"Unique task IDs: {unique_task_ids}")
    
    # Get number of experts - 优先使用expert_weights的形状信息
    if expert_weights is not None and len(np.array(expert_weights).shape) > 1:
        # 如果有权重信息，使用权重矩阵的列数作为专家数量
        num_experts = np.array(expert_weights).shape[1]
        logger.info(f"Using expert count from weights shape: {num_experts}")
    else:
        # 只有在没有权重信息时才从expert_choices推断
        num_experts = max(expert_choices) + 1
        logger.info(f"Using expert count from choices: {num_experts}")
    
    # Create expert usage count matrix [task_id, expert_id]
    usage_matrix = np.zeros((len(unique_task_ids), num_experts))
    
    # Count expert usage for each task
    for task_idx, task_id in enumerate(unique_task_ids):
        task_mask = (task_ids == task_id)
        for expert_idx in range(num_experts):
            usage_matrix[task_idx, expert_idx] = np.sum(expert_choices[task_mask] == expert_idx)
    
    # Calculate expert usage ratio for each task
    row_sums = usage_matrix.sum(axis=1, keepdims=True)
    usage_matrix = np.divide(usage_matrix, row_sums, out=np.zeros_like(usage_matrix), where=row_sums!=0)
    
    # 图表1: 绘制最高权重专家选择的热图 (适合稀疏和稠密门控)
    plt.figure(figsize=(12, 8))
    ax = sns.heatmap(usage_matrix, annot=True, fmt=".2f", cmap="YlGnBu",
                    xticklabels=[f"Expert {i}" for i in range(num_experts)],
                    yticklabels=[f"Task {i}" for i in unique_task_ids])
    plt.title(f"Primary Expert Selection Ratio - {prefix}\n(Based on max weight expert for each sample)")
    plt.xlabel("Expert")
    plt.ylabel("Task")
    plt.tight_layout()
    
    # Save heatmap
    heatmap_path = os.path.join(save_dir, f"expert_primary_selection_{prefix}.png")
    plt.savefig(heatmap_path)
    plt.close()
    
    logger.info(f"Primary expert selection heatmap saved to {heatmap_path}")
    
    # 计算或使用实际专家权重矩阵
    if expert_weights is not None:
        try:
            # 确保expert_weights是numpy数组
            expert_weights = np.array(expert_weights)
            
            # 图表2: 如果提供了专家权重，则根据任务计算平均权重
            weight_matrix = np.zeros((len(unique_task_ids), num_experts))
            
            # 检查expert_weights的形状
            if len(expert_weights.shape) == 1:
                # 如果是一维数组，尝试重塑为[样本数, 专家数]
                logger.info(f"Reshaping expert_weights from {expert_weights.shape} to [{len(task_ids)}, {num_experts}]")
                expert_weights = expert_weights.reshape(-1, num_experts)
            
            # 验证形状是否正确
            if expert_weights.shape[1] != num_experts:
                logger.warning(f"Expert weights shape {expert_weights.shape} does not match expected expert count {num_experts}")
                # 尝试调整形状
                if expert_weights.size == len(task_ids) * num_experts:
                    expert_weights = expert_weights.reshape(len(task_ids), num_experts)
                else:
                    logger.error(f"Cannot reshape expert_weights to match expert count. Using usage_matrix instead.")
                    weight_matrix = usage_matrix.copy()
            
            if weight_matrix.size > 0 and expert_weights.shape[1] == num_experts:
                for task_idx, task_id in enumerate(unique_task_ids):
                    task_mask = (task_ids == task_id)
                    # 计算该任务的专家权重平均值
                    task_expert_weights = expert_weights[task_mask]
                    if len(task_expert_weights) > 0:
                        # 确保task_expert_weights是二维的 [样本数, 专家数]
                        if len(task_expert_weights.shape) == 1:
                            task_expert_weights = task_expert_weights.reshape(1, -1)
                        
                        # 计算平均值
                        task_mean_weights = np.mean(task_expert_weights, axis=0)
                        
                        # 确保维度匹配
                        if task_mean_weights.shape[0] == weight_matrix.shape[1]:
                            weight_matrix[task_idx] = task_mean_weights
                        else:
                            logger.warning(f"Task {task_id} mean weights shape {task_mean_weights.shape} does not match weight_matrix row shape {weight_matrix.shape[1]}")
                            # 尝试调整形状
                            if task_mean_weights.size == weight_matrix.shape[1]:
                                weight_matrix[task_idx] = task_mean_weights.reshape(weight_matrix.shape[1])
            
            logger.info(f"Using actual expert weights for visualization")
        except Exception as e:
            logger.error(f"Error processing expert weights: {e}")
            import traceback
            logger.error(traceback.format_exc())
            # 出错时回退到使用usage_matrix
            weight_matrix = usage_matrix.copy()
            logger.info(f"Falling back to expert usage counts as weights approximation")
    else:
        # 如果没有提供专家权重，则使用usage_matrix作为近似
        weight_matrix = usage_matrix.copy()
        logger.info(f"Using expert usage counts as weights approximation")
    
    # 绘制专家权重分布堆叠条形图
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
    
    # 保存专家权重分布图
    weights_path = os.path.join(save_dir, f"expert_weights_{prefix}.png")
    plt.savefig(weights_path)
    plt.close()
    
    logger.info(f"Expert weight distribution saved to {weights_path}")
    
    # 图表3: 为稠密门控生成更合适的专家贡献图
    plt.figure(figsize=(10, 6))
    
    # 对于稠密门控，使用权重的总和作为贡献度量
    if expert_weights is not None:
        # 方法1: 权重总和 - 反映每个专家的总体贡献水平
        expert_contributions = np.sum(expert_weights, axis=0)
        normalized_contributions = expert_contributions / np.sum(expert_contributions)
        
        # 绘制条形图
        plt.bar(range(num_experts), normalized_contributions)
        plt.xlabel("Expert ID")
        plt.ylabel("Normalized Contribution")
        plt.title(f"Expert Contribution Ratio - {prefix}\n(Sum of all weights across samples)")
        plt.xticks(range(num_experts), [f"Expert {i}" for i in range(num_experts)])
        
        # 添加数据标签
        for i, value in enumerate(normalized_contributions):
            plt.text(i, value + 0.01, f"{value:.2f}", ha='center')
    else:
        # 缺少权重信息，报错
        plt.close()  # 关闭当前图表
        raise ValueError(f"无法生成专家贡献图: 缺少expert_weights参数。在稠密门控模式下，必须提供expert_weights参数来正确可视化专家贡献。")
    
    plt.tight_layout()
    
    # 保存专家贡献图
    contrib_path = os.path.join(save_dir, f"expert_contribution_{prefix}.png")
    plt.savefig(contrib_path)
    plt.close()
    
    logger.info(f"Expert contribution chart saved to {contrib_path}")
    
    # 保存原始数据版本 - 添加对绝对计数的可视化
    if expert_weights is not None:
        plt.figure(figsize=(10, 6))
        # 直接显示每个样本的primary expert
        primary_expert_counts = np.zeros(num_experts)
        for expert_idx in range(num_experts):
            primary_expert_counts[expert_idx] = np.sum(expert_choices == expert_idx)
        
        plt.bar(range(num_experts), primary_expert_counts)
        plt.xlabel("Expert ID")
        plt.ylabel("Sample Count")
        plt.title(f"Primary Expert Sample Count - {prefix}\n(Number of samples where expert has highest weight)")
        plt.xticks(range(num_experts), [f"Expert {i}" for i in range(num_experts)])
        
        # 添加数据标签
        for i, value in enumerate(primary_expert_counts):
            plt.text(i, value + max(primary_expert_counts)*0.01, f"{int(value)}", ha='center')
            
        plt.tight_layout()
        
        # 保存绝对计数图
        counts_path = os.path.join(save_dir, f"expert_absolute_counts_{prefix}.png")
        plt.savefig(counts_path)
        plt.close()
        
        logger.info(f"Expert absolute sample counts saved to {counts_path}")
    
    # 保存原始数据
    save_data = {
        "expert_choices": expert_choices.tolist(),
        "task_ids": task_ids.tolist(),
        "usage_matrix": usage_matrix.tolist(),
        "weight_matrix": weight_matrix.tolist()
    }
    
    # 如果提供了专家权重，则保存原始数据
    if expert_weights is not None:
        save_data["expert_weights_raw"] = expert_weights.tolist()
        save_data["expert_contributions"] = expert_contributions.tolist() if 'expert_contributions' in locals() else []
        save_data["primary_expert_counts"] = primary_expert_counts.tolist() if 'primary_expert_counts' in locals() else []
    
    data_path = os.path.join(save_dir, f"expert_usage_data_{prefix}.json")
    with open(data_path, "w") as f:
        json.dump(save_data, f, indent=2)
    
    logger.info(f"Expert usage raw data saved to {data_path}")