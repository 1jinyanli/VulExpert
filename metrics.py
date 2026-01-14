# evaluation/metrics.py
import numpy as np
from typing import Dict, List, Union
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def compute_metrics(preds: List[int], labels: List[int], task_ids: List[int] = None) -> Dict[str, float]:
    """
    计算漏洞检测的评估指标。
    
    Args:
        preds: 预测标签列表 (0 或 1)
        labels: 真实标签列表 (0 或 1)
        task_ids: 可选的每个样本的任务ID列表
        
    Returns:
        包含各种指标的字典，如果提供了task_ids则包含每个任务的指标
    """
    # 确保输入是numpy数组
    preds = np.array(preds)
    labels = np.array(labels)
    
    # 计算混淆矩阵
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    
    # 计算基本指标
    total = len(labels)
    positive = np.sum(labels == 1)
    negative = np.sum(labels == 0)
    
    # 计算准确率
    accuracy = accuracy_score(labels, preds)
    
    # 计算精确率、召回率和F1分数
    # 使用更安全的方式计算以避免除零错误
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # 计算其他有用的指标
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # 假阳性率
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # 假阴性率
    
    # 创建指标字典
    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "total_samples": total,
        "positive_samples": int(positive),
        "negative_samples": int(negative)
    }
    
    # 如果提供了task_ids，按任务计算指标
    if task_ids is not None:
        task_ids = np.array(task_ids)
        unique_tasks = np.unique(task_ids)
        
        for task_id in unique_tasks:
            # 获取当前任务的样本索引
            task_indices = np.where(task_ids == task_id)[0]
            
            if len(task_indices) > 0:
                # 获取当前任务的预测和标签
                task_preds = preds[task_indices]
                task_labels = labels[task_indices]
                
                # 计算当前任务的混淆矩阵
                task_cm = confusion_matrix(task_labels, task_preds)
                task_tn, task_fp, task_fn, task_tp = task_cm.ravel()
                
                # 计算当前任务的各项指标
                task_total = len(task_labels)
                task_positive = np.sum(task_labels == 1)
                task_negative = np.sum(task_labels == 0)
                
                task_precision = task_tp / (task_tp + task_fp) if (task_tp + task_fp) > 0 else 0
                task_recall = task_tp / (task_tp + task_fn) if (task_tp + task_fn) > 0 else 0
                task_f1 = 2 * (task_precision * task_recall) / (task_precision + task_recall) if (task_precision + task_recall) > 0 else 0
                task_fpr = task_fp / (task_fp + task_tn) if (task_fp + task_tn) > 0 else 0
                task_fnr = task_fn / (task_fn + task_tp) if (task_fn + task_tp) > 0 else 0
                
                # 创建任务特定的指标字典
                task_metrics = {
                    f"task_{task_id}_accuracy": accuracy_score(task_labels, task_preds),
                    f"task_{task_id}_precision": task_precision,
                    f"task_{task_id}_recall": task_recall,
                    f"task_{task_id}_f1": task_f1,
                    f"task_{task_id}_false_positive_rate": task_fpr,
                    f"task_{task_id}_false_negative_rate": task_fnr,
                    f"task_{task_id}_true_positives": int(task_tp),
                    f"task_{task_id}_true_negatives": int(task_tn),
                    f"task_{task_id}_false_positives": int(task_fp),
                    f"task_{task_id}_false_negatives": int(task_fn),
                    f"task_{task_id}_total_samples": task_total,
                    f"task_{task_id}_positive_samples": int(task_positive),
                    f"task_{task_id}_negative_samples": int(task_negative)
                }
                
                # 将任务特定指标添加到总体指标中
                metrics.update(task_metrics)
    
    return metrics