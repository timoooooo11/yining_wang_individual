#实现F1，MSE等分数打分
from typing import List, Dict
from sklearn.metrics import (
    f1_score, mean_squared_error, accuracy_score,
    precision_score, recall_score, roc_auc_score
)
from collections import defaultdict
import numpy as np

def normalize_scores(scores: List[float]) -> List[float]:
    #将任意一组相似度/回归分数线性归一化到 [0,1] 区间
    min_score = min(scores)
    max_score = max(scores)
    if max_score == min_score:
        return [0.5] * len(scores)
    return [(s - min_score) / (max_score - min_score) for s in scores]

def evaluate_predictions(similarity_scores: List[float], labels: List[int], threshold: float = 0.5):
    #基于阈值对similarity_scores进行二值分类，然后计算F1，MSE，Accuracy等
    #param similarity_scores: 模型输出的相似度分数（0~1）
    #param labels: Ground Truth 标签（0 或 1）
    #param threshold: 判断为“相关”的最小相似度
    #return: dict，包含 F1, MSE, Accuracy等
    predicted_labels = [1 if score >= threshold else 0 for score in similarity_scores]
    
    return {
        "F1 Score": f1_score(labels, predicted_labels),
        "Precision": precision_score(labels, predicted_labels),
        "Recall": recall_score(labels, predicted_labels),
        "Accuracy": accuracy_score(labels, predicted_labels),
        "Mean Squared Error": mean_squared_error(labels, predicted_labels),
        "ROC AUC": roc_auc_score(labels, similarity_scores),
        "Similarity Threshold": threshold
    }

    
def compute_group_consistency(records: List[dict]) -> Dict[str, float]:
    #计算 Group Consistency（组内相似度分数的一致性）
    #param records: 每条记录包含 'qid' 和 'similarity_score'
    #return: group-level consistency，例如 std 和 range
    grouped = defaultdict(list)
    for record in records:
        grouped[record["qid"]].append(record["similarity_score"])
        
    stds = []
    ranges = []
    
    for scores in grouped.values():
        if len(scores) > 1:
            stds.append(np.std(scores))
            ranges.append(max(scores) - min(scores))
            
    return {
        "Average Std of Groups": float(np.mean(stds)) if stds else 0.0,
        "Average Range of Groups": float(np.mean(ranges)) if ranges else 0.0
    }

def evaluate_predictions_new(
    similarity_scores: List[float],
    labels: List[int],
    threshold: float = 0.5,
    normalize: bool = True
) -> Dict[str, float]:
    """
    用于评估基于相似度的问答匹配任务，返回多个常用指标。
    
    Args:
        similarity_scores: 模型输出的分数（可为回归值）
        labels: Ground Truth 标签 0 或 1
        threshold: 二分类的分界值（在归一化后分数上）
        normalize: 是否对 similarity_scores 做归一化

    Returns:
        dict: F1, Precision, Recall, Accuracy, MSE, ROC AUC, Threshold
    """
    if normalize:
        similarity_scores = normalize_scores(similarity_scores)

    binary_preds = [1 if score >= threshold else 0 for score in similarity_scores]

    return {
        "F1 Score": f1_score(labels, binary_preds),
        "Precision": precision_score(labels, binary_preds),
        "Recall": recall_score(labels, binary_preds),
        "Accuracy": accuracy_score(labels, binary_preds),
        "Mean Squared Error": mean_squared_error(labels, binary_preds),
        #"ROC AUC": roc_auc_score(labels, similarity_scores),
        "Similarity Threshold": threshold
    }
    
def compute_group_consistency_new(records: List[dict]) -> Dict[str, float]:
    """
    评估每个问题下生成回答的分数一致性std 与 range。
    
    Args:
        records: 包含字段 {'qid', 'similarity_score'} 的字典列表

    Returns:
        dict: 平均标准差与平均极差
    """
    grouped = defaultdict(list)
    for record in records:
        grouped[record["qid"]].append(record["similarity_score"])

    stds, ranges = [], []
    for scores in grouped.values():
        if len(scores) > 1:
            stds.append(np.std(scores))
            ranges.append(max(scores) - min(scores))

    return {
        "Average Std of Groups": float(np.mean(stds)) if stds else 0.0,
        "Average Range of Groups": float(np.mean(ranges)) if ranges else 0.0
    }
