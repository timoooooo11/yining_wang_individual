import json
from typing import List, Tuple
from metrics import evaluate_predictions_new, compute_group_consistency_new
from semantic_model import CrossEncoderScorer
import datetime
import os

#1.加载数据
with open("/home/paperspace/my_project/individual_project/data/generated_answers.json", "r", encoding="utf-8") as f:
    data = json.load(f)

text_pairs: List[Tuple[str, str]] = []
labels: List[int] = []
qid_list: List[int] = []

for item in data:
    pred = item.get("generated_answer", "")
    gt = item.get("ground_truth", "")
    label_str = item.get("label", "").strip()
    label = 1 if label_str in ["√", "✓"] else 0
    qid = item.get("id")

    text_pairs.append((pred, gt))
    labels.append(label)
    qid_list.append(qid)

#2.加载Fine-tuned CrossEncoder模型
print("Loading fine-tuned cross-encoder...")
model = CrossEncoderScorer("/home/paperspace/my_project/individual_project/finetuned_e5")

#3.计算相似度分数
print("Computing similarity scores...")
scores: List[float] = model.compute_similarity_scores(text_pairs)

#4.构造记录（供group consistency使用）
records = [
    {
        "qid": qid,
        "similarity_score": float(score),
        "generated_answer": pred,
        "ground_truth": gt,
        "label": label
    }
    for qid, score, pred, gt, label in zip(qid_list, scores, [p[0] for p in text_pairs], [p[1] for p in text_pairs], labels)
]

#5.评估整体性能
print("\nOverall Evaluation Metrics:")
results = evaluate_predictions_new(scores, labels, threshold=0.70, normalize=True)
for k, v in results.items():
    print(f"{k}: {v:.4f}")

#6.分组一致性评估
print("\nGroup Consistency Metrics:")
group_stats = compute_group_consistency_new(records)
for k, v in group_stats.items():
    print(f"{k}: {v:.4f}")

#7.统计标签&分数分布
label_distribution = {v: labels.count(v) for v in set(labels)}
score_range = (min(scores), max(scores))
print("Label Distribution:", label_distribution)
print("Score Range:", score_range[0], "to", score_range[1])

#8.保存评估结果
summary = results.copy()
summary.update(group_stats)
summary["Label Distribution"] = label_distribution
summary["Score Range"] = [float(score_range[0]), float(score_range[1])]

#构造保存路径
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = "/home/paperspace/my_project/individual_project/evaluation_results"
os.makedirs(output_dir, exist_ok=True)
summary_path = os.path.join(output_dir, f"eval_summary_{timestamp}.json")
details_path = os.path.join(output_dir, f"eval_details_{timestamp}.json")

# 保存 summary 和详细打分
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

with open(details_path, "w", encoding="utf-8") as f:
    json.dump(records, f, indent=2, ensure_ascii=False)

print(f"\nSaved summary to: {summary_path}")
print(f"Saved details to: {details_path}")