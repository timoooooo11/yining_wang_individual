import os
from evaluate.data_loader import load_labeled_data
from evaluate.semantic_model import CrossEncoderScorer
from evaluate.metrics import evaluate_predictions

# === 工具函数 ===
def frange(start, stop, step):
    while start <= stop:
        yield start
        start += step

# 1. 加载数据
data_path = os.path.join(
    os.path.dirname(__file__),
    "../data/reformatted_gpt_o1_responses_with_labels.json"
)
documents, _ = load_labeled_data(data_path)

# 2. 构造 sentence-reference 对及其真实标签
sentence_reference_pairs = []
true_labels = []

for doc in documents:
    sentence = doc.content
    reference = doc.meta["ground_truth"]
    label = 1 if doc.meta["label"] in ["√", 1, "1", True] else 0

    sentence_reference_pairs.append((sentence, reference))
    true_labels.append(label)

# 3. 加载 CrossEncoder 模型并一次性计算所有相似度
scorer = CrossEncoderScorer()
similarity_scores = scorer.compute_similarity_scores(sentence_reference_pairs)

# 4. Grid Search 阈值，评估不同点的 F1 表现
print("🔍 Searching optimal threshold in [0.40, 0.60]...\n")
best_threshold = None
best_f1 = -1
results_by_threshold = []

for threshold in [round(x, 2) for x in list(frange(0.40, 0.61, 0.01))]:
    results = evaluate_predictions(similarity_scores, true_labels, threshold)
    f1 = results["F1 Score"]
    results_by_threshold.append((threshold, f1))
    
    print(f"Threshold {threshold:.2f} → F1 Score: {f1:.4f}")
    
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

print(f"Loaded model: {scorer.model_name}")
print("\nBest Threshold:", best_threshold)
print(f"Best F1 Score: {best_f1:.4f}")


