# 串联加载数据、句子相似度计算与评估指标输出
from evaluate.data_loader import load_labeled_data
from evaluate.semantic_model import SemanticScorer, CrossEncoderScorer
from evaluate.metrics import evaluate_predictions, compute_group_consistency,evaluate_predictions_new, compute_group_consistency_new
from evaluate.save_results import save_evaluation_results
import os

#1: 加载数据
data_path = os.path.join(
    os.path.dirname(__file__),
    "/home/paperspace/my_project/individual_project/data/reformatted_gpt_o1_responses_with_labels.json"
)
documents, qa_pairs = load_labeled_data(data_path)

#2: 初始化Cross-Encoder模型
scorer = CrossEncoderScorer(model_name="/home/paperspace/my_project/individual_project/finetuned_e5")

#3: 计算每个句子的相似度得分
sentence_level_records = []
similarity_scores = []
true_labels = []

for doc in documents:
    sentence = doc.content
    reference = doc.meta["ground_truth"]
    label = 1 if doc.meta["label"] in ["√", 1, "1", True] else 0

    score = scorer.compute_similarity_scores([(sentence, reference)])[0]
    score = float(score)  
    pred_label = int(score >= 0.5)

    similarity_scores.append(score)
    true_labels.append(label)

    sentence_level_records.append({
        "qid": doc.meta["qid"],
        "pair_index": doc.meta["pair_index"],
        "sentence": sentence,
        "reference": reference,
        "similarity_score": score,
        "true_label": label,
        "predicted_label": pred_label
    })

#tep 4: 执行评估
results = evaluate_predictions(similarity_scores, true_labels, threshold=0.70)
consistency = compute_group_consistency(sentence_level_records)
results.update(consistency)

#5: 输出并保存结果
save_evaluation_results(results, sentence_level_records)

print("\nEvaluation Results:")
for key, value in results.items():
    print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")