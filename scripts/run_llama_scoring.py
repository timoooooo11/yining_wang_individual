import os
import sys
import json
import time
from typing import List
from haystack import Document

# 添加根目录到 sys.path，确保能导入 evaluate 和 pipeline 模块
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from evaluate.metrics import evaluate_predictions_new, compute_group_consistency_new
from pipeline.local_llm_node import LocalLLMNode

from sentence_transformers import SentenceTransformer, util

# 路径和参数设置
INPUT_PATH = "/home/paperspace/my_project/individual_project/data/reformatted_gpt_o1_responses_with_labels.json"
OUTPUT_PATH = "/home/paperspace/my_project/individual_project/evaluation_results/llama_scoring_results.json"
THRESHOLD = 0.70
MAX_ROUNDS = 5
NUM_EXAMPLES = 50

# 初始化嵌入模型
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def load_data(path: str):
    with open(path, 'r') as f:
        return json.load(f)[:NUM_EXAMPLES]

def build_prompt(question: str):
    return f"Please answer the following question based on the given context.\n\n{question}\n\nAnswer:"

def compute_similarity_score(predicted: str, ground_truth: str) -> float:
    emb1 = embedder.encode(predicted, convert_to_tensor=True)
    emb2 = embedder.encode(ground_truth, convert_to_tensor=True)
    return util.cos_sim(emb1, emb2).item()

def evaluate_with_llama(data):
    model = LocalLLMNode(
        api_url="http://localhost:8000/v1/chat/completions",
        model_name="local-llama"
    )

    records = []
    for entry in data:
        qid = entry['id']
        question_group = entry['question_answer_pairs']
        gt_answer = entry['ground_truth']

        round_scores = []
        for i in range(min(MAX_ROUNDS, len(question_group))):
            q = question_group[i]['question']
            prompt = build_prompt(q)

            # 模型调用生成回答
            response_dict, _ = model.run(query=prompt, documents=[Document(content="")])
            answer_text = response_dict["answers"][0]

            # 使用 SentenceTransformer 计算与 ground_truth 的相似度
            score = compute_similarity_score(answer_text.strip(), gt_answer.strip())

            round_scores.append({
                'qid': qid,
                'question': q,
                'generated': answer_text.strip(),
                'similarity_score': score,
                'round': i + 1
            })

            if score >= THRESHOLD:
                break

        records.extend(round_scores)
        time.sleep(1)  # 避免模型压力过大

    return records

def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    data = load_data(INPUT_PATH)
    records = evaluate_with_llama(data)

    # 保存打分结果
    with open(OUTPUT_PATH, 'w') as f:
        json.dump(records, f, indent=2)

    # 打印整体评估指标
    binary_labels = []
    binary_scores = []
    for r in records:
        binary_scores.append(r['similarity_score'])
        binary_labels.append(1 if r['similarity_score'] >= THRESHOLD else 0)

    print("\n== Evaluation Metrics ==")
    metrics = evaluate_predictions_new(binary_scores, binary_labels, threshold=THRESHOLD)
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

    print("\n== Group Consistency ==")
    consistency = compute_group_consistency_new(records)
    for k, v in consistency.items():
        print(f"{k}: {v:.4f}")

if __name__ == '__main__':
    main()