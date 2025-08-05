import json
import matplotlib.pyplot as plt
import numpy as np
import os
from datetime import datetime

def visualize_comparison(file1, file2, label1="Model 1", label2="Model 2", save_dir="evaluation_results"):
    with open(file1, "r", encoding="utf-8") as f:
        data1 = json.load(f)
    with open(file2, "r", encoding="utf-8") as f:
        data2 = json.load(f)

    # 指标筛选
    keys_to_compare = [
        "F1 Score", "Precision", "Recall", "Accuracy",
        "Mean Squared Error", "Average Std of Groups", "Average Range of Groups"
    ]

    x = np.arange(len(keys_to_compare))
    values1 = [data1.get(k, 0) for k in keys_to_compare]
    values2 = [data2.get(k, 0) for k in keys_to_compare]

    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width / 2, values1, width=width, label=label1)
    ax.bar(x + width / 2, values2, width=width, label=label2)

    ax.set_ylabel("Scores")
    ax.set_title("Evaluation Metric Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(keys_to_compare, rotation=30, ha="right")
    ax.legend()
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    plt.tight_layout()

    # 保存到 evaluation_results 文件夹
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(save_dir, f"comparison_plot_{timestamp}.png")
    plt.savefig(save_path)
    print(f"Comparison plot saved to: {save_path}")

if __name__ == "__main__":
    file1 = "/home/paperspace/my_project/individual_project/evaluation_results/eval_summary_20250709_171151.json"
    file2 = "/home/paperspace/my_project/individual_project/evaluation_results/eval_summary_20250714_155454.json"
    visualize_comparison(file1, file2, label1="Fine-tuned Model", label2="Baseline Model")
    