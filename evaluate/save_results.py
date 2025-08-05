import json
from datetime import datetime
import os

def save_evaluation_results(results: dict, 
                            sentence_level_records: list, 
                            output_dir: str = "evaluation_results", 
                            prefix: str = "eval"):
    #保存整体评估结果 + 每个句子的详细信息。
    #param results: 一个包含指标的字典，例如 {'F1 Score': ..., 'MSE': ..., ...}
    #param output_dir: 保存目录，默认为 'results'
    #param prefix: 文件前缀，用于区分不同实验
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    summary_path = os.path.join(output_dir, f"{prefix}_summary_{timestamp}.json")
    detailed_path = os.path.join(output_dir, f"{prefix}_details_{timestamp}.json")

    
    #写入JSON文件
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    with open(detailed_path, "w", encoding="utf-8") as f:
        json.dump(sentence_level_records, f, indent=4)
    
    print(f"\n结果已保存:")
    print(f"Summary: {summary_path}")
    print(f"Details: {detailed_path}")