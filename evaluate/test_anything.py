import json
from collections import Counter

with open("/home/paperspace/my_project/individual_project/data/generated_answers.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# 提取所有有 label 字段的样本
labels = [sample["label"] for sample in data if "label" in sample]
print("标签分布:", Counter(labels))