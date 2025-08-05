import json

input_path = "/Users/wangyining/Desktop/kcl/individuals/individual_project/data/reformatted_gpt_o1_responses_with_labels.json"
output_path = "/Users/wangyining/Desktop/kcl/individuals/individual_project/data/fine_tune_data.jsonl"

fine_tune_samples = []

with open(input_path, "r", encoding="utf-8") as infile:
    raw_data = json.load(infile)

for entry in raw_data:
    ground_truth = entry.get("ground_truth", "")
    qa_list = entry.get("question_answer_pairs", [])
    label = entry.get("label", "×")
    binary_label = 1 if label in ["√", 1, "1", True] else 0
    
    for qa in qa_list:
        sentence = qa.get("answer", "")
        sample = {
            "text_pair": [sentence.strip(), ground_truth.strip()],
            "label": binary_label
        }
        fine_tune_samples.append(sample)
        
# 保存为 JSONL 格式
with open(output_path, "w", encoding="utf-8") as out:
    for sample in fine_tune_samples:
        json.dump(sample, out, ensure_ascii=False)
        out.write("\n")

print(f"Saved {len(fine_tune_samples)} fine-tuning samples to {output_path}")