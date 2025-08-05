import os
import json
from pipeline.build_query_pipeline import build_query_pipeline

def main():
    input_path = os.path.join(os.path.dirname(__file__), "../data/reformatted_gpt_o1_responses_with_labels.json")
    output_path = os.path.join(os.path.dirname(__file__), "../data/generated_answers.json")
    
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    pipe = build_query_pipeline()
    all_results = []
    
    for item in data:
        id_ = item.get("id", "")
        ground_truth = item.get("ground_truth", "")
        label = item.get("label", "")
        for qa in item.get("question_answer_pairs", []):
            question = qa.get("question", "")
            try:
                result = pipe.run(query=question)
                answer = result["answers"][0] if "answers" in result else "No answer"
            except Exception as e: 
                answer = f"Error: {e}"

            all_results.append({
                "id": id_,
                "question": question,
                "generated_answer": answer,
                "ground_truth": ground_truth,
                "label": label
            })
            
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
        
    print(f"All results saved to: {output_path}")
    
if __name__ == "__main__":
    main()
            