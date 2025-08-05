#加载数据集，并将其转换成Haystack兼容格式
import json
from haystack import Document

def load_labeled_data(filepath: str):
    #读取json格式的句子级别的标注数据，并转换为heystake的Document列表
    #每个句子作为一个Document存储，带上原信息
    with open(filepath, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    
    documents = [] #存储所有句子级Document
    qa_pairs = [] #存储问答信息
    
    for entry in raw_data:
        qid = entry.get("id")
        ground_truth = entry.get("ground_truth")
        label = entry.get("label")

        qa_list = entry.get("question_answer_pairs", [])
        for i, qa in enumerate(qa_list):
            question = qa.get("question", "")
            answer = qa.get("answer", "")

            meta = {
                "qid": qid,
                "ground_truth": ground_truth,
                "label": label,
                "pair_index": i,
                "question": question
            }
            documents.append(Document(content=answer, meta=meta))
            qa_pairs.append({"id": qid, "question": question, "answer": answer})
            
    return documents, qa_pairs
    
def load_generated_answers(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
    
def load_ground_truth_dict(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {item["id"]: item["ground_truth"] for item in raw}

