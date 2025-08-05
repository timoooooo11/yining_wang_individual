# pipeline/run_pipeline.py

from pipeline.build_query_pipeline import retrieval_qa_pipeline
from haystack.utils import print_answers
import json

#1. 构建 pipeline
pipeline = retrieval_qa_pipeline()

#2. 读取测试问题（假设你已有这个文件）
with open("data/questions_list.json", "r", encoding="utf-8") as f:
    questions = json.load(f)

#3. 遍历测试问题并运行
for i, q in enumerate(questions[:10]):  # 先跑前10个
    print(f"\n🔍 Q{i+1}: {q}")
    result = pipeline.run(
        query=q,
        params={
            "Retriever": {"top_k": 3}
        }
    )
    print_answers(result, details="all")