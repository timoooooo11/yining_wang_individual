from pipeline.local_llm_node import LocalLLMNode
from haystack.nodes import EmbeddingRetriever
from haystack.pipelines import Pipeline
from haystack.document_stores import FAISSDocumentStore
import json
import os

def build_query_pipeline(index_path="evaluation_results/faiss.index",
                         embedding_model="intfloat/e5-base",
                         llm_api_url="http://localhost:8000/v1/chat/completions",
                         llm_model_name="local-llama"):

    # 推测 metadata 和 text 路径
    meta_path = os.path.join(os.path.dirname(index_path), "meta.json")
    text_path = os.path.join(os.path.dirname(index_path), "texts.json")

    # 1. 读取文本和元数据
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata_list = json.load(f)

    with open(text_path, "r", encoding="utf-8") as f:
        text_list = json.load(f)

    # 2. 构造 Document 对象
    from haystack import Document
    documents = []
    for text, meta in zip(text_list, metadata_list):
        documents.append(Document(content=text, meta=meta))

    # 3. 创建空的 FAISS document store，并从已有 index 加载
    document_store = FAISSDocumentStore(
        faiss_index_path=index_path,
        embedding_dim=768,  # 注意：embedding 维度必须与你生成 index 时一致
        return_embedding=False
    )
    document_store.write_documents(documents)

    # 4. 初始化 Retriever
    retriever = EmbeddingRetriever(
        document_store=document_store,
        embedding_model=embedding_model,
        use_gpu=True
    )

    # 5. 使用本地 LLM
    llm_node = LocalLLMNode(api_url=llm_api_url, model_name=llm_model_name)

    # 6. 构建 Pipeline
    pipe = Pipeline()
    pipe.add_node(component=retriever, name="Retriever", inputs=["Query"])
    pipe.add_node(component=llm_node, name="LLM", inputs=["Retriever"])

    return pipe