import json
import os
from typing import List, Dict

import torch
from haystack.nodes import EmbeddingRetriever
from haystack.document_stores import FAISSDocumentStore
from haystack import Document


class IndexBuilder:
    def __init__(self, model_name: str = "intfloat/e5-base", use_gpu: bool = True):
        """
        初始化向量模型和文档存储。
        """
        self.document_store = FAISSDocumentStore(embedding_dim=768, faiss_index_factory_str="Flat")
        self.retriever = EmbeddingRetriever(
            document_store=self.document_store,
            embedding_model=model_name,
            use_gpu=torch.cuda.is_available() if use_gpu else False
        )

    def load_documents(self, json_path: str) -> List[Document]:
        """
        从 JSON 文件中加载文档数据，返回 Haystack Document 列表。
        """
        with open(json_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        documents = []
        for item in raw_data:
            qapairs = item.get("question_answer_pairs", [])
            for qa in qapairs:
                answer = qa.get("answer", "")
                if isinstance(answer, list):
                    content = " ".join(s.strip() for s in answer if isinstance(s, str)).strip()
                elif isinstance(answer, str):
                    content = answer.strip()
                else:
                    content = ""
                if content:
                    doc = Document(
                        content=content,
                        meta={
                            "id": item.get("id", ""),
                            "question": qa.get("question", ""),
                            "ground_truth": item.get("ground_truth", ""),
                            "label": item.get("label", "")
                        }
                    )
                    documents.append(doc)

        return documents

    def build_index(self, documents: List[Document]):
        """
        写入文档并建立嵌入向量索引。
        """
        self.document_store.write_documents(documents)
        self.document_store.update_embeddings(self.retriever)

    def save_index(self, directory: str = "evaluation_results"):
        """
        保存 FAISS 索引及配置文件。
        """
        os.makedirs(directory, exist_ok=True)
        index_path = os.path.join(directory, "faiss.index")
        config_path = os.path.join(directory, "faiss.json")
        self.document_store.save(index_path=index_path, config_path=config_path)

    def save_texts_and_meta(self, documents: List[Document], directory: str = "evaluation_results"):
        """
        保存 texts.json 和 meta.json。
        """
        os.makedirs(directory, exist_ok=True)
        texts = [doc.content for doc in documents]
        metas = [doc.meta for doc in documents]

        with open(os.path.join(directory, "texts.json"), "w", encoding="utf-8") as f:
            json.dump(texts, f, ensure_ascii=False, indent=2)

        with open(os.path.join(directory, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(metas, f, ensure_ascii=False, indent=2)