from haystack import Document
from haystack.nodes.base import BaseComponent
import requests
from typing import List, Tuple, Dict, Any


class LocalLLMNode(BaseComponent):
    """
    A custom Haystack node that sends query and context to a local LLM HTTP endpoint.
    """

    outgoing_edges = 1  # one output connection in Haystack pipeline

    def __init__(self, api_url: str, model_name: str):
        super().__init__()
        self.api_url = api_url
        self.model_name = model_name

    def run(
        self,
        query: str,
        documents: List[Document],
        **kwargs
    ) -> Tuple[Dict[str, Any], str]:
        """
        Process a single query with its corresponding retrieved documents.
        """
        context = "\n".join([doc.content for doc in documents])
        prompt = f"Answer the question based on the following context:\n{context}\n\nQuestion: {query}\nAnswer:"

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "user", "content": prompt}
            ]
        }

        try:
            response = requests.post(self.api_url, json=payload)
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"]
        except Exception as e:
            answer = f"Error communicating with LLM: {e}"

        return {"answers": [answer]}, "output_1"

    def run_batch(
        self,
        queries: List[str],
        documents: List[List[Document]],
        **kwargs
    ) -> Tuple[Dict[str, Any], str]:
        """
        Batch processing for multiple queries and their corresponding documents.
        """
        results = []
        for query, docs in zip(queries, documents):
            result, _ = self.run(query, docs)
            results.append(result["answers"][0])
        return {"answers": results}, "output_1"