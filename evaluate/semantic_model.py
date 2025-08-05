#加载Sentence-BERT模型，并对答案做句向量编码
from typing import List, Tuple
from sentence_transformers import SentenceTransformer, util, CrossEncoder

class SemanticScorer:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
    
    def compute_similarity_scores(self, sentences: List[str], reference: str) -> List[float]:
        #对一组句子和其参考答案计算余弦相似度
        #param sentences:要比较的一组句子
        #param reference:参考答案字符串
        #return:每个句子与参考答案的相似度(0-1)
        sentence_embeddings = self.model.encode(sentences, convert_to_tensor=True)
        reference_embeddings = self.model.encode(reference, convert_to_tensor=True)
        similarities = util.cos_sim(sentence_embeddings, reference_embeddings)
        return similarities.squeeze().tolist()
        
"""def load_sbert_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    return SemanticScorer(model_name)

def compute_similarities(model: SemanticScorer, sentences: List[str], reference: str) -> List[float]:
    return model.compute_similarity_scores(sentences, reference)"""

"""./finetuned_e5"""

class CrossEncoderScorer:
    def __init__(self, model_name="./finetuned_e5"):
        self.model_name = model_name 
        self.model = CrossEncoder(model_name)

    def compute_similarity_scores(self, sentence_reference_pairs: List[Tuple[str, str]]) -> List[float]:
        return self.model.predict(sentence_reference_pairs)