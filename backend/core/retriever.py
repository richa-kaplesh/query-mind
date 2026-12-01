# Retriever = search and score.
import faiss
import numpy as np
from typing import List
from core.indexer import Indexer
from core.text_tokens import tokenize

class HybridRetriever:

    def __init__(self , indexer:Indexer, alpha:float=0.5):
        self.indexer = indexer
        self.alpha = alpha
    
#faiss search
    def retrieve(self , query:str , query_embedding:np.ndarray , top_k: int = 20) -> List[dict]:
        if self.indexer.faiss_index is None:
           return []
        query_embedding = query_embedding.astype("float32").reshape(1,-1)
        faiss.normalize_L2(query_embedding)
        dense_scores, dense_indices = self.indexer.faiss_index.search(query_embedding, top_k)
        dense_scores = dense_scores[0]
        dense_indices = dense_indices[0]

        #bm25 dearch
        tokenized_query  = tokenize(query)
        sparse_scores = self.indexer.bm25.get_scores(tokenized_query)


        #normalize scores
        def normalize(scores):
           min_s , max_s= scores.min(),scores.max()
           if max_s - min_s == 0:
               return np.zeros_like(scores)
           return (scores-min_s)/(max_s-min_s)
    
        dense_all = np.zeros(len(self.indexer.chunks))
        
        valid_mask = dense_indices != -1
        dense_all[dense_indices[valid_mask]] = dense_scores[valid_mask]

        dense_all = normalize(dense_all)
        sparse_all = normalize(sparse_scores)

        hybrid_scores = self.alpha*dense_all+(1-self.alpha) *sparse_all

        top_indices = np.argsort(hybrid_scores)[::-1][:top_k] 
        results = []
        for idx in top_indices:
           chunk = self.indexer.chunks[idx].copy()
           chunk["retriever_score"]= float(hybrid_scores[idx])
           results.append(chunk)



        
        return results