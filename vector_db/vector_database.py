import numpy as np
from similarity import SimilarityEngine


class VectorDatabase:
    
    def __init__(self,similarity_engine: SimilarityEngine):
        self.embeddings=None
        self.metadata=[]
        self.similarity_engine=similarity_engine
        
    def add_many(self,embedded_chunks):
        if not isinstance(embedded_chunks, list):
            raise TypeError("embedded_chunks must be a list.")
        
        if not embedded_chunks:
            return
        
        embeddings=[]
        metadata_list=[]
        for chunk in embedded_chunks:
            if "embedding" not in chunk:
                raise ValueError("Each chunk must contain an 'embedding' key.")
            embeddings.append(chunk["embedding"])
        
            metadata=chunk.copy()
            metadata.pop("embedding", None)
            metadata_list.append(metadata)
        embeddings=np.array(embeddings)

        
        if self.embeddings is None:
            self.embeddings=embeddings
        else:
            if self.embeddings.shape[1] != embeddings.shape[1]:
                raise ValueError(
                    f"Embedding dimension mismatch. "
                    f"Expected {self.embeddings.shape[1]}, "
                    f"got {embeddings.shape[1]}"
                )
                
                
            self.embeddings=np.vstack([self.embeddings, embeddings])
            
        self.metadata.extend(metadata_list)
        
    def add(self,embedded_chunk):
        self.add_many([embedded_chunk])
    
    def search(self,query_embedding: np.ndarray, top_k: int = 5) -> list:
        
        if self.embeddings is None:
            raise ValueError("No embeddings in the database. Add embeddings before searching.")
        
        if not isinstance(query_embedding, np.ndarray):
            raise TypeError("query_embedding must be a numpy array.")
        
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        
        top_k=min(top_k, len(self.embeddings))
        
        scores=self.similarity_engine.batch_similarity(
            query_embedding, 
            self.embeddings
            )
        
        top_indices=np.argpartition(scores,-top_k)[-top_k:]
         
        top_indices=top_indices[
             np.argsort(scores[top_indices])[::-1]
        ]
         
        results=[]
        
        for index in top_indices:
            results.append({
                "score": float(scores[index]),
                **self.metadata[index]
            })
        return results
    
    def get(self,index:int)-> dict:
        
        if index<0 or index>=len(self.metadata):
            raise IndexError("Index out of range.")
        
        return self.metadata[index]
    
    def __len__(self)-> int:
        return len(self.metadata)