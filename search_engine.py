import numpy as np

from embedding import EmbeddingGenerator
from similarity import SimilarityEngine


class SearchEngine:
    """
    Performs semantic search over embedded chunks.
    """

    def __init__(self,embedded_chunks,embedding_generator,similarity_engine,document_matrix=None,):

        self.embedded_chunks = embedded_chunks
        self.embedding_generator = embedding_generator
        self.similarity_engine = similarity_engine

        self.document_matrix = document_matrix if document_matrix is not None else np.array(
            [
                chunk["embedding"]
                for chunk in embedded_chunks
            ]
        )


    def search(self,query: str,embedded_chunks: list,top_k: int = 5,) -> list:

        if not embedded_chunks:
            return []

        # -------------------------
        # Generate Query Embedding
        # -------------------------
        query_embedding = self.embedding_generator.encode_query(query)


        # -------------------------
        # Compute Similarity
        # -------------------------
        scores = self.similarity_engine.batch_similarity(
            query_embedding,
            self.document_matrix,
        )

        # -------------------------
        # Top-K Retrieval
        # -------------------------
        top_indices = np.argpartition(
            scores,
            -top_k
        )[-top_k:]

        top_indices = top_indices[
            np.argsort(scores[top_indices])[::-1]
        ]

        # -------------------------
        # Build Results
        # -------------------------
        results = []

        for index in top_indices:

            results.append(
                {
                    "score": float(scores[index]),
                    "chunk": embedded_chunks[index],
                }
            )

        return results