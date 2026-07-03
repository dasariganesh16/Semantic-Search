import numpy as np


class SimilarityEngine:
    """
    Computes similarity between embedding vectors.
    """

    def dot_product(
        self,
        vector1: np.ndarray,
        vector2: np.ndarray
    ) -> float:
        """
        Compute dot product between two vectors.
        """

        return float(np.dot(vector1, vector2))

    def cosine_similarity(
        self,
        vector1: np.ndarray,
        vector2: np.ndarray
    ) -> float:
        """
        Compute cosine similarity between two vectors.
        """

        dot = np.dot(vector1, vector2)

        norm1 = np.linalg.norm(vector1)

        norm2 = np.linalg.norm(vector2)

        return float(dot / (norm1 * norm2))

    def batch_similarity(
        self,
        query_embedding: np.ndarray,
        document_matrix: np.ndarray
    ) -> np.ndarray:
        """
        Compute similarity between a query embedding
        and all document embeddings.
        """

        return document_matrix @ query_embedding