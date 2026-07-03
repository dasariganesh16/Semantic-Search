from sentence_transformers import SentenceTransformer
import numpy as np
from parser import PdfParser
from chunker import Chunker


class EmbeddingGenerator:
    """
    Generates embeddings for document chunks.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2",batch_size: int = 32,normalize: bool = True, ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self.model = None

    def _load_model(self):
        """Load embedding model lazily."""

        if self.model is None:
            print(f"Loading model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)

    def encode_chunks(self, chunks: list) -> list:
        """
        Generate embeddings for chunk dictionaries.

        Args:
            chunks: List of chunk dictionaries.

        Returns:
            Embedded chunk dictionaries.
        """

        if not isinstance(chunks, list):
            raise TypeError("chunks must be a list.")

        if not chunks:
            return []

        self._load_model()

        embedded_chunks = []

        for i in range(0, len(chunks), self.batch_size):

            batch = chunks[i:i + self.batch_size]

            valid_chunks = []
            texts = []

            for chunk in batch:

                if (
                    "text" not in chunk
                    or not isinstance(chunk["text"], str)
                    or not chunk["text"].strip()
                ):
                    print(f"Skipping invalid chunk: {chunk}")
                    continue

                valid_chunks.append(chunk)
                texts.append(chunk["text"])

            if not texts:
                continue

            embeddings = self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
            )

            for chunk, embedding in zip(valid_chunks, embeddings):

                new_chunk = chunk.copy()

                new_chunk["embedding"] = embedding

                embedded_chunks.append(new_chunk)

        return embedded_chunks
    
    
    def encode_query(self, query: str) -> np.ndarray:
        """
        Generate an embedding for a user query.
        """

        if not isinstance(query, str):
            raise TypeError("query must be a string.")

        if not query.strip():
            raise ValueError("query cannot be empty.")

        self._load_model()

        embedding = self.model.encode(
            query,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
        )

        return embedding