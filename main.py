from parser import PdfParser
from chunker import Chunker
from embedding import EmbeddingGenerator
import numpy as np
from search_engine import SearchEngine
from similarity import SimilarityEngine


def main():

    pdf_path = "project.pdf"

    # -----------------------------
    # Parse PDF
    # -----------------------------
    parser = PdfParser()

    pages = parser.parse(pdf_path)

    print("=" * 60)
    print("PAGES")
    print("=" * 60)
    print(f"Total Pages : {len(pages)}")

    # -----------------------------
    # Chunk Pages
    # -----------------------------
    chunker = Chunker(
        chunk_size=100,
        chunk_overlap=20
    )

    chunks = chunker.chunk_pages(pages)

    print("=" * 60)
    print("CHUNKS")
    print("=" * 60)
    print(f"Total Chunks : {len(chunks)}")

    # -----------------------------
    # Generate Embeddings
    # -----------------------------
    generator = EmbeddingGenerator()

    embedded_chunks = generator.encode_chunks(chunks)

    print("=" * 60)
    print("EMBEDDINGS")
    print("=" * 60)
    print(f"Embedded Chunks : {len(embedded_chunks)}")

    # -----------------------------
    # Inspect First Chunk
    # -----------------------------
    first = embedded_chunks[0]

    print("\nFirst Chunk Metadata")
    print("-" * 30)
    print("Chunk ID    :", first["chunk_id"])
    print("Page Number :", first["page_number"])
    print("Word Count  :", first["word_count"])
    print("Text        :", first["text"])

    print("\nEmbedding Details")
    print("-" * 30)
    print("Type        :", type(first["embedding"]))
    print("Shape       :", first["embedding"].shape)
    print("Dimensions  :", len(first["embedding"]))

    print("\nVector Norm")
    print("-" * 30)
    print(np.linalg.norm(first["embedding"]))
    
    
  

    similarity_engine = SimilarityEngine()

    search_engine = SearchEngine(
        generator,
        similarity_engine
    )

    results = search_engine.search(
        query="What is Parkinson's Disease?",
        embedded_chunks=embedded_chunks,
        top_k=5
    )

    for result in results:

        print("=" * 70)

        print("Similarity :", result["score"])

        print("Page :", result["chunk"]["page_number"])

        print(result["chunk"]["text"])

if __name__ == "__main__":
    main()