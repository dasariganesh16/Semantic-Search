# Semantic Search

A simple semantic search project that reads a PDF, splits it into text chunks, generates embeddings with Sentence Transformers, and retrieves the most relevant chunks for a query.

## Features

- Parses PDF documents from the data folder
- Splits pages into overlapping text chunks
- Generates embeddings using a pretrained transformer model
- Performs semantic similarity search over the embedded chunks
- Prints the top matching results to the console

## Project Structure

- main.py: Entry point for the full pipeline
- parser.py: Extracts text from PDF files
- chunker.py: Splits page text into overlapping chunks
- embedding.py: Generates embeddings for chunks and queries
- search_engine.py: Runs semantic search over the embeddings
- similarity.py: Computes similarity scores between vectors
- data/project.pdf: Sample PDF used by the project
- vector_db/vector_database.py: Vector storage-related module

## Requirements

Install the required Python packages:

```bash
pip install numpy sentence-transformers pymupdf
```

## Usage

1. Place your PDF in the data folder.
2. Make sure the file name matches the value used in main.py (currently project.pdf).
3. Run the project:

```bash
python main.py
```

This will:
- parse the PDF,
- create text chunks,
- generate embeddings,
- run a sample query, and
- print the most relevant results.

## Notes

The current implementation uses in-memory embeddings and runs a sample query defined in main.py. You can change the query text there to search for different topics.
