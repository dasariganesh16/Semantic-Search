

class Chunker:
    """
    Splits parsed PDF pages into overlapping chunks.
    """

    def __init__(self,chunk_size: int = 300,chunk_overlap: int = 50,):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_pages(self, pages: list) -> list:
        """
        Convert parsed pages into overlapping chunks.

        Args:
            pages: List of page dictionaries returned by PDFParser.

        Returns:
            List of chunk dictionaries.
        """

        if not isinstance(pages, list):
            raise TypeError("pages must be a list.")

        if not pages:
            return []

        chunks = []
        chunk_id = 1

        step = self.chunk_size - self.chunk_overlap

        for page in pages:

            # Skip invalid pages
            if (
                "text" not in page
                or not isinstance(page["text"], str)
                or not page["text"].strip()
            ):
                continue

            words = page["text"].split()

            for i in range(0, len(words), step):

                chunk_words = words[i:i + self.chunk_size]

                if not chunk_words:
                    break

                chunk = {
                    "chunk_id": chunk_id,
                    "chunk_number": chunk_id,
                    "page_number": page["page_number"],
                    "word_count": len(chunk_words),
                    "text": " ".join(chunk_words),
                }

                chunks.append(chunk)
                chunk_id += 1

        return chunks