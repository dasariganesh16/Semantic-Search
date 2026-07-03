import fitz
from pathlib import Path

class PdfParser:
    def parse(self, pdfpath: str) -> list:
        pdf_path = Path(f"data/{pdfpath}")
        if not pdf_path.exists():
            raise FileNotFoundError(f"File not found: {pdf_path}")
        
        if pdf_path.suffix.lower()!=".pdf":
            raise ValueError(f"Invalid file type: {pdf_path.suffix}. Only PDF files are supported.")
        
        pages=[]
        
        document = fitz.open(pdf_path)
        
        try:
            for page_number,page in enumerate(document):
                text = page.get_text()
                pages.append(
                    {
                        "page_number": page_number,
                        "text": text
                    }
                )
        finally:
            document.close()
            
        return pages