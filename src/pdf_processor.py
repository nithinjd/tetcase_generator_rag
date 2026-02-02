"""
PDF Processor Module
Extracts text from PDF documents for RAG pipeline
"""

import os
from pathlib import Path
from typing import List, Dict, Optional
import pdfplumber
from PyPDF2 import PdfReader
from dataclasses import dataclass
from tqdm import tqdm


@dataclass
class PDFDocument:
    """Represents a processed PDF document"""
    filename: str
    filepath: str
    content: str
    pages: List[str]
    metadata: Dict


class PDFProcessor:
    """Handles PDF text extraction and processing"""
    
    def __init__(self, pdf_directory: str = "data/pdfs"):
        self.pdf_directory = Path(pdf_directory)
        self.pdf_directory.mkdir(parents=True, exist_ok=True)
    
    def extract_text_pdfplumber(self, filepath: str) -> tuple[str, List[str]]:
        """Extract text using pdfplumber (better for complex layouts)"""
        pages = []
        full_text = []
        
        try:
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages:
                    text = page.extract_text() or ""
                    pages.append(text)
                    full_text.append(text)
        except Exception as e:
            print(f"pdfplumber failed for {filepath}: {e}")
            return "", []
        
        return "\n\n".join(full_text), pages
    
    def extract_text_pypdf2(self, filepath: str) -> tuple[str, List[str]]:
        """Extract text using PyPDF2 (fallback method)"""
        pages = []
        full_text = []
        
        try:
            reader = PdfReader(filepath)
            for page in reader.pages:
                text = page.extract_text() or ""
                pages.append(text)
                full_text.append(text)
        except Exception as e:
            print(f"PyPDF2 failed for {filepath}: {e}")
            return "", []
        
        return "\n\n".join(full_text), pages
    
    def process_pdf(self, filepath: str) -> Optional[PDFDocument]:
        """Process a single PDF file"""
        filepath = Path(filepath)
        
        if not filepath.exists():
            print(f"File not found: {filepath}")
            return None
        
        # Try pdfplumber first, fallback to PyPDF2
        content, pages = self.extract_text_pdfplumber(str(filepath))
        
        if not content:
            content, pages = self.extract_text_pypdf2(str(filepath))
        
        if not content:
            print(f"Could not extract text from: {filepath}")
            return None
        
        return PDFDocument(
            filename=filepath.name,
            filepath=str(filepath),
            content=content,
            pages=pages,
            metadata={
                "num_pages": len(pages),
                "total_chars": len(content),
                "source": str(filepath)
            }
        )
    
    def process_all_pdfs(self) -> List[PDFDocument]:
        """Process all PDFs in the configured directory"""
        pdf_files = list(self.pdf_directory.glob("*.pdf"))
        
        if not pdf_files:
            print(f"No PDF files found in {self.pdf_directory}")
            return []
        
        documents = []
        print(f"Processing {len(pdf_files)} PDF files...")
        
        for pdf_file in tqdm(pdf_files, desc="Processing PDFs"):
            doc = self.process_pdf(pdf_file)
            if doc:
                documents.append(doc)
        
        print(f"Successfully processed {len(documents)} documents")
        return documents
    
    def add_pdf(self, filepath: str) -> bool:
        """Add a PDF file to the processing directory"""
        source = Path(filepath)
        if not source.exists():
            print(f"Source file not found: {filepath}")
            return False
        
        destination = self.pdf_directory / source.name
        
        import shutil
        shutil.copy2(source, destination)
        print(f"Added PDF: {source.name}")
        return True


if __name__ == "__main__":
    # Test the processor
    processor = PDFProcessor()
    docs = processor.process_all_pdfs()
    
    for doc in docs:
        print(f"\n--- {doc.filename} ---")
        print(f"Pages: {doc.metadata['num_pages']}")
        print(f"Characters: {doc.metadata['total_chars']}")
        print(f"Preview: {doc.content[:200]}...")
