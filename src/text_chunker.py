"""
Text Chunker Module
Splits documents into manageable chunks for embedding
"""

from typing import List, Dict, Any
from dataclasses import dataclass
import re


@dataclass
class TextChunk:
    """Represents a chunk of text from a document"""
    content: str
    chunk_id: str
    source_file: str
    page_number: int
    chunk_index: int
    metadata: Dict[str, Any]


class TextChunker:
    """Handles text chunking with various strategies"""
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separator: str = "\n"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator
    
    def _split_text(self, text: str) -> List[str]:
        """Split text into chunks with overlap"""
        if not text:
            return []
        
        # Split by separator first
        splits = text.split(self.separator)
        
        chunks = []
        current_chunk = []
        current_length = 0
        
        for split in splits:
            split_length = len(split)
            
            if current_length + split_length > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_text = self.separator.join(current_chunk)
                chunks.append(chunk_text)
                
                # Keep overlap
                overlap_text = chunk_text[-self.chunk_overlap:] if len(chunk_text) > self.chunk_overlap else chunk_text
                current_chunk = [overlap_text]
                current_length = len(overlap_text)
            
            current_chunk.append(split)
            current_length += split_length + len(self.separator)
        
        # Add last chunk
        if current_chunk:
            chunks.append(self.separator.join(current_chunk))
        
        return chunks
    
    def chunk_document(
        self,
        content: str,
        source_file: str,
        pages: List[str] = None
    ) -> List[TextChunk]:
        """Chunk a document into TextChunk objects"""
        chunks = []
        
        if pages:
            # Chunk by page for better context
            for page_num, page_content in enumerate(pages, 1):
                page_chunks = self._split_text(page_content)
                
                for chunk_idx, chunk_content in enumerate(page_chunks):
                    if chunk_content.strip():
                        chunk = TextChunk(
                            content=chunk_content.strip(),
                            chunk_id=f"{source_file}_p{page_num}_c{chunk_idx}",
                            source_file=source_file,
                            page_number=page_num,
                            chunk_index=chunk_idx,
                            metadata={
                                "source": source_file,
                                "page": page_num,
                                "chunk": chunk_idx,
                                "char_count": len(chunk_content)
                            }
                        )
                        chunks.append(chunk)
        else:
            # Chunk entire content
            content_chunks = self._split_text(content)
            
            for chunk_idx, chunk_content in enumerate(content_chunks):
                if chunk_content.strip():
                    chunk = TextChunk(
                        content=chunk_content.strip(),
                        chunk_id=f"{source_file}_c{chunk_idx}",
                        source_file=source_file,
                        page_number=0,
                        chunk_index=chunk_idx,
                        metadata={
                            "source": source_file,
                            "chunk": chunk_idx,
                            "char_count": len(chunk_content)
                        }
                    )
                    chunks.append(chunk)
        
        return chunks
    
    def semantic_chunk(self, text: str, source_file: str) -> List[TextChunk]:
        """
        Chunk text based on semantic boundaries (sections, paragraphs)
        Better for structured documents like test specifications
        """
        chunks = []
        
        # Patterns for section headers
        section_patterns = [
            r'\n(?=#+\s)',           # Markdown headers
            r'\n(?=\d+\.\s)',        # Numbered sections
            r'\n(?=[A-Z][A-Z\s]+:)', # ALL CAPS headers
            r'\n{2,}',               # Multiple newlines
        ]
        
        combined_pattern = '|'.join(section_patterns)
        sections = re.split(combined_pattern, text)
        
        current_chunk = []
        current_length = 0
        chunk_idx = 0
        
        for section in sections:
            section = section.strip()
            if not section:
                continue
            
            if current_length + len(section) > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_content = "\n\n".join(current_chunk)
                chunks.append(TextChunk(
                    content=chunk_content,
                    chunk_id=f"{source_file}_semantic_{chunk_idx}",
                    source_file=source_file,
                    page_number=0,
                    chunk_index=chunk_idx,
                    metadata={
                        "source": source_file,
                        "chunk_type": "semantic",
                        "char_count": len(chunk_content)
                    }
                ))
                chunk_idx += 1
                current_chunk = []
                current_length = 0
            
            current_chunk.append(section)
            current_length += len(section)
        
        # Add remaining content
        if current_chunk:
            chunk_content = "\n\n".join(current_chunk)
            chunks.append(TextChunk(
                content=chunk_content,
                chunk_id=f"{source_file}_semantic_{chunk_idx}",
                source_file=source_file,
                page_number=0,
                chunk_index=chunk_idx,
                metadata={
                    "source": source_file,
                    "chunk_type": "semantic",
                    "char_count": len(chunk_content)
                }
            ))
        
        return chunks


class TestCaseChunker(TextChunker):
    """
    Specialized chunker for test case documents
    Preserves test case structure and relationships
    """
    
    def __init__(self, chunk_size: int = 1500, chunk_overlap: int = 300):
        super().__init__(chunk_size, chunk_overlap)
        
        # Patterns specific to test documentation
        self.test_patterns = {
            'test_case': r'(?i)(test\s*case|tc[-_]?\d+|test[-_]id)',
            'precondition': r'(?i)(pre[-\s]?condition|prerequisite|setup)',
            'steps': r'(?i)(test\s*steps|steps\s*to\s*reproduce|procedure)',
            'expected': r'(?i)(expected\s*result|expected\s*output|expected)',
            'actual': r'(?i)(actual\s*result|actual\s*output|actual)',
        }
    
    def extract_test_structure(self, text: str) -> Dict[str, str]:
        """Extract structured test case components"""
        structure = {}
        
        for key, pattern in self.test_patterns.items():
            match = re.search(pattern, text)
            if match:
                structure[key] = match.group()
        
        return structure
    
    def chunk_test_document(
        self,
        content: str,
        source_file: str
    ) -> List[TextChunk]:
        """Chunk test documents preserving test case boundaries"""
        
        # Try to identify individual test cases
        test_case_pattern = r'(?i)(?=test\s*case\s*[\d:]+|tc[-_]?\d+)'
        test_cases = re.split(test_case_pattern, content)
        
        chunks = []
        
        for idx, test_case in enumerate(test_cases):
            test_case = test_case.strip()
            if not test_case:
                continue
            
            # If test case is too long, use semantic chunking
            if len(test_case) > self.chunk_size:
                sub_chunks = self.semantic_chunk(test_case, source_file)
                for sub_chunk in sub_chunks:
                    sub_chunk.chunk_id = f"{source_file}_tc{idx}_{sub_chunk.chunk_index}"
                    sub_chunk.metadata['test_case_index'] = idx
                    chunks.append(sub_chunk)
            else:
                chunks.append(TextChunk(
                    content=test_case,
                    chunk_id=f"{source_file}_tc{idx}",
                    source_file=source_file,
                    page_number=0,
                    chunk_index=idx,
                    metadata={
                        "source": source_file,
                        "chunk_type": "test_case",
                        "test_case_index": idx,
                        "char_count": len(test_case),
                        "structure": self.extract_test_structure(test_case)
                    }
                ))
        
        return chunks if chunks else super().chunk_document(content, source_file)


if __name__ == "__main__":
    # Test the chunker
    sample_text = """
    Test Case TC001: User Login
    
    Preconditions:
    - User account exists in the system
    - User is on the login page
    
    Test Steps:
    1. Enter valid username
    2. Enter valid password
    3. Click Login button
    
    Expected Result:
    - User is redirected to dashboard
    - Welcome message is displayed
    
    Test Case TC002: Invalid Login
    
    Preconditions:
    - User is on the login page
    
    Test Steps:
    1. Enter invalid username
    2. Enter any password
    3. Click Login button
    
    Expected Result:
    - Error message "Invalid credentials" is displayed
    - User remains on login page
    """
    
    chunker = TestCaseChunker()
    chunks = chunker.chunk_test_document(sample_text, "sample_tests.pdf")
    
    for chunk in chunks:
        print(f"\n--- {chunk.chunk_id} ---")
        print(f"Content: {chunk.content[:200]}...")
        print(f"Metadata: {chunk.metadata}")
