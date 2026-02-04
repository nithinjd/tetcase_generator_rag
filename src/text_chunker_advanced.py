"""
===============================================================================
ADVANCED TEXT CHUNKER
===============================================================================

Implements state-of-the-art chunking strategies:

1. Parent-Child Chunking
   - Small chunks for precise retrieval
   - Return parent chunk for full context
   - Best of both worlds!

2. Semantic Chunking  
   - Split by meaning, not just characters
   - Respects section boundaries
   - Keeps related content together

3. Sliding Window
   - Overlapping chunks for continuity
   - No information lost at boundaries

4. Test Case Aware
   - Preserves test case structure
   - Keeps preconditions with steps
   - Maintains expected results context
===============================================================================
"""

import re
import hashlib
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class TextChunk:
    """Text chunk with parent reference for parent-child retrieval"""
    content: str
    chunk_id: str
    source_file: str
    page_number: int = 0
    chunk_index: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Parent-child relationship
    parent_id: Optional[str] = None
    parent_content: Optional[str] = None
    children_ids: List[str] = field(default_factory=list)
    
    # Chunk type
    chunk_type: str = "standard"  # standard, parent, child, semantic


@dataclass
class ChunkingConfig:
    """Configuration for chunking behavior"""
    # Size settings
    chunk_size: int = 512           # Target chunk size (chars)
    chunk_overlap: int = 50         # Overlap between chunks
    parent_chunk_size: int = 2048   # Parent chunk size
    
    # Behavior settings
    use_parent_child: bool = True   # Enable parent-child chunking
    use_semantic_splitting: bool = True  # Split on semantic boundaries
    preserve_test_cases: bool = True     # Keep test cases intact
    
    # Minimum sizes
    min_chunk_size: int = 100       # Don't create tiny chunks


class SemanticChunker:
    """
    Semantic-aware text chunking
    Splits on natural boundaries while respecting size limits
    """
    
    # Patterns that indicate semantic boundaries (in priority order)
    SEMANTIC_BOUNDARIES = [
        # Test case boundaries
        r'(?=\n\s*(?:Test\s*Case|TC[-_]?\d+|TEST[-_]ID))',
        # Section headers
        r'(?=\n\s*#{1,3}\s+)',           # Markdown headers
        r'(?=\n\s*\d+\.\s+[A-Z])',        # Numbered sections
        r'(?=\n\s*[A-Z][A-Z\s]{3,}:)',    # ALL CAPS headers
        # Structural boundaries  
        r'(?=\n\s*(?:Objective|Precondition|Steps|Expected|Actual):)',
        r'(?=\n\s*(?:Description|Input|Output|Note):)',
        # Paragraph boundaries
        r'\n{2,}',                         # Multiple newlines
        # Sentence boundaries (last resort)
        r'(?<=[.!?])\s+(?=[A-Z])',
    ]
    
    def __init__(self, config: ChunkingConfig = None):
        self.config = config or ChunkingConfig()
    
    def _find_split_point(self, text: str, target_pos: int, window: int = 200) -> int:
        """Find best split point near target position"""
        start = max(0, target_pos - window)
        end = min(len(text), target_pos + window)
        search_text = text[start:end]
        
        best_pos = target_pos
        best_priority = len(self.SEMANTIC_BOUNDARIES)
        
        for priority, pattern in enumerate(self.SEMANTIC_BOUNDARIES):
            for match in re.finditer(pattern, search_text):
                pos = start + match.start()
                # Prefer splits closer to target with higher priority
                if priority < best_priority or (
                    priority == best_priority and 
                    abs(pos - target_pos) < abs(best_pos - target_pos)
                ):
                    best_pos = pos
                    best_priority = priority
        
        return best_pos
    
    def split_text(self, text: str) -> List[str]:
        """Split text on semantic boundaries"""
        if len(text) <= self.config.chunk_size:
            return [text]
        
        chunks = []
        current_pos = 0
        
        while current_pos < len(text):
            # Calculate end position
            end_pos = min(current_pos + self.config.chunk_size, len(text))
            
            if end_pos < len(text):
                # Find best split point
                split_pos = self._find_split_point(text, end_pos)
                
                # Ensure we make progress
                if split_pos <= current_pos:
                    split_pos = end_pos
            else:
                split_pos = end_pos
            
            # Extract chunk
            chunk = text[current_pos:split_pos].strip()
            if len(chunk) >= self.config.min_chunk_size:
                chunks.append(chunk)
            
            # Move position with overlap
            current_pos = split_pos - self.config.chunk_overlap
            if current_pos < 0:
                current_pos = split_pos
        
        return chunks


class ParentChildChunker:
    """
    Parent-Child Chunking Strategy
    
    Creates two levels of chunks:
    - Parent chunks: Larger, for context
    - Child chunks: Smaller, for precise retrieval
    
    During search:
    1. Search finds relevant child chunk (precise)
    2. Return parent chunk (full context)
    
    This gives you the best of both worlds!
    """
    
    def __init__(self, config: ChunkingConfig = None):
        self.config = config or ChunkingConfig()
        self.semantic_chunker = SemanticChunker(config)
    
    def _generate_id(self, content: str, prefix: str = "") -> str:
        """Generate unique ID from content"""
        hash_str = hashlib.md5(content.encode()).hexdigest()[:8]
        return f"{prefix}_{hash_str}" if prefix else hash_str
    
    def chunk_document(
        self,
        content: str,
        source_file: str,
        pages: List[str] = None
    ) -> Tuple[List[TextChunk], List[TextChunk]]:
        """
        Create parent and child chunks
        
        Returns:
            Tuple of (parent_chunks, child_chunks)
        """
        parent_chunks = []
        child_chunks = []
        
        # First create parent chunks
        parent_config = ChunkingConfig(
            chunk_size=self.config.parent_chunk_size,
            chunk_overlap=self.config.chunk_overlap * 2,
            min_chunk_size=self.config.min_chunk_size
        )
        parent_chunker = SemanticChunker(parent_config)
        parent_texts = parent_chunker.split_text(content)
        
        for p_idx, parent_text in enumerate(parent_texts):
            parent_id = f"{source_file}_parent_{p_idx}"
            
            parent_chunk = TextChunk(
                content=parent_text,
                chunk_id=parent_id,
                source_file=source_file,
                chunk_index=p_idx,
                chunk_type="parent",
                metadata={
                    "source": source_file,
                    "chunk_type": "parent",
                    "char_count": len(parent_text),
                    "parent_index": p_idx,
                }
            )
            
            # Now create child chunks from this parent
            child_texts = self.semantic_chunker.split_text(parent_text)
            
            for c_idx, child_text in enumerate(child_texts):
                child_id = f"{source_file}_child_{p_idx}_{c_idx}"
                
                child_chunk = TextChunk(
                    content=child_text,
                    chunk_id=child_id,
                    source_file=source_file,
                    chunk_index=c_idx,
                    chunk_type="child",
                    parent_id=parent_id,
                    parent_content=parent_text,
                    metadata={
                        "source": source_file,
                        "chunk_type": "child",
                        "char_count": len(child_text),
                        "parent_id": parent_id,
                        "child_index": c_idx,
                    }
                )
                child_chunks.append(child_chunk)
                parent_chunk.children_ids.append(child_id)
            
            parent_chunks.append(parent_chunk)
        
        return parent_chunks, child_chunks


class TestCaseChunker:
    """
    Specialized chunker for test case documents
    
    Preserves test case structure:
    - Keeps test case ID with content
    - Maintains preconditions → steps → expected results flow
    - Handles various test case formats
    """
    
    # Patterns to identify test cases
    TEST_CASE_PATTERNS = [
        r'(?i)(?=test\s*case\s*[:\-]?\s*(?:tc[-_]?\d+|\d+))',
        r'(?i)(?=tc[-_]?\d+\s*[:\-])',
        r'(?i)(?=test[-_]?id\s*[:\-])',
        r'(?i)(?=scenario\s*\d+\s*[:\-])',
    ]
    
    def __init__(self, config: ChunkingConfig = None):
        self.config = config or ChunkingConfig()
        self.config.preserve_test_cases = True
        self.semantic_chunker = SemanticChunker(self.config)
        self.parent_child_chunker = ParentChildChunker(self.config)
    
    def _split_by_test_cases(self, text: str) -> List[str]:
        """Split document into individual test cases"""
        # Combine patterns
        combined_pattern = '|'.join(self.TEST_CASE_PATTERNS)
        
        # Find all test case starts
        parts = re.split(combined_pattern, text)
        
        # Clean up parts
        test_cases = []
        for part in parts:
            part = part.strip()
            if part and len(part) > 50:  # Minimum viable test case
                test_cases.append(part)
        
        return test_cases if test_cases else [text]
    
    def _extract_test_structure(self, text: str) -> Dict[str, str]:
        """Extract structured components from test case"""
        structure = {}
        
        patterns = {
            'id': r'(?i)(?:test\s*case|tc)[-_\s]*(\w+)',
            'objective': r'(?i)objective\s*[:\-]?\s*(.+?)(?=\n|precondition|steps|$)',
            'preconditions': r'(?i)precondition[s]?\s*[:\-]?\s*(.+?)(?=\n\s*(?:step|test|expected)|$)',
            'steps': r'(?i)(?:test\s*)?steps?\s*[:\-]?\s*(.+?)(?=expected|actual|$)',
            'expected': r'(?i)expected\s*(?:result)?[s]?\s*[:\-]?\s*(.+?)(?=actual|note|$)',
        }
        
        for key, pattern in patterns.items():
            match = re.search(pattern, text, re.DOTALL)
            if match:
                structure[key] = match.group(1).strip()[:200]  # Limit length
        
        return structure
    
    def chunk_document(
        self,
        content: str,
        source_file: str
    ) -> List[TextChunk]:
        """
        Chunk test document intelligently
        
        Uses parent-child chunking if enabled, otherwise semantic chunking
        """
        chunks = []
        
        # First try to split by test cases
        test_cases = self._split_by_test_cases(content)
        
        for tc_idx, tc_text in enumerate(test_cases):
            # Extract structure for metadata
            structure = self._extract_test_structure(tc_text)
            tc_id = structure.get('id', f'tc_{tc_idx}')
            
            if self.config.use_parent_child:
                # Use parent-child chunking for each test case
                parent_chunks, child_chunks = self.parent_child_chunker.chunk_document(
                    tc_text, source_file
                )
                
                # Update metadata with test case info
                for chunk in child_chunks:
                    chunk.metadata['test_case_id'] = tc_id
                    chunk.metadata['test_structure'] = structure
                    chunks.append(chunk)
            else:
                # Use semantic chunking
                sub_chunks = self.semantic_chunker.split_text(tc_text)
                
                for c_idx, chunk_text in enumerate(sub_chunks):
                    chunk = TextChunk(
                        content=chunk_text,
                        chunk_id=f"{source_file}_tc{tc_idx}_c{c_idx}",
                        source_file=source_file,
                        chunk_index=c_idx,
                        chunk_type="semantic",
                        metadata={
                            "source": source_file,
                            "test_case_id": tc_id,
                            "test_case_index": tc_idx,
                            "chunk_index": c_idx,
                            "char_count": len(chunk_text),
                            "test_structure": structure,
                        }
                    )
                    chunks.append(chunk)
        
        return chunks
    
    # Backward compatibility
    def chunk_test_document(self, content: str, source_file: str) -> List[TextChunk]:
        """Alias for chunk_document"""
        return self.chunk_document(content, source_file)


class TextChunker:
    """
    Main text chunker - routes to appropriate strategy
    Backward compatible with original interface
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        use_parent_child: bool = True,
        use_semantic: bool = True,
    ):
        self.config = ChunkingConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            use_parent_child=use_parent_child,
            use_semantic_splitting=use_semantic,
        )
        
        self.semantic_chunker = SemanticChunker(self.config)
        self.parent_child_chunker = ParentChildChunker(self.config)
    
    def chunk_document(
        self,
        content: str,
        source_file: str,
        pages: List[str] = None
    ) -> List[TextChunk]:
        """Chunk document using configured strategy"""
        
        if self.config.use_parent_child:
            _, child_chunks = self.parent_child_chunker.chunk_document(
                content, source_file, pages
            )
            return child_chunks
        else:
            texts = self.semantic_chunker.split_text(content)
            return [
                TextChunk(
                    content=text,
                    chunk_id=f"{source_file}_c{i}",
                    source_file=source_file,
                    chunk_index=i,
                    metadata={
                        "source": source_file,
                        "chunk_index": i,
                        "char_count": len(text),
                    }
                )
                for i, text in enumerate(texts)
            ]


# =============================================================================
# DEMO
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Advanced Text Chunker Demo")
    print("=" * 60)
    
    sample_doc = """
    Test Case TC001: User Login with Valid Credentials
    
    Objective: Verify that users can successfully log into the system 
    using valid email and password credentials.
    
    Preconditions:
    - User account exists in the database
    - User is on the login page
    - System is operational
    
    Test Steps:
    1. Navigate to the login page at /login
    2. Enter valid email address in the email field
    3. Enter corresponding valid password
    4. Click the "Sign In" button
    5. Wait for page to load
    
    Expected Results:
    - User is redirected to the dashboard page
    - Welcome message displays user's name
    - Session token is created
    - Login timestamp is recorded
    
    Test Case TC002: Login with Invalid Password
    
    Objective: Verify proper error handling when invalid password is entered.
    
    Preconditions:
    - User account exists
    - User is on login page
    
    Test Steps:
    1. Enter valid email
    2. Enter incorrect password
    3. Click Login button
    
    Expected Results:
    - Error message "Invalid credentials" displayed
    - User remains on login page
    - Failed attempt is logged
    - Account lockout after 3 failures
    
    Test Case TC003: Password Reset Flow
    
    Objective: Verify complete password reset workflow.
    
    Preconditions:
    - User account exists with verified email
    
    Test Steps:
    1. Click "Forgot Password" link
    2. Enter registered email
    3. Submit reset request
    4. Check email for reset link
    5. Click reset link
    6. Enter new password
    7. Confirm new password
    8. Submit
    
    Expected Results:
    - Reset email sent within 5 minutes
    - Link expires after 24 hours
    - New password must meet complexity requirements
    - Old password no longer works
    - User can login with new password
    """
    
    # Test TestCaseChunker
    print("\n--- TestCaseChunker (Parent-Child) ---")
    tc_chunker = TestCaseChunker(ChunkingConfig(
        chunk_size=400,
        parent_chunk_size=1500,
        use_parent_child=True
    ))
    
    chunks = tc_chunker.chunk_document(sample_doc, "login_tests.pdf")
    
    print(f"\nCreated {len(chunks)} chunks")
    for chunk in chunks[:5]:
        print(f"\n  ID: {chunk.chunk_id}")
        print(f"  Type: {chunk.chunk_type}")
        print(f"  Parent: {chunk.parent_id}")
        print(f"  Size: {len(chunk.content)} chars")
        print(f"  Preview: {chunk.content[:80]}...")
    
    # Test with parent-child disabled
    print("\n--- TestCaseChunker (Semantic Only) ---")
    tc_chunker2 = TestCaseChunker(ChunkingConfig(
        chunk_size=500,
        use_parent_child=False
    ))
    
    chunks2 = tc_chunker2.chunk_document(sample_doc, "login_tests.pdf")
    print(f"\nCreated {len(chunks2)} chunks (semantic)")
    
    for chunk in chunks2[:3]:
        print(f"\n  ID: {chunk.chunk_id}")
        print(f"  Test Case: {chunk.metadata.get('test_case_id')}")
        print(f"  Preview: {chunk.content[:100]}...")
