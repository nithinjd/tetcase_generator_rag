"""
RAG Pipeline Module
Orchestrates the retrieval-augmented generation workflow
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
from dataclasses import dataclass

from pdf_processor import PDFProcessor, PDFDocument
from text_chunker import TextChunker, TestCaseChunker, TextChunk
from vector_store import VectorStore


@dataclass
class RetrievalResult:
    """Result from RAG retrieval"""
    query: str
    contexts: List[Dict[str, Any]]
    total_results: int
    sources: List[str]


class RAGPipeline:
    """
    Complete RAG pipeline for test case generation
    Handles PDF processing, chunking, storage, and retrieval
    """
    
    def __init__(
        self,
        pdf_directory: str = "data/pdfs",
        db_directory: str = "db",
        collection_name: str = "test_cases",
        embedding_model_size: str = "small",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        self.pdf_processor = PDFProcessor(pdf_directory)
        self.chunker = TestCaseChunker(chunk_size, chunk_overlap)
        self.vector_store = VectorStore(
            collection_name=collection_name,
            persist_directory=db_directory,
            embedding_model_size=embedding_model_size
        )
        
        self.config = {
            "pdf_directory": pdf_directory,
            "db_directory": db_directory,
            "collection_name": collection_name,
            "embedding_model_size": embedding_model_size,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap
        }
    
    def ingest_pdfs(self, force_reindex: bool = False) -> Dict[str, Any]:
        """
        Process and index all PDFs in the configured directory
        
        Args:
            force_reindex: If True, clear existing data and reindex everything
        
        Returns:
            Statistics about the ingestion process
        """
        if force_reindex:
            self.vector_store.clear_collection()
        
        # Get existing sources
        existing_sources = set(self.vector_store.get_all_sources())
        
        # Process PDFs
        documents = self.pdf_processor.process_all_pdfs()
        
        stats = {
            "total_pdfs": len(documents),
            "new_pdfs": 0,
            "skipped_pdfs": 0,
            "total_chunks": 0,
            "new_chunks": 0
        }
        
        for doc in documents:
            # Skip if already indexed (unless force_reindex)
            if doc.filepath in existing_sources and not force_reindex:
                stats["skipped_pdfs"] += 1
                continue
            
            # Chunk the document
            chunks = self.chunker.chunk_test_document(doc.content, doc.filepath)
            stats["total_chunks"] += len(chunks)
            
            if chunks:
                # Delete existing chunks for this source if any
                if doc.filepath in existing_sources:
                    self.vector_store.delete_by_source(doc.filepath)
                
                # Add new chunks
                added = self.vector_store.add_chunks(chunks)
                stats["new_chunks"] += added
                stats["new_pdfs"] += 1
        
        return stats
    
    def ingest_single_pdf(self, filepath: str) -> Dict[str, Any]:
        """Ingest a single PDF file"""
        doc = self.pdf_processor.process_pdf(filepath)
        
        if not doc:
            return {"success": False, "error": "Failed to process PDF"}
        
        # Delete existing if present
        self.vector_store.delete_by_source(doc.filepath)
        
        # Chunk and add
        chunks = self.chunker.chunk_test_document(doc.content, doc.filepath)
        added = self.vector_store.add_chunks(chunks)
        
        return {
            "success": True,
            "filename": doc.filename,
            "pages": doc.metadata["num_pages"],
            "chunks_created": len(chunks),
            "chunks_added": added
        }
    
    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        source_filter: Optional[str] = None
    ) -> RetrievalResult:
        """
        Retrieve relevant context for a query
        
        Args:
            query: The user's query
            n_results: Number of results to retrieve
            source_filter: Optional filter by source file
        
        Returns:
            RetrievalResult with contexts and metadata
        """
        if source_filter:
            results = self.vector_store.search_by_source(query, source_filter, n_results)
        else:
            results = self.vector_store.search(query, n_results)
        
        # Extract unique sources
        sources = list(set(r['metadata'].get('source', 'unknown') for r in results))
        
        return RetrievalResult(
            query=query,
            contexts=results,
            total_results=len(results),
            sources=sources
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics"""
        return {
            "config": self.config,
            "vector_store": self.vector_store.get_stats()
        }


class PromptBuilder:
    """
    Builds prompts for test case generation
    Designed for use with GitHub Copilot in VS Code
    """
    
    SYSTEM_TEMPLATE = """You are a test case generation assistant. Based on the provided context from existing test documentation, generate comprehensive test cases following best practices.

When generating test cases, include:
1. Test Case ID and Title
2. Objective/Description
3. Preconditions
4. Test Steps (numbered)
5. Expected Results
6. Test Data (if applicable)
7. Priority (High/Medium/Low)

Use the context provided to understand:
- Testing patterns and conventions used
- Domain-specific terminology
- Expected format and structure
- Coverage requirements"""

    TEST_CASE_TEMPLATE = """## Context from Test Documentation

The following excerpts from existing test documentation provide relevant context:

{context}

---

## Your Task

{user_query}

---

## Instructions

Based on the context above and your testing expertise:
1. Analyze the testing patterns and conventions shown
2. Generate test cases that follow similar structure and quality
3. Ensure comprehensive coverage of the requested functionality
4. Include both positive and negative test scenarios
5. Consider edge cases and boundary conditions

Generate the test cases now:"""

    @classmethod
    def build_context_string(cls, retrieval_result: RetrievalResult) -> str:
        """Build a formatted context string from retrieval results"""
        context_parts = []
        
        for i, ctx in enumerate(retrieval_result.contexts, 1):
            source = Path(ctx['metadata'].get('source', 'unknown')).name
            similarity = ctx.get('similarity', 0)
            
            context_parts.append(f"""### Context {i} (from: {source}, relevance: {similarity:.2%})

{ctx['content']}
""")
        
        return "\n".join(context_parts)
    
    @classmethod
    def build_prompt(
        cls,
        user_query: str,
        retrieval_result: RetrievalResult,
        include_system: bool = True
    ) -> str:
        """
        Build a complete prompt for test case generation
        
        Args:
            user_query: The user's request
            retrieval_result: Results from RAG retrieval
            include_system: Whether to include system instructions
        
        Returns:
            Formatted prompt ready for use with GitHub Copilot
        """
        context_string = cls.build_context_string(retrieval_result)
        
        prompt = cls.TEST_CASE_TEMPLATE.format(
            context=context_string,
            user_query=user_query
        )
        
        if include_system:
            prompt = f"{cls.SYSTEM_TEMPLATE}\n\n{prompt}"
        
        return prompt
    
    @classmethod
    def build_copilot_prompt(
        cls,
        user_query: str,
        retrieval_result: RetrievalResult
    ) -> str:
        """
        Build a prompt optimized for GitHub Copilot Chat
        
        This format is designed to work well with @workspace chat
        """
        context_string = cls.build_context_string(retrieval_result)
        
        return f"""@workspace I need to generate test cases based on our testing documentation.

**Context from our test documentation:**

{context_string}

**My request:**
{user_query}

Please generate comprehensive test cases following the patterns shown in our documentation. Include Test Case IDs, preconditions, steps, and expected results."""

    @classmethod
    def build_minimal_prompt(
        cls,
        user_query: str,
        retrieval_result: RetrievalResult
    ) -> str:
        """Build a minimal prompt with just context and query"""
        context_string = cls.build_context_string(retrieval_result)
        
        return f"""Reference Test Cases:
{context_string}

Generate test cases for: {user_query}"""


if __name__ == "__main__":
    # Demo the pipeline
    print("=== RAG Pipeline Demo ===\n")
    
    # Initialize pipeline
    pipeline = RAGPipeline(
        pdf_directory="data/pdfs",
        db_directory="db"
    )
    
    # Show stats
    print("Pipeline Statistics:")
    stats = pipeline.get_stats()
    print(f"  Vector Store Chunks: {stats['vector_store']['total_chunks']}")
    print(f"  Unique Sources: {stats['vector_store']['unique_sources']}")
    
    # Demo retrieval (will be empty without PDFs)
    print("\nDemo Retrieval:")
    result = pipeline.retrieve("login functionality test cases", n_results=3)
    print(f"  Query: {result.query}")
    print(f"  Results Found: {result.total_results}")
    
    if result.contexts:
        print("\nBuilding prompt...")
        prompt = PromptBuilder.build_copilot_prompt(
            "Generate test cases for user authentication with 2FA",
            result
        )
        print(f"\nGenerated Prompt Preview:\n{prompt[:500]}...")
