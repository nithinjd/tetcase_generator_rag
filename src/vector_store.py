"""
Vector Store Module
Handles embeddings and vector storage using ChromaDB and sentence-transformers
"""

import os
from typing import List, Dict, Any, Optional
from pathlib import Path
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from text_chunker import TextChunk


class EmbeddingModel:
    """Handles text embeddings using sentence-transformers (runs locally)"""
    
    # Available models (from smallest to largest)
    MODELS = {
        "small": "all-MiniLM-L6-v2",          # 80MB, fast
        "medium": "all-mpnet-base-v2",         # 420MB, balanced
        "large": "multi-qa-mpnet-base-dot-v1"  # 420MB, optimized for QA
    }
    
    def __init__(self, model_size: str = "small"):
        model_name = self.MODELS.get(model_size, self.MODELS["small"])
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.embedding_dim}")
    
    def embed_text(self, text: str) -> List[float]:
        """Generate embedding for a single text"""
        return self.model.encode(text, convert_to_numpy=True).tolist()
    
    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generate embeddings for multiple texts"""
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings.tolist()


class VectorStore:
    """Vector store using ChromaDB for persistent storage"""
    
    def __init__(
        self,
        collection_name: str = "test_cases",
        persist_directory: str = "db",
        embedding_model_size: str = "small"
    ):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize embedding model
        self.embedding_model = EmbeddingModel(embedding_model_size)
        
        # Initialize ChromaDB with persistence
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
        
        print(f"Vector store initialized. Collection: {collection_name}")
        print(f"Current document count: {self.collection.count()}")
    
    def add_chunks(self, chunks: List[TextChunk], batch_size: int = 100) -> int:
        """Add text chunks to the vector store"""
        if not chunks:
            return 0
        
        added_count = 0
        
        # Process in batches
        for i in tqdm(range(0, len(chunks), batch_size), desc="Adding to vector store"):
            batch = chunks[i:i + batch_size]
            
            # Prepare batch data
            ids = [chunk.chunk_id for chunk in batch]
            documents = [chunk.content for chunk in batch]
            metadatas = [chunk.metadata for chunk in batch]
            
            # Generate embeddings
            embeddings = self.embedding_model.embed_texts(documents)
            
            # Check for existing IDs and skip them
            existing = self.collection.get(ids=ids)
            existing_ids = set(existing['ids']) if existing['ids'] else set()
            
            # Filter out existing documents
            new_data = [
                (id_, doc, meta, emb)
                for id_, doc, meta, emb in zip(ids, documents, metadatas, embeddings)
                if id_ not in existing_ids
            ]
            
            if new_data:
                new_ids, new_docs, new_metas, new_embs = zip(*new_data)
                
                self.collection.add(
                    ids=list(new_ids),
                    documents=list(new_docs),
                    metadatas=list(new_metas),
                    embeddings=list(new_embs)
                )
                added_count += len(new_ids)
        
        print(f"Added {added_count} new chunks to vector store")
        return added_count
    
    def search(
        self,
        query: str,
        n_results: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        # Generate query embedding
        query_embedding = self.embedding_model.embed_text(query)
        
        # Prepare query parameters
        query_params = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"]
        }
        
        if filter_metadata:
            query_params["where"] = filter_metadata
        
        # Execute search
        results = self.collection.query(**query_params)
        
        # Format results
        formatted_results = []
        for i in range(len(results['ids'][0])):
            formatted_results.append({
                "id": results['ids'][0][i],
                "content": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "distance": results['distances'][0][i],
                "similarity": 1 - results['distances'][0][i]  # Convert distance to similarity
            })
        
        return formatted_results
    
    def search_by_source(
        self,
        query: str,
        source_file: str,
        n_results: int = 5
    ) -> List[Dict[str, Any]]:
        """Search within a specific source file"""
        return self.search(
            query=query,
            n_results=n_results,
            filter_metadata={"source": source_file}
        )
    
    def get_all_sources(self) -> List[str]:
        """Get all unique source files in the collection"""
        all_data = self.collection.get(include=["metadatas"])
        sources = set()
        
        for metadata in all_data['metadatas']:
            if 'source' in metadata:
                sources.add(metadata['source'])
        
        return sorted(list(sources))
    
    def delete_by_source(self, source_file: str) -> int:
        """Delete all chunks from a specific source file"""
        # Get IDs for the source
        results = self.collection.get(
            where={"source": source_file},
            include=["metadatas"]
        )
        
        if results['ids']:
            self.collection.delete(ids=results['ids'])
            print(f"Deleted {len(results['ids'])} chunks from {source_file}")
            return len(results['ids'])
        
        return 0
    
    def clear_collection(self):
        """Clear all documents from the collection"""
        # Get all IDs
        all_data = self.collection.get()
        if all_data['ids']:
            self.collection.delete(ids=all_data['ids'])
            print(f"Cleared {len(all_data['ids'])} documents from collection")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store"""
        all_data = self.collection.get(include=["metadatas"])
        
        sources = {}
        total_chars = 0
        
        for metadata in all_data['metadatas']:
            source = metadata.get('source', 'unknown')
            sources[source] = sources.get(source, 0) + 1
            total_chars += metadata.get('char_count', 0)
        
        return {
            "total_chunks": self.collection.count(),
            "unique_sources": len(sources),
            "sources": sources,
            "total_characters": total_chars,
            "embedding_model": self.embedding_model.model_name,
            "embedding_dimension": self.embedding_model.embedding_dim
        }


if __name__ == "__main__":
    # Test the vector store
    from text_chunker import TestCaseChunker
    
    sample_text = """
    Test Case TC001: User Login Verification
    
    Objective: Verify that users can successfully log in with valid credentials
    
    Preconditions:
    - User account "testuser@example.com" exists
    - User is on the login page
    
    Test Steps:
    1. Navigate to login page
    2. Enter email "testuser@example.com"
    3. Enter password "ValidPass123"
    4. Click the "Sign In" button
    
    Expected Results:
    - User is redirected to the dashboard
    - Welcome message displays "Hello, Test User"
    - Session cookie is created
    """
    
    # Create chunks
    chunker = TestCaseChunker()
    chunks = chunker.chunk_test_document(sample_text, "login_tests.pdf")
    
    # Initialize vector store
    store = VectorStore(collection_name="test_collection", persist_directory="db/test")
    
    # Add chunks
    store.add_chunks(chunks)
    
    # Search
    results = store.search("how to verify user login", n_results=3)
    
    print("\n--- Search Results ---")
    for result in results:
        print(f"\nSimilarity: {result['similarity']:.3f}")
        print(f"Content: {result['content'][:200]}...")
    
    # Get stats
    print("\n--- Store Statistics ---")
    print(store.get_stats())
