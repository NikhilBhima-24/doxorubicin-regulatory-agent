"""
Vector Database Module
Creates and manages a ChromaDB vector database for regulatory documents.
"""

import os
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


class VectorDB:
    """ChromaDB-based vector database for regulatory document storage."""
    
    def __init__(
        self,
        db_path: Optional[str] = None,
        collection_name: str = "regulatory_documents",
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize the vector database.
        
        Args:
            db_path: Path to persist the database
            collection_name: Name of the ChromaDB collection
            embedding_model: Sentence transformer model for embeddings
        """
        if db_path is None:
            base_dir = Path(__file__).parent.parent / "data" / "chroma_db"
            db_path = str(base_dir)
        
        self.db_path = db_path
        os.makedirs(db_path, exist_ok=True)
        
        # Initialize ChromaDB with persistent storage
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Regulatory documents for CMC compliance"}
        )
        
        # Initialize embedding model
        print(f"Loading embedding model: {embedding_model}...")
        self.embedder = SentenceTransformer(embedding_model)
        print("Embedding model loaded.")
        
    def add_chunks(self, chunks: list[dict], batch_size: int = 100) -> int:
        """
        Add document chunks to the vector database.
        
        Args:
            chunks: List of chunk dicts with: text, source, guideline_type, chunk_index
            batch_size: Number of chunks to process at once
            
        Returns:
            Number of chunks added
        """
        if not chunks:
            return 0
            
        print(f"Generating embeddings for {len(chunks)} chunks...")
        
        # Process in batches for memory efficiency
        total_added = 0
        
        for i in tqdm(range(0, len(chunks), batch_size), desc="Adding chunks"):
            batch = chunks[i:i + batch_size]
            
            # Prepare batch data
            texts = [chunk['text'] for chunk in batch]
            ids = [f"{chunk['source']}_{chunk['chunk_index']}" for chunk in batch]
            metadatas = [
                {
                    'source': chunk['source'],
                    'guideline_type': chunk['guideline_type'],
                    'chunk_index': chunk['chunk_index'],
                    'word_count': chunk.get('word_count', len(chunk['text'].split()))
                }
                for chunk in batch
            ]
            
            # Generate embeddings
            embeddings = self.embedder.encode(texts, show_progress_bar=False).tolist()
            
            # Add to collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas
            )
            
            total_added += len(batch)
        
        print(f"Added {total_added} chunks to database.")
        return total_added
    
    def query(
        self,
        query_text: str,
        n_results: int = 5,
        guideline_type: Optional[str] = None
    ) -> list[dict]:
        """
        Query the vector database for relevant chunks.
        
        Args:
            query_text: The query string
            n_results: Number of results to return
            guideline_type: Optional filter for FDA/ICH/USP
            
        Returns:
            List of result dicts with: text, source, guideline_type, score
        """
        # Generate query embedding
        query_embedding = self.embedder.encode([query_text]).tolist()
        
        # Build where clause for filtering
        where = None
        if guideline_type:
            where = {"guideline_type": guideline_type}
        
        # Query the collection
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted_results = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                formatted_results.append({
                    'text': doc,
                    'source': results['metadatas'][0][i]['source'],
                    'guideline_type': results['metadatas'][0][i]['guideline_type'],
                    'score': 1 - results['distances'][0][i]  # Convert distance to similarity
                })
        
        return formatted_results
    
    def get_stats(self) -> dict:
        """Get database statistics."""
        count = self.collection.count()
        
        # Get guideline type distribution
        all_docs = self.collection.get(include=['metadatas'])
        type_counts = {}
        if all_docs['metadatas']:
            for meta in all_docs['metadatas']:
                gt = meta.get('guideline_type', 'UNKNOWN')
                type_counts[gt] = type_counts.get(gt, 0) + 1
        
        return {
            'total_chunks': count,
            'guideline_types': type_counts,
            'db_path': self.db_path
        }
    
    def clear(self):
        """Clear all documents from the collection."""
        self.client.delete_collection(self.collection.name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection.name,
            metadata={"description": "Regulatory documents for CMC compliance"}
        )
        print("Database cleared.")


def build_database(
    directories: list[str],
    db_path: Optional[str] = None,
    clear_existing: bool = True
) -> VectorDB:
    """
    Build the vector database from document directories.
    
    Args:
        directories: List of directories containing regulatory documents
        db_path: Optional path for database persistence
        clear_existing: Whether to clear existing data first
        
    Returns:
        Initialized VectorDB instance
    """
    from src.text_extractor import scan_and_extract
    from src.chunker import chunk_documents
    
    # Initialize database
    db = VectorDB(db_path=db_path)
    
    if clear_existing:
        db.clear()
    
    # Extract text from documents
    print("\n=== Extracting text from documents ===")
    documents = scan_and_extract(directories)
    print(f"Extracted {len(documents)} documents.")
    
    # Chunk documents
    print("\n=== Chunking documents ===")
    chunks = chunk_documents(documents)
    print(f"Generated {len(chunks)} chunks.")
    
    # Add to database
    print("\n=== Building vector database ===")
    db.add_chunks(chunks)
    
    # Print stats
    stats = db.get_stats()
    print(f"\n=== Database Statistics ===")
    print(f"Total chunks: {stats['total_chunks']}")
    print(f"Guideline types: {stats['guideline_types']}")
    print(f"Database path: {stats['db_path']}")
    
    return db


if __name__ == "__main__":
    # Build database from documents
    base_dir = Path(__file__).parent.parent / "data"
    directories = [
        str(base_dir / "guidelines"),
        str(base_dir / "monographs")
    ]
    
    db = build_database(directories)
    
    # Test query
    print("\n=== Testing Queries ===")
    test_queries = [
        "liposome size distribution requirements",
        "ICH Q1A stability conditions",
        "impurity limits for doxorubicin"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        results = db.query(query, n_results=3)
        for i, result in enumerate(results, 1):
            print(f"  {i}. [{result['guideline_type']}] {result['source']} (score: {result['score']:.3f})")
            print(f"     {result['text'][:150]}...")
