"""
RAG Engine Module
Implements Retrieval-Augmented Generation for regulatory document queries.
"""

from typing import Optional
from pathlib import Path

from src.vector_db import VectorDB


class RAGEngine:
    """RAG engine for regulatory document retrieval and context assembly."""
    
    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize the RAG engine.
        
        Args:
            db_path: Path to the ChromaDB database
        """
        if db_path is None:
            db_path = str(Path(__file__).parent.parent / "data" / "chroma_db")
        
        self.db = VectorDB(db_path=db_path)
    
    def retrieve(
        self,
        query: str,
        k: int = 5,
        guideline_type: Optional[str] = None
    ) -> list[dict]:
        """
        Retrieve relevant regulatory chunks for a query.
        
        Args:
            query: The user query
            k: Number of chunks to retrieve
            guideline_type: Optional filter (FDA/ICH/USP)
            
        Returns:
            List of relevant chunks with metadata
        """
        return self.db.query(query, n_results=k, guideline_type=guideline_type)
    
    def build_context(
        self,
        query: str,
        k: int = 5,
        guideline_type: Optional[str] = None,
        include_sources: bool = True
    ) -> str:
        """
        Build a context string from retrieved chunks for LLM prompting.
        
        Args:
            query: The user query
            k: Number of chunks to include
            guideline_type: Optional filter
            include_sources: Whether to include source citations
            
        Returns:
            Formatted context string
        """
        chunks = self.retrieve(query, k=k, guideline_type=guideline_type)
        
        if not chunks:
            return "No relevant regulatory information found."
        
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            source_info = f"[{chunk['guideline_type']}: {chunk['source']}]" if include_sources else ""
            context_parts.append(f"--- Reference {i} {source_info} ---\n{chunk['text']}")
        
        return "\n\n".join(context_parts)
    
    def get_sources(self, query: str, k: int = 5) -> list[dict]:
        """
        Get source information for regulatory citations.
        
        Args:
            query: The query
            k: Number of sources to return
            
        Returns:
            List of source dictionaries
        """
        chunks = self.retrieve(query, k=k)
        
        # Deduplicate by source
        seen_sources = set()
        sources = []
        
        for chunk in chunks:
            if chunk['source'] not in seen_sources:
                seen_sources.add(chunk['source'])
                sources.append({
                    'source': chunk['source'],
                    'guideline_type': chunk['guideline_type'],
                    'relevance_score': chunk['score']
                })
        
        return sources
    
    def query_with_llm(
        self,
        query: str,
        k: int = 5,
        guideline_type: Optional[str] = None,
        task_type: str = "answer"
    ) -> dict:
        """
        Query with LLM-generated response grounded in retrieved context.
        
        Args:
            query: The user query
            k: Number of chunks to retrieve
            guideline_type: Optional filter (FDA/ICH/USP)
            task_type: Type of task (answer, summarize, compliance_check, deviation)
            
        Returns:
            Dict with response, sources, and metadata
        """
        # Retrieve relevant context
        chunks = self.retrieve(query, k=k, guideline_type=guideline_type)
        
        if not chunks:
            return {
                'status': 'no_results',
                'query': query,
                'response': 'No relevant regulatory information found in the knowledge base.',
                'sources': []
            }
        
        # Build context string
        context = self.build_context(query, k=k, guideline_type=guideline_type)
        
        # Get sources for citation
        sources = self.get_sources(query, k=k)
        
        try:
            # Import LLM client and generate response
            from src.llm_client import get_llm_client
            llm = get_llm_client()
            response = llm.generate_with_context(query, context, task_type=task_type)
            
            return {
                'status': 'success',
                'query': query,
                'response': response,
                'sources': sources,
                'chunks_used': len(chunks)
            }
        except ValueError as e:
            # LLM not configured, fall back to raw context
            return {
                'status': 'llm_not_configured',
                'query': query,
                'response': f"LLM not configured. Raw regulatory context:\n\n{context}",
                'sources': sources,
                'error': str(e)
            }


if __name__ == "__main__":
    # Test RAG engine
    engine = RAGEngine()
    
    test_queries = [
        "liposome size distribution requirements",
        "ICH Q1A stability conditions",
        "impurity limits for doxorubicin"
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print('='*60)
        
        results = engine.retrieve(query, k=3)
        print(f"\nFound {len(results)} results:")
        
        for i, result in enumerate(results, 1):
            print(f"\n{i}. [{result['guideline_type']}] {result['source']}")
            print(f"   Score: {result['score']:.3f}")
            print(f"   Preview: {result['text'][:200]}...")
        
        print("\n--- Sources ---")
        sources = engine.get_sources(query, k=3)
        for src in sources:
            print(f"  - {src['source']} ({src['guideline_type']})")
