#!/usr/bin/env python3
"""
Regulatory Compliance Agent - Main Entry Point

A RAG-based CMC compliance checking system for Doxorubicin HCl Liposomal Injection.

Usage:
    python src/main.py build           - Build the vector database from documents
    python src/main.py query "..."     - Query regulatory requirements
    python src/main.py summarize "..." - Summarize a regulatory topic
    python src/main.py check FILE      - Check CMC document compliance
    python src/main.py test            - Run test queries
"""

import sys
import argparse
from pathlib import Path


def build_database() -> None:
    """Build the vector database from regulatory documents."""
    print("\n" + "="*60)
    print("BUILDING REGULATORY KNOWLEDGE BASE")
    print("="*60)
    
    from src.vector_db import build_database as build_db
    
    base_dir = Path(__file__).parent.parent / "data"
    directories = [
        str(base_dir / "guidelines"),
        str(base_dir / "monographs")
    ]
    
    db = build_db(directories)
    stats = db.get_stats()
    
    print("\n" + "="*60)
    print("DATABASE BUILD COMPLETE")
    print("="*60)
    print(f"Total chunks indexed: {stats['total_chunks']}")
    print(f"Guideline distribution: {stats['guideline_types']}")
    print(f"Database location: {stats['db_path']}")


def query_regulatory(query: str, guideline_type: str = None) -> None:
    """Query the regulatory knowledge base with LLM-powered responses."""
    print("\n" + "="*60)
    print("REGULATORY QUERY (LLM-Powered)")
    print("="*60)
    
    from src.rag_engine import RAGEngine
    
    engine = RAGEngine()
    result = engine.query_with_llm(query, guideline_type=guideline_type, task_type="answer")
    
    print(f"\nQuery: {query}")
    if guideline_type:
        print(f"Filter: {guideline_type}")
    
    if result['status'] == 'llm_not_configured':
        print("\n⚠️  LLM not configured. Set GOOGLE_API_KEY environment variable.")
        print("    Showing raw retrieved content instead.\n")
    
    print("\n--- Response ---")
    print(result['response'])
    
    print("\n--- Sources ---")
    for src in result.get('sources', []):
        print(f"  • {src['source']} ({src['guideline_type']})")


def summarize_topic(topic: str, guideline_type: str = None) -> None:
    """Summarize a regulatory topic with LLM-powered responses."""
    print("\n" + "="*60)
    print("GUIDELINE SUMMARIZATION (LLM-Powered)")
    print("="*60)
    
    from src.rag_engine import RAGEngine
    
    engine = RAGEngine()
    result = engine.query_with_llm(
        f"Summarize the key requirements for: {topic}",
        guideline_type=guideline_type,
        task_type="summarize"
    )
    
    if result['status'] == 'llm_not_configured':
        print("\n⚠️  LLM not configured. Set GOOGLE_API_KEY environment variable.\n")
    
    print(result['response'])
    
    print("\n--- Sources ---")
    for src in result.get('sources', []):
        print(f"  • {src['source']} ({src['guideline_type']})")


def check_compliance(file_path: str, section: str = None) -> None:
    """Check CMC document compliance."""
    print("\n" + "="*60)
    print("CMC COMPLIANCE CHECK")
    print("="*60)
    
    from src.regulatory_agent import RegulatoryAgent
    
    # Read the CMC document
    with open(file_path, 'r', encoding='utf-8') as f:
        cmc_content = f.read()
    
    agent = RegulatoryAgent()
    
    # Generate full compliance report
    report = agent.format_compliance_report(cmc_content, cmc_section=section)
    print(report)


def run_tests() -> None:
    """Run test queries to verify the system."""
    print("\n" + "="*60)
    print("RUNNING SYSTEM TESTS")
    print("="*60)
    
    from src.rag_engine import RAGEngine
    
    engine = RAGEngine()
    
    test_queries = [
        "liposome size distribution requirements",
        "ICH Q1A stability conditions",
        "impurity limits for doxorubicin",
        "aseptic processing requirements",
        "analytical method validation"
    ]
    
    print("\n--- Testing RAG Retrieval ---\n")
    
    for query in test_queries:
        print(f"Query: {query}")
        results = engine.retrieve(query, k=3)
        
        if results:
            print(f"  ✓ Found {len(results)} results")
            for i, r in enumerate(results, 1):
                print(f"    {i}. [{r['guideline_type']}] {r['source']} (score: {r['score']:.3f})")
        else:
            print(f"  ✗ No results found")
        print()
    
    print("="*60)
    print("TESTS COMPLETE")
    print("="*60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Regulatory Compliance Agent for CMC Documents',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/main.py build
  python src/main.py query "liposome particle size requirements"
  python src/main.py query "stability conditions" --type FDA
  python src/main.py summarize "ICH Q1A stability testing"
  python src/main.py check data/sample_cmc/document.txt --section 3.2.P
  python src/main.py test
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Build command
    subparsers.add_parser('build', help='Build the vector database from documents')
    
    # Query command
    query_parser = subparsers.add_parser('query', help='Query regulatory requirements')
    query_parser.add_argument('question', type=str, help='The regulatory question')
    query_parser.add_argument('--type', '-t', type=str, choices=['FDA', 'ICH', 'USP'],
                              help='Filter by guideline type')
    
    # Summarize command
    summarize_parser = subparsers.add_parser('summarize', help='Summarize a regulatory topic')
    summarize_parser.add_argument('topic', type=str, help='The topic to summarize')
    summarize_parser.add_argument('--type', '-t', type=str, choices=['FDA', 'ICH', 'USP'],
                                  help='Filter by guideline type')
    
    # Check command
    check_parser = subparsers.add_parser('check', help='Check CMC document compliance')
    check_parser.add_argument('file', type=str, help='Path to CMC document')
    check_parser.add_argument('--section', '-s', type=str, help='CMC section (e.g., 3.2.S, 3.2.P)')
    
    # Test command
    subparsers.add_parser('test', help='Run test queries to verify the system')
    
    args = parser.parse_args()
    
    if args.command == 'build':
        build_database()
    elif args.command == 'query':
        query_regulatory(args.question, guideline_type=getattr(args, 'type', None))
    elif args.command == 'summarize':
        summarize_topic(args.topic, guideline_type=getattr(args, 'type', None))
    elif args.command == 'check':
        check_compliance(args.file, section=getattr(args, 'section', None))
    elif args.command == 'test':
        run_tests()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
