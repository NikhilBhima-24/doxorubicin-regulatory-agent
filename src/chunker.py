"""
Text Chunker Module
Splits documents into semantically coherent chunks for embedding.
"""

import re
from typing import Generator


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    # Pattern to split on sentence endings while handling abbreviations
    sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])'
    sentences = re.split(sentence_pattern, text)
    return [s.strip() for s in sentences if s.strip()]


def count_words(text: str) -> int:
    """Count words in text."""
    return len(text.split())


def chunk_document(
    text: str,
    source: str,
    guideline_type: str,
    min_chunk_words: int = 300,
    max_chunk_words: int = 500,
    overlap_sentences: int = 2
) -> Generator[dict, None, None]:
    """
    Split document text into semantically coherent chunks.
    
    Args:
        text: Full document text
        source: Source filename
        guideline_type: FDA/ICH/USP/OTHER
        min_chunk_words: Minimum words per chunk
        max_chunk_words: Maximum words per chunk  
        overlap_sentences: Number of sentences to overlap between chunks
        
    Yields:
        Dict with: text, source, guideline_type, chunk_index
    """
    # Split into paragraphs first for better semantic coherence
    paragraphs = re.split(r'\n\n+', text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    
    current_chunk = []
    current_word_count = 0
    chunk_index = 0
    
    for para in paragraphs:
        para_words = count_words(para)
        
        # If adding this paragraph exceeds max, yield current chunk
        if current_word_count + para_words > max_chunk_words and current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            yield {
                'text': chunk_text,
                'source': source,
                'guideline_type': guideline_type,
                'chunk_index': chunk_index,
                'word_count': current_word_count
            }
            chunk_index += 1
            
            # Keep last paragraph for overlap if there are multiple paragraphs
            if len(current_chunk) > 1:
                current_chunk = [current_chunk[-1]]
                current_word_count = count_words(current_chunk[0])
            else:
                current_chunk = []
                current_word_count = 0
        
        # Add paragraph to current chunk
        current_chunk.append(para)
        current_word_count += para_words
        
        # If we've reached minimum and next would exceed max, yield
        if current_word_count >= min_chunk_words:
            # Check if we should yield based on natural break
            if para.endswith(('.', ':', ')')) or current_word_count >= max_chunk_words - 50:
                chunk_text = '\n\n'.join(current_chunk)
                yield {
                    'text': chunk_text,
                    'source': source,
                    'guideline_type': guideline_type,
                    'chunk_index': chunk_index,
                    'word_count': current_word_count
                }
                chunk_index += 1
                
                # Keep last paragraph for context overlap
                if len(current_chunk) > 1:
                    current_chunk = [current_chunk[-1]]
                    current_word_count = count_words(current_chunk[0])
                else:
                    current_chunk = []
                    current_word_count = 0
    
    # Yield any remaining content
    if current_chunk and current_word_count > 50:
        chunk_text = '\n\n'.join(current_chunk)
        yield {
            'text': chunk_text,
            'source': source,
            'guideline_type': guideline_type,
            'chunk_index': chunk_index,
            'word_count': current_word_count
        }


def chunk_documents(documents: list[dict]) -> list[dict]:
    """
    Chunk all documents into embedding-ready pieces.
    
    Args:
        documents: List of dicts with: source, guideline_type, text
        
    Returns:
        List of chunks with metadata
    """
    all_chunks = []
    
    for doc in documents:
        chunks = list(chunk_document(
            text=doc['text'],
            source=doc['source'],
            guideline_type=doc['guideline_type']
        ))
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")
    
    return all_chunks


if __name__ == "__main__":
    # Test chunking with sample text
    sample_text = """
    This is a test document for regulatory compliance.
    
    Section 1: Introduction
    The purpose of this guidance is to provide recommendations for the development
    of liposomal drug products. This guidance applies to new drug applications and
    abbreviated new drug applications for products intended for intravenous use.
    
    Section 2: Quality Considerations
    Manufacturers should establish appropriate specifications for the drug substance
    and drug product. Critical quality attributes should be identified based on the
    mechanism of action and clinical performance requirements.
    
    Section 3: Stability Testing
    Stability studies should be conducted according to ICH guidelines. Storage conditions
    should be appropriate for the intended market and distribution chain.
    """
    
    chunks = list(chunk_document(sample_text, "test.pdf", "FDA", min_chunk_words=20, max_chunk_words=50))
    print(f"Generated {len(chunks)} chunks from sample text")
    for chunk in chunks:
        print(f"  Chunk {chunk['chunk_index']}: {chunk['word_count']} words")
