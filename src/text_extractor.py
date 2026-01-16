"""
Text Extractor Module
Extracts text from PDF, TXT, and DOCX files with cleaning capabilities.
"""

import os
import re
from pathlib import Path
from typing import Optional
import pdfplumber


def clean_text(text: str) -> str:
    """
    Clean extracted text by removing headers, footers, page numbers,
    and normalizing whitespace while preserving regulatory clause meaning.
    """
    # Remove common page number patterns
    text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
    text = re.sub(r'\n\s*Page\s+\d+\s*(of\s+\d+)?\s*\n', '\n', text, flags=re.IGNORECASE)
    
    # Remove common header/footer patterns
    text = re.sub(r'\n\s*-\s*\d+\s*-\s*\n', '\n', text)  # - 1 - style
    text = re.sub(r'\n\s*\[\d+\]\s*\n', '\n', text)  # [1] style
    
    # Remove excessive whitespace while preserving paragraph breaks
    text = re.sub(r'[ \t]+', ' ', text)  # Multiple spaces/tabs to single space
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)  # Multiple newlines to double
    
    # Clean up lines that are just whitespace
    lines = text.split('\n')
    cleaned_lines = [line.strip() for line in lines]
    text = '\n'.join(cleaned_lines)
    
    return text.strip()


def extract_from_pdf(file_path: str) -> str:
    """Extract text from a PDF file using pdfplumber."""
    text_parts = []
    
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                text_parts.append(page_text)
    
    full_text = '\n\n'.join(text_parts)
    return clean_text(full_text)


def extract_from_txt(file_path: str) -> str:
    """Extract text from a plain text file."""
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()
    return clean_text(text)


def extract_from_docx(file_path: str) -> str:
    """Extract text from a DOCX file."""
    try:
        from docx import Document
        doc = Document(file_path)
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        text = '\n\n'.join(paragraphs)
        return clean_text(text)
    except Exception as e:
        print(f"Error extracting from DOCX {file_path}: {e}")
        return ""


def extract_text(file_path: str) -> Optional[str]:
    """
    Extract text from a file based on its extension.
    
    Args:
        file_path: Path to the file
        
    Returns:
        Extracted and cleaned text, or None if extraction failed
    """
    path = Path(file_path)
    ext = path.suffix.lower()
    
    try:
        if ext == '.pdf':
            return extract_from_pdf(file_path)
        elif ext == '.txt':
            return extract_from_txt(file_path)
        elif ext in ['.docx', '.doc']:
            return extract_from_docx(file_path)
        else:
            print(f"Unsupported file type: {ext}")
            return None
    except Exception as e:
        print(f"Error extracting text from {file_path}: {e}")
        return None


def determine_guideline_type(file_path: str) -> str:
    """Determine the regulatory guideline type from filename."""
    filename = Path(file_path).name.upper()
    
    if 'FDA' in filename:
        return 'FDA'
    elif 'ICH' in filename:
        return 'ICH'
    elif 'USP' in filename:
        return 'USP'
    else:
        return 'OTHER'


def scan_and_extract(directories: list[str]) -> list[dict]:
    """
    Scan directories and extract text from all supported files.
    
    Args:
        directories: List of directory paths to scan
        
    Returns:
        List of dicts with: source, guideline_type, text
    """
    documents = []
    supported_extensions = {'.pdf', '.txt', '.docx', '.doc'}
    
    for directory in directories:
        dir_path = Path(directory)
        if not dir_path.exists():
            print(f"Directory not found: {directory}")
            continue
            
        for file_path in dir_path.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                print(f"Extracting: {file_path.name}")
                text = extract_text(str(file_path))
                
                if text and len(text.strip()) > 100:  # Skip nearly empty files
                    documents.append({
                        'source': file_path.name,
                        'source_path': str(file_path),
                        'guideline_type': determine_guideline_type(str(file_path)),
                        'text': text
                    })
                else:
                    print(f"  Skipped (empty or too short): {file_path.name}")
    
    return documents


if __name__ == "__main__":
    # Test extraction
    base_dir = Path(__file__).parent.parent / "data"
    directories = [
        str(base_dir / "guidelines"),
        str(base_dir / "monographs")
    ]
    
    documents = scan_and_extract(directories)
    print(f"\nExtracted {len(documents)} documents:")
    for doc in documents:
        print(f"  - {doc['source']} ({doc['guideline_type']}): {len(doc['text'])} chars")
