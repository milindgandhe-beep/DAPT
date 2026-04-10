"""
METADATA DOCUMENTATION
----------------------
Script Name: ingest.py (DAPT Edition)
Description: High-performance PDF-to-JSONL converter designed for Domain-Adaptive 
             Pre-Training. Extracts raw text, normalizes whitespace, and 
             implements a sliding window chunking strategy for long documents.
Organization: Sycamore Informatics
Version: 1.0.0
"""

import fitz  # PyMuPDF
import json
import os
import argparse
from pathlib import Path
from tqdm import tqdm

def clean_text(text):
    """
    Normalizes whitespace and removes control characters to ensure 
    high-quality training data for the LLM.
    """
    if not text:
        return ""
    # Standardize whitespace by splitting and re-joining
    text = " ".join(text.split())
    return text

def chunk_text(text, chunk_size, overlap):
    """
    Splits text into overlapping chunks. 
    Crucial for DAPT to ensure that semantic context isn't lost at the 
    boundaries of the model's sequence length.
    """
    chunks = []
    # If text is shorter than chunk_size, return it as a single unit
    if len(text) <= chunk_size:
        return [text]
    
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        # Move the start pointer forward by (chunk_size - overlap) to create the 'sliding window'
        start += (chunk_size - overlap)
        
        # Stop if the remaining text is too small to provide meaningful training signal
        if len(text) - start < 100: 
            break
            
    return chunks

def process_pdfs(input_dir, output_file, min_len, chunk_size, overlap):
    """
    Main processing loop: Iterates through PDFs, extracts text via PyMuPDF, 
    and streams JSONL output to disk to minimize memory footprint.
    """
    pdf_path = Path(input_dir)
    files = list(pdf_path.glob("*.pdf"))
    
    if not files:
        print(f"[!] Error: No PDFs found in {input_dir}")
        return

    print(f"🚀 DAPT Ingestion: Processing {len(files)} PDFs from: {input_dir}")
    
    total_chunks = 0
    # Opening file in 'w' mode to create/overwrite the training set
    with open(output_file, 'w', encoding='utf-8') as f:
        for file_path in tqdm(files, desc="Converting"):
            try:
                # Open PDF using fitz (PyMuPDF) for high-speed extraction
                doc = fitz.open(file_path)
                full_content = ""
                for page in doc:
                    full_content += page.get_text() + " "
                
                cleaned = clean_text(full_content)
                
                # Quality Gate: Only process documents that meet the minimum length requirement
                if len(cleaned) >= min_len:
                    # Create overlapping segments for the training corpus
                    chunks = chunk_text(cleaned, chunk_size, overlap)
                    
                    for chunk in chunks:
                        # Write as JSONL (one JSON object per line)
                        f.write(json.dumps({"text": chunk}, ensure_ascii=False) + '\n')
                        total_chunks += 1
                
                doc.close()
            except Exception as e:
                print(f"\n❌ Failed to process {file_path.name}: {e}")

    print(f"\n✅ Success! Created {output_file}")
    print(f"[*] Total training chunks: {total_chunks}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sycamore DAPT PDF-to-JSONL Ingestor")
    
    # Path Arguments
    parser.add_argument("--input", type=str, default="./pdfs", help="Folder containing source PDFs")
    parser.add_argument("--output", type=str, default="./data/train.jsonl", help="Output JSONL path for training")
    
    # Chunking & Quality Arguments
    # Note: 8000 chars is roughly 2000 tokens, ideal for many base model context windows
    parser.add_argument("--min_length", type=int, default=500, 
                        help="Minimum character length to keep a document")
    parser.add_argument("--chunk_size", type=int, default=8000, 
                        help="Character length per chunk (approx 2000 tokens)")
    parser.add_argument("--overlap", type=int, default=1000, 
                        help="Overlap between chunks to preserve context")

    args = parser.parse_args()

    # Ensure output directory exists before writing
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    process_pdfs(args.input, args.output, args.min_length, args.chunk_size, args.overlap)
