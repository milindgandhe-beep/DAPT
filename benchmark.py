"""
METADATA DOCUMENTATION
----------------------
Script Name: benchmark.py
Description: Inference-based benchmarking suite for the DAPT project. 
             Loads MLX models/adapters, processes batches of prompts 
             via CSV, and implements aggressive anti-looping sampling 
             parameters for high-stability evaluation.
Organization: Sycamore Informatics
Version: 1.2.0
"""

import csv
import os
import gc
from tqdm import tqdm
import mlx.core as mx
from mlx_lm import load, generate

def run_benchmarks(model_path, input_csv, output_csv):
    """
    Loads the model and runs a batch inference loop across a CSV test set.
    Includes logic for column detection and automatic memory cleanup.
    """
    
    # 1. Model Initialization
    # Loads either a base MLX model or a model+adapter path 
    print(f"🚀 Loading model from {model_path}...")
    try:
        model, tokenizer = load(model_path)
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return

    # 2. File Validation
    # Ensures the prompt set exists and is not empty 
    if not os.path.exists(input_csv):
        print(f"❌ Error: {input_csv} not found.")
        return

    with open(input_csv, mode='r', encoding='utf-8-sig') as infile:
        reader = csv.DictReader(infile)
        rows = list(reader)

    if not rows:
        print("❌ Error: The input CSV is empty.")
        return

    # 3. Dynamic Column Detection
    # Identifies the prompt source column based on common naming conventions 
    first_row = rows[0]
    column_name = next((k for k in first_row.keys() if k.lower().strip() in ['prompt', 'question', 'text']), list(first_row.keys())[0])

    output_headers = list(first_row.keys())
    if 'answer' not in output_headers:
        output_headers.append('answer')

    print(f"🔎 Processing {len(rows)} prompts using column '{column_name}'...")

    # 4. Inference Loop
    # Processes each prompt and streams the result directly to the output file 
    with open(output_csv, mode='w', encoding='utf-8', newline='') as outfile:
        writer = csv.DictWriter(outfile, fieldnames=output_headers)
        writer.writeheader()

        for row in tqdm(rows, desc="Generating Answers"):
            prompt_text = row[column_name]
            
            try:
                # Optimized sampling for stability:
                # - temp=0.3: Low temperature prevents random drift but allows path selection 
                # - repetition_penalty=1.15: Breaks logic loops often seen in 7B-8B models 
                # - max_tokens=600: Sufficient for detailed SOP explanations 
                answer = generate(
                    model, 
                    tokenizer, 
                    prompt=prompt_text, 
                    max_tokens=600,
                    temp=0.3,                 
                    repetition_penalty=1.15,  
                    repetition_context_size=64 
                )
                row['answer'] = answer.strip()
            except Exception as e:
                # Fallback mechanism for standard generation if sampling fails 
                try:
                    answer = generate(model, tokenizer, prompt=prompt_text, max_tokens=600)
                    row['answer'] = answer.strip()
                except:
                    row['answer'] = f"ERROR: {str(e)}"

            # 5. Resource Management
            # Critical for M-series unified memory to prevent leakage over large batches 
            writer.writerow(row)
            mx.clear_cache() # Clears the MLX GPU cache 
            gc.collect()     # Triggers Python garbage collection 

    print(f"\n✅ Finished! Results saved to: {output_csv}")

if __name__ == "__main__":
    # --- CONFIGURATION ---
    # Update MODEL_PATH to point to your new adapter directory if testing DAPT results 
    MODEL_PATH = "mlx-community/Qwen3-8B-4bit"
    INPUT_FILE = "prompts.csv"   
    OUTPUT_FILE = "results_comparison.csv"

    run_benchmarks(MODEL_PATH, INPUT_FILE, OUTPUT_FILE)
