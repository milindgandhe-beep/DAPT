"""
METADATA DOCUMENTATION
----------------------
Script Name: benchmark_comparison.py
Description: Comparative benchmarking suite for the DAPT project. 
             Sequentially loads baseline and fine-tuned (Expert) models 
             to generate side-by-side responses for qualitative and 
             quantitative analysis.
Organization: Sycamore Informatics
Version: 1.3.0
"""

import csv
import os
import gc
from tqdm import tqdm
import mlx.core as mx
from mlx_lm import load, generate

def run_inference(model_path, rows, column_name, result_key):
    """
    Loads a specific model, runs batch inference, and ensures the model 
    is fully purged from memory before returning to prevent VRAM overflow.
    """
    print(f"\n🚀 Loading model: {model_path}")
    try:
        model, tokenizer = load(model_path)
    except Exception as e:
        print(f"❌ Failed to load {model_path}: {e}")
        return

    # Generation Parameters: 
    # High repetition penalty to ensure the model provides unique compliance data
    gen_kwargs = {
        "max_tokens": 500,
        "repetition_penalty": 1.15,
        "repetition_context_size": 64
    }

    for row in tqdm(rows, desc=f"Inference ({result_key})"):
        prompt_text = row[column_name]
        try:
            # Robust Parameter Handling:
            # MLX versions vary between 'temp' and 'temperature' arguments.
            # This try/except block ensures cross-version compatibility.
            answer = generate(
                model, 
                tokenizer, 
                prompt=prompt_text, 
                temp=0.3,
                **gen_kwargs
            )
            row[result_key] = answer.strip()
        except TypeError:
            try:
                # Fallback to 'temperature' if 'temp' is unsupported
                answer = generate(
                    model, 
                    tokenizer, 
                    prompt=prompt_text, 
                    temperature=0.3,
                    **gen_kwargs
                )
                row[result_key] = answer.strip()
            except Exception:
                # Absolute fallback for legacy or extremely new MLX implementations
                answer = generate(model, tokenizer, prompt=prompt_text, max_tokens=500)
                row[result_key] = answer.strip()
        except Exception as e:
            row[result_key] = f"ERROR: {str(e)}"
        
        # Immediate cache clearing after each prompt to maintain GPU stability
        mx.clear_cache()

    # Memory Isolation:
    # Explicitly deleting objects and calling GC is required on Apple Silicon 
    # when switching between large 8B parameter models.
    del model
    del tokenizer
    gc.collect()
    mx.clear_cache()
    print(f"✅ Fully unloaded {model_path}")

def main():
    # --- CONFIGURATION ---
    # NATIVE_MODEL: The baseline 4-bit model
    # EXPERT_MODEL: Path to your local DAPT adapters or merged model
    NATIVE_MODEL = "mlx-community/Qwen3-8B-4bit"
    EXPERT_MODEL = "./qwen3-domain-expert"
    INPUT_FILE = "prompts.csv"
    OUTPUT_FILE = "model_comparison_results.csv"

    if not os.path.exists(INPUT_FILE):
        print(f"❌ {INPUT_FILE} not found!")
        return

    # Load test prompts
    with open(INPUT_FILE, mode='r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        headers = reader.fieldnames

    # Identify the prompt source column (supports 'prompt', 'question', or 'text')
    col = next((k for k in headers if k.lower().strip() in ['prompt', 'question', 'text']), headers[0])

    # 1. Benchmark Baseline
    run_inference(NATIVE_MODEL, rows, col, "native_qwen_answer")

    # 2. Benchmark Domain Expert
    run_inference(EXPERT_MODEL, rows, col, "expert_qwen_answer")

    # 3. Consolidate Results
    # Appends new columns to the original CSV structure for easy side-by-side review
    new_headers = headers + ["native_qwen_answer", "expert_qwen_answer"]
    with open(OUTPUT_FILE, mode='w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=new_headers)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✨ Benchmark complete! Open '{OUTPUT_FILE}' to see the difference.")

if __name__ == "__main__":
    main()
