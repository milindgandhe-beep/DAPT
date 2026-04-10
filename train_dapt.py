"""
METADATA DOCUMENTATION
----------------------
Script Name: train_dapt.py
Description: Execution script for Domain-Adaptive Fine-Tuning (DAPT) using 
             the MLX framework. Optimized for Apple Silicon via LoRA 
             (Low-Rank Adaptation) with 4-bit quantization.
Organization: Sycamore Informatics
Version: 1.0.0
"""

import subprocess
import os

def run_training():
    """
    Executes the MLX LoRA training command with optimized hyperparameters 
    for 8B parameter models on Mac hardware.
    """
    
    # Ensure the data directory exists and contains train.jsonl/valid.jsonl
    if not os.path.exists("./data"):
        print("[!] Error: Data directory './data' not found. Run ingest.py first.")
        return

    # Constructing the MLX command 
    # --model: Base 4-bit Qwen3 model optimized for MLX 
    # --iters: Set to 310 iterations for the initial DAPT pass 
    # --num-layers: Targeting 16 layers for a balanced memory footprint 
    # --grad-checkpoint: Enabled to reduce VRAM usage during backpropagation 
    cmd = [
        "uv", "run", "python", "-m", "mlx_lm.lora",
        "--model", "mlx-community/Qwen3-8B-4bit",
        "--train",
        "--data", "./data",
        "--iters", "310",
        "--batch-size", "2",
        "--num-layers", "16",
        "--max-seq-length", "2048",
        "--learning-rate", "1e-5",
        "--grad-checkpoint",
        "--steps-per-report", "10",
        "--save-every", "100",
        "--steps-per-eval", "100",
        "--val-batches", "10"
    ]

    print("🚀 Starting Sycamore DAPT Training...")
    print(f"[*] Command: {' '.join(cmd)}")
    
    try:
        # Run the subprocess and stream output to the console
        subprocess.run(cmd, check=True)
        print("\n✅ Training Complete. Adapters saved in the default MLX directory.")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed: {e}")
    except KeyboardInterrupt:
        print("\n[*] Training interrupted by user.")

if __name__ == "__main__":
    run_training()
