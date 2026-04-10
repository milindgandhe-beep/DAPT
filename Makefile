# ====================================================================
# SYCAMORE INFORMATICS - DAPT PROJECT MAKEFILE
# Description: Orchestrates the Domain-Adaptive Fine-Tuning pipeline.
# ====================================================================

# Executables
PYTHON := uv run python
MLX_TRAIN := uv run python -m mlx_lm.lora

# Paths
DATA_DIR := ./data
PDF_DIR := ./pdfs
TRAIN_JSONL := $(DATA_DIR)/train.jsonl
PROMPTS_CSV := prompts.csv
RESULTS_CSV := model_comparison_results.csv

# Default targets
.PHONY: help setup ingest train benchmark clean

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-15s\033[0m %s\n", $$1, $$2}'

setup: ## Initialize environment and install dependencies
	@echo "[*] Setting up DAPT environment..."
	python3 -m pip install uv
	$(PYTHON) setup_ragas_ec2.py
	@echo "[*] Environment ready."

ingest: ## Process PDFs into training-ready JSONL
	@echo "[*] Starting PDF ingestion and chunking..."
	$(PYTHON) ingest.py --input $(PDF_DIR) --output $(TRAIN_JSONL)

train: ## Run DAPT training using MLX LoRA
	@echo "[*] Launching MLX LoRA training..."
	$(PYTHON) train_dapt.py

benchmark: ## Run side-by-side comparison between Native and Expert models
	@echo "[*] Running model comparison benchmarks..."
	@if [ ! -f $(PROMPTS_CSV) ]; then echo "❌ Error: $(PROMPTS_CSV) not found!"; exit 1; fi
	$(PYTHON) benchmark_comparison.py

clean: ## Remove generated data and result files
	@echo "[*] Cleaning project workspace..."
	rm -rf $(DATA_DIR)
	rm -f $(RESULTS_CSV)
	@echo "[*] Cleanup complete."
