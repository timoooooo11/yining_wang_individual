README.txt  
==============================

Project Title: Fine-Grained Qualitative Analysis of ChatGPT-Based Question Answering  
Author: Yining Wang  
Student ID: K24007713  
Degree Programme: MSc Data Science  
Supervisor: Dr. Lin Gui  
Academic Year: 2024–2025

Note: This file serves as the main documentation for the supplemental project archive submitted as part of MSc Dissertation 2024–2025.

Overview:  
This project investigates fine-grained sentence-level semantic evaluation for ChatGPT-based question answering systems. It introduces a hybrid framework combining a fine-tuned Cross-Encoder, sentence-level scoring, and group-wise consistency metrics to assess the factual alignment and stability of generated responses. The evaluation is supported by human-annotated QA pairs and multi-round generation from LLaMA-based local models.

----------------------------------------
Folder Structure and Contents
----------------------------------------

- `data/`  
  • Input data for training and evaluation.  
  • Files include:  
    - `fine_tune_data.jsonl`: Supervised training data for Cross-Encoder  
    - `generated_answers.json`: Model-generated QA responses  
    - `reformatted_gpt_o1_responses_with_label.json`: Normalized reference-annotated dataset  

- `evaluate/`  
  • Core logic for model evaluation, semantic scoring, and metric analysis.  
  • Main scripts:  
    - `run_evaluation.py`: Entry point for running evaluation pipeline  
    - `metrics.py`: Definitions of F1, accuracy, MSE, AUROC, etc.  
    - `threshold_search.py`: Finds optimal decision threshold  
    - `semantic_model.py`: Loads and applies Cross-Encoder scoring  
    - `fine_tune_e5.py`: Fine-tuning pipeline for the semantic regression model  

- `evaluation_results/`  
  • Stores evaluation outputs and visualizations.  
  • Includes:  
    - `eval_summary_*.json`: Aggregated results across evaluation rounds  
    - `comparison_plot_*.png`, `figure_5_10_score_trend.png`: Plots featured in the final report  
    - `llama_scoring_results.json`: Sentence-level self-scores from LLaMA model  

- `model/` and `finetuned_e5/`  
  • Saved model checkpoints and fine-tuned weights  

- `pipeline/` and `scripts/`  
  • Supporting scripts for formatting, pre-processing, or testing models  

- `faiss.index`, `faiss_document_store.db`  
  • Experimental sentence retrieval index (not used in final evaluation pipeline)  

- `.env`, `requirements.txt`  
  • Python dependencies and environment configurations (Python 3.10+)  

• Saved model checkpoints and fine-tuned weights  
  ⚠️ Not included due to file size; see below for recovery instructions.

----------------------------------------
Instructions to Run Evaluation
----------------------------------------

## Model Files (Not Included)

To keep the submission under the 500MB limit, the following model directories have been excluded:
- `./model/`: Local LLaMA model for self-reflective scoring
- `./finetuned_e5/`: Fine-tuned Cross-Encoder for sentence-level semantic regression

To run the system:
1. Place the required model files in the above directories.
2. For `finetuned_e5`, you can re-download `intfloat/e5-large-v2` or fine-tune your own model using the data provided in `data/`.
3. For `model/`, you may configure a local LLaMA model or replace it with another scorer. See `pipeline/llama_scorer.py` for details.

1. Create a Python virtual environment and install dependencies:
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

2. Run evaluation using:
python evaluate/run_evaluation.py

3. Outputs including scores, metrics, and plots will be saved to the `evaluation_results/` directory.

Note: Due to file size, some model checkpoints may be omitted from submission and replaced by processed outputs.

----------------------------------------
Certification of Authorship
----------------------------------------

I verify that I am the sole author of the programs contained in this archive,  
except where explicitly stated to the contrary.

Signed: Yining Wang  
Date: August 3, 2025