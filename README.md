
# RAG-Enhanced LLM for Explainable Financial Fraud Detection

A research project exploring whether Retrieval-Augmented Generation (RAG) can provide historical context for financial fraud detection using a Large Language Model (LLM).

## Overview

Financial fraud detection is challenging because fraudulent transactions are relatively rare and model predictions can be difficult to interpret.

This project explores a LightGBM baseline and two RAG approaches:
- **Standard RAG:** Retrieves six similar historical transactions.
- **Class-Aware RAG:** Attempts to include examples from both classes in the retrieved context.

The retrieved examples are passed to Qwen2.5:3b to generate a prediction and supporting evidence.

## Technologies

- Python
- LightGBM
- Pandas and NumPy
- Retrieval-Augmented Generation (RAG)
- Qwen2.5:3b through Ollama
- Streamlit
- Scikit-learn

## Project Structure

```text
├── app/          # Streamlit dashboard
├── data/         # Local datasets (not included)
├── docs/         # Project report and documentation
├── models/       # Local model artifacts (not included)
├── notebooks/    # Experiments and analysis
├── results/      # Experimental results
├── src/          # Source code and experiment scripts
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies using `pip install -r requirements.txt`.
4. Download the dataset separately and place it in the expected local data directory.
5. Follow the project-specific instructions for preprocessing, model evaluation, and the dashboard.

The exact commands and data paths will be documented after verifying the current project configuration.

## Experimental Findings

The exploratory experiments show that retrieval strategy strongly affects fraud detection behavior.

Standard RAG achieved higher accuracy and precision in the evaluated sample, while Class-Aware RAG achieved higher fraud recall but generated substantially more false positives.

These results are exploratory. The RAG evaluation used a 2,000-row sample, while the LightGBM baseline metrics were calculated on the full test partition. The results therefore should not be treated as a direct, matched comparison.

Evidence-field completeness measures whether text was returned, not whether an explanation is factually correct or faithful to the model.

## Limitations

- Test results were examined during development.
- RAG and baseline metrics were calculated on different evaluation sets.
- Generated explanations require further faithfulness evaluation.
- A fresh, untouched test set is needed for a stronger final assessment.

## Dataset

The project uses the IEEE-CIS Fraud Detection dataset. Obtain it from its official Kaggle competition page and follow its usage terms.

## Author

Ankith M

M.Tech CSE (Data Sciences)  
MIT Bengaluru
