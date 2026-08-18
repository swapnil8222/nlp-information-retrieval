# Information Retrieval System (NLP)

This repository contains the code and reports for a custom Information Retrieval (IR) system developed as part of an academic project at IIT Madras. 

## Project Overview

The goal of this project was to build a robust search engine pipeline capable of querying and retrieving relevant documents from the Cranfield dataset, overcoming the semantic limitations of traditional Vector Space Models.

### Key Features & Techniques
* **BM25 Ranking & Latent Semantic Analysis (LSA):** Engineered a hybrid retrieval model utilizing both BM25 and LSA to better capture semantic relationships between queries and documents.
* **Spell Correction Pipeline:** Developed an adaptive edit-distance based spell correction mechanism to handle Out-of-Vocabulary (OOV) terms dynamically.
* **Text Preprocessing:** Implemented custom tokenization, sentence segmentation, inflection reduction, and stop-word removal modules.
* **Rigorous Benchmarking:** Evaluated system performance against the Cranfield dataset by implementing strict metrics including Mean Average Precision (MAP), nDCG, Precision/Recall, and F-Score.

## Repository Contents

* `informationRetrieval.py` - Core logic for the Hybrid BM25-LSA retrieval model.
* `evaluation.py` - Implementation of statistical evaluation metrics (MAP, nDCG, etc.).
* `tokenization.py`, `stopwordRemoval.py`, `inflectionReduction.py` - Custom NLP preprocessing pipeline.
* `Project_Report.pdf` - Detailed analysis, methodology, and benchmarking results.
* `Assignment2_Report.pdf` - Initial assignment specifications and system architecture design.

## How to Run

1. Ensure the Cranfield dataset is located in a `cranfield/` directory.
2. Execute the main pipeline:
   ```bash
   python main.py -dataset cranfield/ -out_folder output/
   ```
3. To run in custom query mode:
   ```bash
   python main.py -custom -dataset cranfield/ -out_folder output/
   ```
