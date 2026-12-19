# CISC839 Assignment 3

<p align="center">
  <img src="docs/06-figs/03_clusters_pca.png" alt="Cluster visualization" width="45%">
  &nbsp; &nbsp;
  <img src="docs/06-figs/04_confusion_matrix_normalized.png" alt="Classification results" width="45%">
</p>

## Table of Contents

- [Overview](#overview)
- [Key features](#key-features)
- [Setup](#setup)
- [Usage](#usage)
- [Author](#author)

## Overview

This project analyzes pull request review effort patterns in open-source repositories from the MSR 2026 Mining Challenge. The analysis identifies natural groups in agentic PRs based on review effort and predicts effort groups from PR descriptions.

The dataset contains GitHub pull requests authored by human developers and AI coding agents. The approach combines clustering (K-means) for label discovery with text classification (TF-IDF + Logistic Regression) for predicting effort groups from PR descriptions.

Key results: K-means with k=4 achieves silhouette=0.395 and identifies four distinct effort profiles. Text classification achieves macro-F1=0.597 on imbalanced 4-class classification.

## Key features

- **Effort dimension engineering**: Five domain-distinct dimensions derived from the dataset (time_to_merge_hours, n_formal_reviews, n_review_comments, n_unique_reviewers, churn_per_review_cycle).
- **K-means clustering**: Justified choice over GMM and DBSCAN for zero-inflated data. Selection of k=4 balances silhouette score with domain interpretability.
- **TF-IDF classification**: Text representation with bigrams, Logistic Regression with class_weight=balanced for handling 5-45% class imbalance.
- **AI prompt documentation**: Excel file tracking all AI-assisted decisions with purpose, prompt, and evaluation.

Weights & Biases: [review-effort-clustering-and-classification](https://forge.coreweave.com/wandb/elsayedelmandoh7/review-effort-clustering-and-classification) - the logged run.

## Setup

### 0. Prerequisites

- conda installed
- git installed

### 1. Clone the repository

```bash
git clone https://github.com/anomalyco/cisc839-assignment-3.git
cd cisc839-assignment-3
```

### 2. Create conda environment

```bash
conda create -n dataqueens python=3.12 -y
conda activate dataqueens
pip install -r requirements.txt
```

### 3. Environment variables

Create a `.env` file with any required variables. See `.env.example` for reference.

## Usage

```bash
jupyter notebook notebooks/
```

Run notebooks in order:
1. `01-data-loading-and-prep.ipynb`
2. `02-task1.1-effort-dimensions.ipynb`
3. `03-task1.2-clustering.ipynb`
4. `04-task2.1-2.2-classification.ipynb`
5. `05-task2.3-error-analysis.ipynb`
6. `06-task3-genai-reflection.ipynb`

## Kaggle Notebook

Kaggle notebook: https://www.kaggle.com/code/elsayedelmandoh/review-effort-clustering-and-classification - the K-Means effort profiles and the TF-IDF classifier, run end to end on Kaggle.

## Author

Elsayed Elmandoh - NLP/LLM Engineer - [elsayedelmandoh.github.io](https://elsayedelmandoh.github.io/)
