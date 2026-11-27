# NLP Thesis ELTE AI

## Title

NLP: Sentiment analysis on product reviews at Amazon

# Sentiment Analysis on Amazon Automotive Product Reviews

Binary sentiment classification (positive / negative) of Amazon product reviews from the automotive segment, comparing LSTM models with pre-trained word embeddings against a fine-tuned BERT model.

This repository accompanies my thesis at **Eötvös Loránd University (ELTE AI)**, MSc in Mathematics, Data Analytics and Machine Learning (2022).

## Overview

The goal is to train models that reach performance close to state-of-the-art sentiment results (e.g. ALBERT and RoBERTa on SST-2) on a real-world e-commerce dataset. Three setups are compared:

1. **Bidirectional LSTM + GloVe (100d)** embeddings
2. **Bidirectional LSTM + Google News word2vec (300d)** embeddings
3. **BERT base**, either with frozen original weights (only the final linear layer is trained) or fully fine-tuned

## Data

- Source: Amazon automotive product reviews (1,000,000+ records in the original dataset)
- Randomly sampled for Google Colab: **200,000 train / 40,000 validation / 10,000 test**
- Labels: ratings 1-2 → negative, 4-5 → positive; 3-star reviews are removed
- Preprocessing: keep reviews with length between 10 and 4,000 characters; truncate to 1,000 (512 for BERT)
- Tokenization: spaCy for the LSTMs, the matching WordPiece tokenizer for BERT

## Models

| Model | Details |
|---|---|
| LSTM | Bidirectional, 2 stacked layers, hidden size 100, dropout 0.5, 15 epochs (PyTorch) |
| BERT base | 12 Transformer layers, hidden size 768, ~110M parameters, fine-tuned for 4 epochs with batch size 2 (Colab memory limit), dropout 0.5 |

All models use cross-entropy loss and the Adam optimizer.

## Results

Evaluated on the 10,000-review test set (original class distribution preserved):

| Model | Test accuracy |
|---|---|
| BERT base (original weights, frozen) | 91.11% |
| LSTM + word2vec | 96.00% |
| LSTM + GloVe | 96.30% |
| **BERT base (fine-tuned)** | **96.80%** |

### Key findings

- Fine-tuned BERT performed best, but the gap to the LSTMs is small (0.5-0.8 percentage points).
- Even frozen BERT with a single trained linear layer exceeds 91% accuracy.
- All trained models start to overfit early: validation loss is lowest around epoch 7 (GloVe), 5 (word2vec) and 2 (BERT), so early stopping is advisable.
- BERT is noticeably better at recognizing negative reviews (88% negative-class recall vs. 83% for GloVe and 81% for word2vec), at similar positive-class recall (~97.5%).
- Hard cases for all models include mixed reviews (praise plus a complaint) and sarcasm or domain-specific language.

## Thesis

The full write-up covers the theory behind neural networks, LSTMs, GloVe, Transformers and BERT, plus the experiments and error analysis: [`thesis.pdf`](thesis.pdf)

## Tech stack

Python · PyTorch · spaCy · Hugging Face Transformers · Google Colab · LaTeX (thesis)

## Author

**Daniel Boda**
Supervisors: Dr. András Lukács, Judit Ács, Bálint Csanády (ELTE AI)
