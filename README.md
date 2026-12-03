# Parasite Egg Classification with DenseNet121

**Individual machine learning project · University of Naples Federico II · 2025/2026**  
**Author:** Alessandro Coppola

## Overview

A deep learning pipeline for ten-class classification of parasitic elements in real-world microscopy image patches acquired with the Kubic FLOTAC Microscope (KFM). The project addresses class imbalance, visually similar categories, debris, variable illumination and defocus. It was developed for the UniNa Machine Learning 2025/2026 Kaggle competition.

## Methodology

- Transfer learning using ImageNet-pretrained DenseNet121, with a ten-class linear classifier.
- 224 × 224 RGB preprocessing, ImageNet normalization and training augmentation (flips, rotation, color jitter, Gaussian blur and random erasing).
- Inverse-frequency weighted cross-entropy to address class imbalance.
- Two-stage training: five epochs of classifier-only training with Adam, then 30 epochs of full fine-tuning with AdamW and cosine annealing. The final run uses a backbone learning rate of 3e-4, classifier learning rate of 1.5e-3 and weight decay of 3e-4. The classifier is reinitialized at the start of phase two in the supplied implementation.
- Nine short hyperparameter experiments comparing learning rate, dropout and weight decay; additional recorded learning-rate comparisons and a ResNet50 baseline.
- Model checkpointing based on validation balanced accuracy; three-view test-time augmentation (original, horizontal flip and vertical flip) for internal testing and submission.

## Evaluation and recorded results

| Evaluation | Balanced accuracy |
| --- | ---: |
| ResNet50 baseline, recorded best validation | 84.30% |
| DenseNet121, best validation in final training log | **98.51%** |
| DenseNet121, internal hold-out with TTA | **97.92%** |

The notebook reports 12,563 labeled patches, 3,138 competition test patches, 2,513 internal hold-out patches and 10,050 patches in the remaining pool. Fold 0 uses 8,040 training and 2,010 validation patches. Five stratified folds are assigned, but only fold 0 is used in the main run; no five-fold aggregate score is claimed. Splits are patch-level, not grouped by acquisition session, so session leakage cannot be ruled out. The baseline uses a different training schedule. The results are from saved notebook outputs, not independently reproduced or official Kaggle leaderboard results.

![Model comparison](results/architecture-comparison.png)

![Confusion matrix](results/confusion-matrix.png)

Additional plots: [hyperparameter comparison](results/hyperparameter-comparison.png) and [backbone learning rate](results/backbone-learning-rate.png).

## Repository structure

- `parasite_classification.ipynb` — original experiment code with outputs cleared and selected explanatory notes corrected.
- `results/` — aggregate plots exported from the supplied notebook's saved outputs.
- `requirements.txt` — main Python dependencies.

## Reproduction

Use an authorized Kaggle notebook with the competition dataset attached and GPU enabled. The source notebook includes an environment setup cell targeting a Tesla P100 with PyTorch 2.3.1 / torchvision 0.18.1 (CUDA 11.8); adapt this cell to your environment if necessary. Run the cells sequentially, including the exploratory runs if desired. The final inference cell generates predictions in the competition's `ID,class_label` format. Data, model weights and submission files are not included. No model was retrained during portfolio preparation.

## Data and access

[UniNa – ML 25/26 – Parasite Egg Classification Contest](https://www.kaggle.com/competitions/uni-na-ml-25-26-parasite-egg-classification-contest/overview). The challenge is private; access to its data is governed by the organizers. Keep this repository private until code and result sharing is explicitly permitted. This academic classifier is not a clinically validated diagnostic system.
