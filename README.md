# Anatomy-Guided Adaptive Fusion for Symptom-Level Facial Palsy Recognition
## Overview
In this repository, we provide:
- Scripts for constructing the symptom-level facial palsy benchmark from the two annotation rounds
- Implementation of the proposed anatomy-guided architecture and its constituent modules
- Training and evaluation scripts to reproduce the reported 5-fold cross-validation performance of our proposed model

## Our proposed Anatomy-guided Adaptive Fusion architecture
![Anatomy-guided fusion architecture](images/main_diagram.png)

## Dataset Construction
To reconstruct our dataset, first obtain access to the YFP and MEEI dataset from their respective authors.

## Anatomy-Guided Adaptive Fusion Implementation
To reproduce the main result with the Swin-B backbone, run ```python main_anatomy_guided.py```
