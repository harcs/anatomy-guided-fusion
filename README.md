# WACV 2027: Anatomy-Guided Adaptive Fusion for Symptom-Level Facial Palsy Recognition

## Repository Overview
This repository contains the official implementation of our WACV 2027 paper, **"Anatomy-Guided Adaptive Fusion for Symptom-Level Facial Palsy Recognition"**.

In this repository, we provide:
- Scripts for constructing the symptom-level facial palsy benchmark from the two annotation rounds (coming soon)
- Implementation of the proposed anatomy-guided architecture and its constituent modules
- Training and evaluation scripts to reproduce the reported 5-fold cross-validation performance of our proposed model

## Our Contributions
1. We formulated a symptom-level facial palsy recognition task and constructed the corresponding benchmark
2. Our approach explicitly encodes bilateral eye/mouth asymmetry, retrieves facial context, and adaptively fuses regional evidence
3. We demonstrated improved symptom-level recognition compared to representative baselines

## Symptom-Level Facial Palsy Benchmark
Our benchmark comprises **136 annotated facial palsy images from 58 patients**, alongside 118 healthy subject images from 59 subjects.

Our benchmark provides annotations for **four clinically relevant facial palsy symptoms**:
1. Bell's phenomenon
2. Eye droop
3. Mouth droop
4. Loss of nasolabial fold

### Dataset Reconstruction

To reconstruct our benchmark, first obtain access to the YFP, MEEI, and CK+ datasets from their respective authors.
Scripts for assembling the benchmark images from the original datasets, cropping patient images, and consolidating symptom-level annotations from the two annotation rounds will be made available soon.

## Anatomy-Guided Adaptive Fusion Architecture
Our Anatomy-Guided Adaptive Fusion framework incorporates **three key anatomical inductive biases** for our proposed **symptom-level facial palsy recognition** task:

**1. Bilateral Asymmetry Modelling:** Explicitly models differences between corresponding left and right facial regions to capture asymmetric manifestations of facial palsy.

**2. Context-Aware Anatomical Modelling:** Enriches local eye and mouth representations by selectively retrieving relevant information from the broader facial context.

**3. Symptom-Specific Adaptive Fusion:** Learns to adaptively combine eye and mouth representations according to the anatomical evidence relevant to each symptom.

![Anatomy-guided fusion architecture](images/main_diagram.png)

### Implementation of Architectural Components

The implementations of our proposed anatomy-guided modules are available in the following files:

| Component | Implementation |
|---|---|
| Bilateral Asymmetry Modelling | [bilateral_asymmetry_modelling.py](model/standard_model/bilateral_asymmetry_modelling.py) |
| Local Region-Guided Attention | [local_guided_attn.py](model/standard_model/local_guided_attn.py) |
| Symptom-Specific Adaptive Fusion | [concept_vector_modelling.py](model/standard_model/concept_vector_modelling.py) |
| **Complete Anatomy-Guided Adaptive Fusion Architecture** | [palsy_model.py](model/standard_model/palsy_model.py) |

## Performance of the Proposed Architecture

Our proposed architecture with a Swin-B backbone achieves the following
performance under 5-fold cross-validation:

| F1 | Recall | Precision | Trainable Parameters (M) |
|---:|---:|---:|---:|
| **75.81** | **88.29** |  67.64 | 11.49 |

For comprehensive baseline comparisons, ablation studies and
cross-dataset evaluation results, please refer to our paper.

### Training and Evaluation
To reproduce the reported 5-fold cross-validation performance of our proposed architecture with the Swin-B backbone,

Run: ```python main_anatomy_guided.py```

To preserve reproducibility following code refactoring, we provide the original initial model weights (before training) and RNG states in the initialisation/ directory. For each fold, the training script restores the initial weights and the Python, NumPy, PyTorch, CUDA, and DataLoader RNG states used in the reported experiments. This preserves the starting point for random operations despite changes to the order of RNG calls during setup due to code refactoring.

## Citation

If you find our work useful in your research, please consider citing our paper :)

```bibtex
@inproceedings{anatomyfp2027,
  title     = {Anatomy-Guided Adaptive Fusion for Symptom-Level Facial Palsy Recognition},
  author    = {Oo, Nicole Heng Yim and Lee, Min Hun},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
