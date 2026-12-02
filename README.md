# Brain Tumour MRI Classification: VGG16 vs ViT-B/16 vs Hybrid CNN–Transformer

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Test accuracy](https://img.shields.io/badge/Test%20accuracy-99.16%25-brightgreen)](#results)

A controlled comparison of three deep learning models for 4-class brain MRI classification (**glioma, meningioma, pituitary tumour, no tumour**): a fine-tuned VGG16, a pretrained ViT-B/16, and a proposed **dual-branch VGG16 + ViT fusion model**. All three are trained on the same stratified split with the same image size, optimiser, learning rate and loss, and Grad-CAM is used to visualise which image regions drive the predictions.

This work was carried out as a research internship at **RAPID Center, PES University**, and presented at **ICCIS 2026** (8th International Conference on Communication and Intelligent Systems, BITS Pilani, K K Birla Goa Campus). The paper is in [`paper/ICCIS2026_paper.pdf`](paper/ICCIS2026_paper.pdf).

## Highlights

- **99.16% test accuracy** for the hybrid model on a 716-image held-out test set (6 errors out of 716).
- The hybrid **matches ViT-B/16 accuracy in 15 epochs instead of 20** (25% fewer training epochs).
- **All 200 no-tumour scans classified correctly**; the remaining errors are between visually similar tumour types.
- **Grad-CAM** heatmaps for the VGG16 baseline and the hybrid model's CNN branch.

## Results

All models are evaluated on the same 716-image test set, using the checkpoint with the best validation accuracy.

| Model | Test accuracy | Best val. accuracy | Macro F1 | Epochs | Notebook |
|:--|:--:|:--:|:--:|:--:|:--|
| VGG16 (fine-tuned) | 98.74% | 99.02% | 0.99 | 20 | [`vgg16_baseline.ipynb`](notebooks/vgg16_baseline.ipynb) |
| ViT-B/16 (fine-tuned) | 99.16% | 99.72% | 0.99 | 20 | [`vit_b16_baseline.ipynb`](notebooks/vit_b16_baseline.ipynb) |
| **Hybrid VGG16 + ViT (proposed)** | **99.16%** | 99.30% | 0.99 | **15** | [`hybrid_vgg16_vit.ipynb`](notebooks/hybrid_vgg16_vit.ipynb) |

**Per-class results, hybrid model**

| Class | Precision | Recall | F1 | Support |
|:--|:--:|:--:|:--:|:--:|
| Glioma | 0.99 | 0.99 | 0.99 | 162 |
| Meningioma | 0.98 | 0.98 | 0.98 | 178 |
| No tumour | 1.00 | 1.00 | 1.00 | 200 |
| Pituitary | 0.99 | 0.99 | 0.99 | 176 |

The 6 misclassifications are 2 glioma → meningioma, 2 meningioma → glioma, 1 meningioma → pituitary and 1 pituitary → meningioma.

**Ablation (reported in the paper):** removing either branch lowers test accuracy, with the VGG16 branch alone reaching 99.02% and the ViT branch alone 98.60%, compared with 99.16% for the full hybrid. The ablation runs are described in the paper and are not included as notebooks in this repository.

<p align="center">
  <img src="assets/hybrid_confusion_matrix.png" width="45%" alt="Confusion matrix of the hybrid model on the test set"/>
</p>
<p align="center">
  <img src="assets/hybrid_training_curves.png" width="90%" alt="Training and validation loss and accuracy of the hybrid model"/>
</p>

## Explainability (Grad-CAM)

Grad-CAM heatmaps from the last convolutional layer of the hybrid model's VGG16 branch, one example per class:

<p align="center">
  <img src="assets/hybrid_gradcam.png" width="70%" alt="Grad-CAM heatmaps of the hybrid model, one MRI per class"/>
</p>

## Method

```text
                 ┌────────────────────────────────┐
  MRI scan ────► │ VGG16 conv blocks → avg pool   │ ──► 512 → 256 ─┐
  (224×224)  │   └────────────────────────────────┘                │
             │   ┌────────────────────────────────┐                ├─► concat (512) ─► BN → ReLU → Dropout(0.4) → Linear ─► 4 classes
             └─► │ ViT-B/16 → [CLS] token         │ ──► 768 → 256 ─┘
                 └────────────────────────────────┘
```

- **VGG16 branch:** ImageNet-pretrained; conv blocks 1–4 frozen, block 5 fine-tuned. Captures local texture and edge features.
- **ViT-B/16 branch:** `vit_base_patch16_224` from timm, ImageNet-pretrained and fine-tuned. Self-attention captures global context across the scan.
- **Fusion:** each branch is projected to 256 dimensions and the two are concatenated into a 512-dimensional joint embedding for classification.

### Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (M. Nickparvar, Kaggle): 7,153 images across 4 classes (glioma 1,621 · meningioma 1,775 · pituitary 1,757 · no tumour 2,000). The images are split with `StratifiedShuffleSplit` (seed 42) into **80 / 10 / 10**: 5,722 training, 715 validation and 716 test images, identical for all three models.

### Training setup

| Setting | Value |
|:--|:--|
| Input size | 224 × 224, ImageNet normalisation |
| Batch size | 16 |
| Optimiser | AdamW, learning rate 1e-4 |
| Scheduler | Cosine annealing (η_min = 1e-6) |
| Loss | Cross-entropy with label smoothing 0.1 |
| Augmentation | Horizontal flip, ±10° rotation, light colour jitter |
| Model selection | Best validation accuracy |
| Hardware | Google Colab, NVIDIA T4 GPU |

## Repository structure

```text
├── notebooks/
│   ├── hybrid_vgg16_vit.ipynb     # proposed hybrid model
│   ├── vgg16_baseline.ipynb       # VGG16 baseline
│   └── vit_b16_baseline.ipynb     # ViT-B/16 baseline
├── assets/                        # figures used in this README
├── paper/
│   └── ICCIS2026_paper.pdf        # conference paper
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting started

The notebooks were developed and run on Google Colab.

1. Open a notebook in [Google Colab](https://colab.research.google.com/) and select a GPU runtime.
2. Download the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) from Kaggle and upload the zip to your Google Drive.
3. Update the dataset path in the configuration cell to point to your zip.
4. Run all cells: training, test evaluation, confusion matrix and Grad-CAM figures.

To run locally instead, install the dependencies with `pip install -r requirements.txt`.

## Limitations

- Results come from a single stratified split and a single seed, on one public dataset; they have not been validated on external or clinical data.
- This is a research project and is **not intended for clinical diagnosis**.

## Authors

**Neha PM, Navyashree J, Ravi Gorripati**: Department of CSE (AI & ML), PES University, Bengaluru.

Maintained by **Navyashree J** · [GitHub](https://github.com/Navyashree04) · [LinkedIn](https://linkedin.com/in/navyashreej1)

## License

This project is licensed under the [MIT License](LICENSE).
