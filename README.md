# 🦴 Automated-Radio-Morphometric-Analysis-for-Early-Detection-of-Osteoporosis-Using-AI

## Project Title
**AI-Driven Early Detection of Osteoporosis from Panoramic Dental Radiographs**

## 🌟 Overview
This project presents a novel methodology for the reliable, early detection of osteoporosis (classified as C1: Healthy or C3: Osteoporotic) using readily available panoramic dental X-ray images. We developed a **Dual-Branch Hybrid Ensemble** model, fusing the complementary feature extraction capabilities of the Vision Transformer (DeiT) and Convolutional Neural Network (ResNet-50) architectures. The system specifically analyzes annotated features from the Left and Right mandibular regions to achieve objective and robust diagnostic accuracy on a challenging, limited-size dataset.

## 🎯 Key Contributions

* **Novel Architecture:** Implemented a **Dual-Branch DeiT-CNN Ensemble** using Soft Voting to combine global context (DeiT) and local detail (ResNet-50).
* **Anatomical Focus:** Utilized custom preprocessing to extract and analyze only the clinically relevant **Left and Right mandibular crops** ($128 \times 128$ pixels), minimizing noise.
* **Robust Regularization:** Successfully overcame severe overfitting on small data by employing **Parameter Freezing** on both backbones and utilizing **Weighted Cross-Entropy Loss** to correct class bias (resolving initial Test F1 score of 0.00).
* **High Performance:** Achieved a final **Test Accuracy of 92.11\%** and a highly reliable **Test F1 Score of 0.9032**, establishing a strong benchmark for CAD tools in dental radiology.

## ⚙️ Methodology and System Design

The system is split into sequential modules:

1.  **Input Pipeline:** The custom `MandibularAnnotationDataset` reads raw radiographs and a JSON annotation file to extract and normalize the dual Left/Right mandibular crops.
2.  **Parallel Feature Extraction:**
    * **DeiT Branch:** Frozen DeiT-Small backbone extracts **global features** (CLS Token, 384D).
    * **ResNet Branch:** Frozen ResNet-50 backbone extracts **local features** (GAP, 2048D).
3.  **Feature Fusion:** Left and Right features are concatenated ($[\mathbf{f}_L, \mathbf{f}_R]$) and fed into separate, trained MLP classification heads.
4.  **Ensemble Prediction:** The final diagnosis is determined by **Soft Voting** (averaging the output probabilities) from the DeiT and ResNet classifiers.

<img width="742" height="562" alt="arch4 drawio" src="https://github.com/user-attachments/assets/0b98dadd-8b58-43e6-ab00-1256997d82aa" />


## Training
1. Define the MandibularAnnotationDataset using your local paths.
2. Initialize the DualBranchDeiT and DualBranchResNet models.
3. Run the train_single_model function for both branches sequentially.
4. Run the ensemble_evaluate function to compute the final combined performance.

## 📊 Results Summary

**Test Accuracy** - 92.11% - Overall correct classification rate on unseen data.

**F1 Score**      - 0.9032 - Strong balance between precision and recall; successfully detects the minority Osteoporotic class.

**AUROC**         - 0.9565 - Excellent discriminative power and reliability.

## 🚀 Setup and Installation

### Data Structure
This project uses the OSLE-Dataset. Ensure your data path is set correctly:

* `/OSLE-Dataset-main/`
    * `└── OP_Rolling_Ball_Imgs/`
        * `├── C1/` (Healthy Images)
        * `├── C3/` (Osteoporotic Images)
        * `└── annotation.json` (Bounding box coordinates)

### Prerequisites

* Python 3.8+
* NVIDIA GPU (Recommended for training)
* Required libraries: PyTorch, `torchvision`, `transformers`, `torchmetrics`, `tqdm`.

```bash
pip install torch torchvision torchaudio
pip install transformers torchmetrics
```

### Demo Video Link

[Click here to watch the demo video](https://drive.google.com/file/d/1Nwzjt-ICkxpTVpnQnIYQQ_jf4BhuRM9s/view?usp=drive_link)
