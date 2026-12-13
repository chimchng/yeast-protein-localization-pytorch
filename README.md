#  Yeast Protein Localization Prediction with PyTorch

![Python](https://shields.io)
![PyTorch](https://shields.io)
![scikit-learn](https://shields.io)
![Status](https://shields.io)

A modular **Multi-Layer Perceptron (MLP)** implementation in **PyTorch** designed to classify the cellular localization sites of *Saccharomyces cerevisiae* (yeast) proteins based on 8 biochemical sequence features from the public **UCI Machine Learning Repository** (`id=110`).

---

## 📊 Dataset & Automated Fetching

No local `.csv` file is required to run this repository. The training pipeline (`src/train.py`) automatically fetches the original **Yeast Dataset (`id=110`)** directly from the public [UCI Machine Learning Repository](https://uci.edu) via the official `ucimlrepo` Python package:

* **Samples:** 1,484 protein instances across 10 intracellular localization sites (`CYT`, `NUC`, `MIT`, `ME3`, `ME2`, `ME1`, `EXC`, `VAC`, `POX`, `ERL`).
* **Features:** 8 continuous biochemical attributes derived from amino acid sequences (`mcg`, `gvh`, `alm`, `mit`, `erl`, `pox`, `vac`, `nuc`).

---

##  Key Technical Highlights

*  **Zero Data Leakage:** Applies stratified train/test splitting (`80% / 20%`) *before* fitting `StandardScaler`, ensuring validation metrics reflect true out-of-sample generalization.
*  **Class Imbalance Handling:** Addresses severe class skewness (e.g., `CYT` and `NUC` vs. rare compartments) by combining **Inverse Class-Weighted Cross-Entropy Loss** with **Macro F1-Score** evaluation.
*  **Regularization Benchmarking:** Compares a baseline feedforward network against **Dropout (`p=0.3`)**, **L2 Weight Decay (`1e-3`)**, and **Class-Weighted** training strategies.
* 📊 **Automated Diagnostics:** Automatically fetches the dataset, trains all four experimental setups, prints a comparative summary table, and exports high-resolution validation curves and confusion matrices.

---

##  Project Structure

```text
yeast-protein-localization-pytorch/
├── src/
│   ├── model.py         # Modular PyTorch MLP architecture with configurable Dropout
│   └── train.py         # End-to-end data pipeline, training loop, evaluation & plots
├── requirements.txt     # Project dependencies
└── README.md            # Project documentation
```

---

##  Experimental Setup

| Experiment | Regularization / Strategy | Optimizer | Loss Function |
| :--- | :--- | :--- | :--- |
| **Baseline MLP** | None (`8 → 32 → 10`, ReLU) | Adam (`lr=0.01`) | Standard Cross-Entropy |
| **MLP + Dropout** | Dropout (`p = 0.3`) | Adam (`lr=0.01`) | Standard Cross-Entropy |
| **MLP + L2** | Weight Decay (`1e-3`) | Adam (`lr=0.01`) | Standard Cross-Entropy |
| **MLP + Class Weights** | Balanced Inverse Class Weights | Adam (`lr=0.01`) | Weighted Cross-Entropy |

---

##  Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd yeast-protein-localization-pytorch
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the training & evaluation pipeline:**
   ```bash
   python src/train.py
   ```
   > **Note:** Diagnostic charts (`validation_loss_comparison.png` and `confusion_matrix_best_model.png`) will be automatically saved inside the `outputs/` directory.

---

## 📝 Attribution & Context

Developed and structured as an independent portfolio project, building upon foundational coursework in neural network optimization, regularization, and multi-class tabular modeling with PyTorch.
