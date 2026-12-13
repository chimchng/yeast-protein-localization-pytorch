# 🧬 Yeast Protein Localization Prediction with PyTorch

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Status-Completed-2EA44F?style=for-the-badge" alt="Status" />
    <a href="https://colab.research.google.com/github/chimchng/yeast-protein-localization-pytorch/blob/main/yeast_protein_localization.ipynb">
    <img src="https://img.shields.io/badge/Colab-Open_in_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Open In Colab" />
  </a>

</p>



A modular **Multi-Layer Perceptron (MLP)** implementation in **PyTorch** designed to classify the cellular localization sites of *Saccharomyces cerevisiae* (yeast) proteins based on 8 biochemical sequence features from the public **UCI Machine Learning Repository** (`id=110`).

---

##  Dataset & Automated Fetching

No local `.csv` file is required to run this repository. The training pipeline (`src/train.py`) automatically fetches the original **Yeast Dataset (`id=110`)** directly from the public <a href="https://archive.ics.uci.edu/dataset/110/yeast">UCI Machine Learning Repository</a> via the official `ucimlrepo` Python package:

* **Samples:** 1,484 protein instances across 10 intracellular localization sites (`CYT`, `NUC`, `MIT`, `ME3`, `ME2`, `ME1`, `EXC`, `VAC`, `POX`, `ERL`).
* **Features:** 8 continuous biochemical attributes derived from amino acid sequences (`mcg`, `gvh`, `alm`, `mit`, `erl`, `pox`, `vac`, `nuc`).

---

##  Key Technical Highlights

*  **Zero Data Leakage:** Applies stratified train/test splitting (`80% / 20%`) *before* fitting `StandardScaler`, ensuring validation metrics reflect true out-of-sample generalization.
*  **Class Imbalance Handling:** Addresses severe class skewness (e.g., `CYT` and `NUC` vs. rare compartments) by combining **Inverse Class-Weighted Cross-Entropy Loss** with **Macro F1-Score** evaluation.
*  **Regularization Benchmarking:** Compares a baseline feedforward network against **Dropout (`p=0.3`)**, **L2 Weight Decay (`1e-3`)**, and **Class-Weighted** training strategies.
*  **Automated Diagnostics:** Automatically fetches the dataset, trains all four experimental setups, prints a comparative summary table, and exports high-resolution validation curves and confusion matrices.

---

## 📂 Project Structure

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
   git clone https://https://github.com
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

##  Academic Attribution & Dataset Source

* **Academic Context:** This project was independently re-engineered and expanded for portfolio purposes based on laboratory exercises and coursework from my university studies in Deep Learning and PyTorch.
* **Dataset Source:** Uses the public **Yeast Dataset** (`id=110`) hosted by the <a href="https://archive.ics.uci.edu/dataset/110/yeast">UCI Machine Learning Repository</a> (originally contributed by Kenta Nakai & Paul Horton).
