# Quantum-Assisted Physics-Informed Neural Networks (QAPINNs) for CFD

Welcome to the **QAPINN Simulation Toolkit** for the BQP Challenge. This repository contains the source code, analysis modules, slide deck, and technical report for comparing Classical PINNs and hybrid Classical-Quantum PINNs on fluid dynamics and heat transfer equations.

---

## 🪐 Project Directory Tour

Here is what each file in the workspace does and how it fits into the project architecture:

* **`src/pdes.py`**: Contains the mathematical definitions and reference solvers for the governing equations:
  * **1D Heat Equation**: Linear thermal diffusion equation with a multi-frequency initial condition.
  * **1D Burgers' Equation**: Non-linear advection-diffusion equation that develops a sharp shock gradient.
* **`src/models.py`**: Definess the model architectures:
  * `ClassicalPINN`: A standard Multi-Layer Perceptron (MLP) in PyTorch.
  * `QAPINN`: A hybrid model containing a Variational Quantum Circuit (VQC) using PennyLane, supporting variable placements (input, hidden, or output), different encoding methods (Angle or IQP), and customizable CNOT entanglement styles.
* **`src/training.py`**: Implements the automatic differentiation wrapper and the `PINNTrainer` class which evaluates boundary, initial, and residual loss terms and runs the Adam optimization loop.
* **`src/analysis.py`**: Houses the scientific analysis utilities:
  * `analyze_spectral_bias`: Spatial Fast Fourier Transform (FFT) of solutions.
  * `evaluate_loss_landscape`: 2D random projection of the high-dimensional loss surface.
  * `analyze_barren_plateaus`: Variance analysis of VQC parameter gradients w.r.t qubit count and depth.
  * `analyze_feature_sensitivity`: Explainable AI (XAI) input-gradient sensitivity maps ($|du/dx|$ and $|du/dt|$).
* **`src/utils.py`**: Visual verification utilities for logging, plotting solutions, landscapes, and spectral curves.
* **`scripts/run_experiments.py`**: The central execution script that runs the entire program (EXP-1 through EXP-7) and saves plots.
* **`reproducibility.md`**: Guide for installing libraries and reproducing the experiments locally.
* **`summary.md`**: High-level summary of findings, design guidelines, and recommendations.
* **`report.md`**: The complete 5-15 page formal technical research paper.
* **`presentation.md`**: Project slide deck in Markdown format.

---

## 🚀 Execution & Deployment Guide

This project can be run in three different environments depending on your access to hardware and resources.

### Option A: Local Command Line (Recommended for Workspace)
If you want to run the full suite of experiments and generate all plots locally:
1. Open a terminal in the project directory.
2. Install dependencies:
   ```bash
   pip install torch pennylane matplotlib numpy scipy
   ```
3. Run the experimental suite:
   ```bash
   python scripts/run_experiments.py
   ```
4. Find your generated plots in the newly created `./results/` folder.

---

### Option B: Google Colab / Kaggle (One-Click Cloud Setup)
If you do not want to install libraries locally or want to run on cloud CPU/GPU:
1. Go to [Google Colab](https://colab.research.google.com/).
2. Create a new notebook.
3. In the first code cell, install the required packages:
   ```python
   !pip install pennylane torch matplotlib numpy scipy
   ```
4. To upload and run the files, you can clone the repository or copy-paste the consolidated script. We have created a **Consolidated Jupyter Notebook** (`QAPINN_CFD_Notebook.ipynb`) containing all components in a single, runnable file.
5. Upload `QAPINN_CFD_Notebook.ipynb` to Colab and select **Runtime > Run All**.

---

### Option C: Jupyter Notebook Interface (Local Interactive)
If you want to run the code interactively, step-by-step:
1. Launch Jupyter Notebook or JupyterLab in your local environment:
   ```bash
   jupyter notebook
   ```
2. Open `QAPINN_CFD_Notebook.ipynb`.
3. Run each markdown and code block sequentially to watch the training curves, loss landscapes, and spectral bias comparisons update in real-time.

---

## 📊 Summary of What to Upload for Submission

When submitting this project to your GitHub repository or BQP platform, make sure the following deliverables are included:

1. **Source Code**: The entire `src/` directory and `scripts/` directory.
2. **Interactive Jupyter Notebook**: `QAPINN_CFD_Notebook.ipynb` (provides immediate reproducibility).
3. **Research Deliverables**:
   * `report.md` (or compiled PDF) — Technical Report.
   * `presentation.md` (or exported PDF/HTML slides) — Presentation.
   * `summary.md` — Key Findings.
   * `reproducibility.md` — Detailed reproduction steps.
4. **Plots Folder**: The generated `results/` folder containing baseline comparison plots, barren plateau graphs, loss landscapes, and XAI maps.
