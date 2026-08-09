# Biomedical-Image-Classification
This project implements deep learning-based classification on the MedMNIST dataset collection — a standardized set of lightweight biomedical images spanning multiple modalities (X-ray, OCT, dermatoscopy, CT, ultrasound, and more). The goal is to train and evaluate classification models on 2D/3D medical images at various resolutions 
Dataset

This project uses the MedMNIST v2 / MedMNIST+ dataset collection, which includes:

12 datasets for 2D biomedical image classification
6 datasets for 3D biomedical image classification
~708K 2D images and ~10K 3D images in total
Tasks: binary/multi-class classification, multi-label classification, and ordinal regression

Dataset source: medmnist.com | Zenodo

Key Features
Diverse: Covers multiple modalities, dataset scales, and classification tasks.
Standardized: Pre-processed, uniform format with fixed train/val/test splits.
Lightweight: Small image sizes make it ideal for rapid experimentation.
Installation
bash
pip install medmnist

Or install the latest version from source:

bash
pip install --upgrade git+https://github.com/MedMNIST/MedMNIST.git
Requirements
Python >= 3.6
PyTorch
numpy, pandas, scikit-learn, Pillow
fire, scikit-image
Usage
Load a dataset
python
from medmnist import PathMNIST
train_dataset = PathMNIST(split="train", download=True)
Load a larger-resolution version
python
from medmnist import ChestMNIST
test_dataset = ChestMNIST(split="test", download=True, size=224)
Project Structure
├── data/               # Downloaded/cached MedMNIST datasets
├── models/             # Model architectures (CNN, transfer learning, etc.)
├── notebooks/          # Exploration and experimentation notebooks
├── train.py            # Training script
├── evaluate.py         # Evaluation script
├── requirements.txt    # Project dependencies
└── README.md
Methodology
Load and preprocess the chosen MedMNIST subset(s)
Build/train a classification model (CNN / transfer learning / attention-based, etc.)
Evaluate using standard metrics (Accuracy, AUC)
Compare results against MedMNIST baseline benchmarks
Results

Add your model's performance metrics (Accuracy, AUC, confusion matrix, etc.) here.

License and Citation

The MedMNIST dataset is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0), except DermaMNIST, which is licensed under CC BY-NC 4.0.
