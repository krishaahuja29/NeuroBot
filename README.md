# NeuroBot: EEG-Based Brain-Controlled Intelligent Robot System

## About the Project
NeuroBot is an EEG-based Brain-Computer Interface (BCI) prototype that recognizes intended movement from brain signals and converts predictions into control commands.

It classifies EEG signals into three classes:
- LEFT
- RIGHT
- REST

The project uses Motor Imagery and Motor Execution EEG data.

## System Architecture
EEG Dataset → Preprocessing → CNN-Transformer → Movement Classification → n8n Decision Layer → Robot Commands → Robot Simulator

## Technology Stack
- Python, PyTorch, MNE
- NumPy, Pandas, SciPy, Scikit-learn
- React, Vite, JavaScript, CSS
- n8n

## Model Performance

| Metric | Result |
|---|---:|
| Test Accuracy | 60.64% |
| Test Macro F1-score | 57.37% |

## Dataset
- 36,908 EEG windows
- 64 EEG channels
- 320 time samples per window
- 103 subjects

## Repository Structure
- `frontend/` – React frontend
- `models/` – Trained model
- `NeuroBot_Dataset/` – EEG dataset
- `dataset.py` – Dataset handling
- `model.py` – CNN-Transformer architecture
- `preprocess.py` – EEG preprocessing
- `split_dataset.py` – Dataset splitting
- `train.py` – Model training
- `evaluate.py` – Model evaluation
- `inference.py` – EEG prediction
- `prediction_server.py` – Prediction server
- `robot_simulator.py` – Robot simulation

## Setup

Install Python dependencies:
`pip install -r requirements.txt`

Install frontend dependencies:
`cd frontend`
`npm install`
`npm run dev`

## Current Scope
The current prototype demonstrates EEG-based movement classification and simulated robot control.
