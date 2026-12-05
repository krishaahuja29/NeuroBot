# NeuroBot – Complete Setup Guide

## 1. Project Overview

NeuroBot is an EEG-based Brain-Computer Interface (BCI) prototype that recognizes intended movement using EEG signals.

The system classifies EEG signals into three categories:

- LEFT
- RIGHT
- REST

A CNNTransformer model performs EEG classification, while an n8n-based AI decision layer evaluates predictions and generates movement commands.

## 2. Technology Stack

- Python
- MNE
- NumPy
- Pandas
- SciPy
- PyTorch
- CNNTransformer
- React
- Vite
- Node.js
- n8n
- Groq AI

## 3. Prerequisites

Install the following software:

1. Git
2. Git LFS
3. Python
4. Node.js and npm
5. Access to an n8n instance
6. Groq API credentials

Verify the installations:

```powershell
git --version
git lfs version
python --version
node --version
npm --version
```

## 4. Clone the Repository

Initialize Git LFS:

```powershell
git lfs install
```

Clone the repository:

```powershell
git clone https://github.com/krishaahuja29/NeuroBot.git
cd NeuroBot
```

Download the EEG dataset:

```powershell
git lfs pull
```

The dataset is stored in:

```text
NeuroBot_Dataset/
    Motor_Execution/
    Motor_Imagery/
```

Git LFS is required to download the actual dataset files.

## 5. Python Environment Setup

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Upgrade pip and install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. EEG Data Preprocessing

Run:

```powershell
python preprocess.py
```

The preprocessing pipeline performs:

- Loading EEG recordings using MNE.
- Filtering signals between 8 Hz and 30 Hz.
- Channel-wise normalization.
- Dividing EEG signals into non-overlapping 2-second windows.
- Assigning LEFT, RIGHT and REST labels.
- Recording subject and modality information.

Each EEG window contains:

- 64 EEG channels
- 320 samples
- 2 seconds of data

Processed files are saved in:

```text
processed_data/
    X.npy
    y.npy
    subjects.npy
    modalities.npy
```

## 7. Subject-Wise Dataset Splitting

Run:

```powershell
python split_dataset.py
```

The dataset is divided into training, validation and testing sets using subject-wise splitting.

Generated files include:

```text
processed_data/
    X_train.npy
    y_train.npy
    X_val.npy
    y_val.npy
    X_test.npy
    y_test.npy
```

Additional subject and modality split files are also generated.

Subject-wise splitting prevents the same subject from appearing in multiple dataset partitions.

## 8. Using the Existing Trained Model

The repository includes the trained model:

```text
models/best_model.pth
```

If you want to use the existing trained model, you do not need to train it again.

You must still run preprocessing and dataset splitting to generate:

```text
processed_data/X_test.npy
```

## 9. Optional: Train the Model

To train the CNNTransformer model from scratch:

```powershell
python train.py
```

Training configuration:

- Batch size: 32
- Maximum epochs: 50
- Learning rate: 0.0001
- AdamW optimizer
- Cross-entropy loss
- Balanced sampling
- Early stopping

The best model checkpoint is saved as:

```text
models/best_model.pth
```

IMPORTANT: Training may overwrite the existing model checkpoint. Back up the existing model if you want to preserve it.

## 10. Start the Python Prediction Server

Ensure these files exist:

```text
models/best_model.pth
processed_data/X_test.npy
```

Activate the virtual environment and run:

```powershell
python prediction_server.py
```

The server runs at:

```text
http://localhost:8000
```

Available endpoints:

Health check:

```text
http://localhost:8000/health
```

Prediction:

```text
http://localhost:8000/predict
```

The prediction endpoint returns:

- Predicted class
- Confidence
- Class probabilities
- Sample index
- Prediction source

Keep this terminal running.

## 11. Start the React Frontend

Open another terminal in the project folder.

Navigate to the frontend:

```powershell
cd frontend
```

Install dependencies:

```powershell
npm install
```

Start the development server:

```powershell
npm run dev
```

Open the URL displayed by Vite, normally:

```text
http://localhost:5173
```

The frontend communicates with the Python prediction server at:

```text
http://localhost:8000/predict
```

Keep both the Python server and frontend running.

## 12. n8n Agentic AI Setup

The repository contains:

```text
n8n/
    README.md
    workflows/
        neurobot_workflow.json
    agent/
        neurobot_agent_instructions.md
    skills/
        neurobot_movement_decision.md
```

### Import the workflow

1. Open your n8n instance.
2. Import `n8n/workflows/neurobot_workflow.json`.
3. Configure the NeuroBot Decision Agent.
4. Refer to `n8n/agent/neurobot_agent_instructions.md` for the agent instructions.
5. Configure your own AI provider and Groq credentials.
6. Verify that the imported workflow references the correct agent.
7. Activate the workflow.

IMPORTANT:

The exported workflow references a separately configured agent.

Importing the workflow JSON does not automatically recreate the agent, its model configuration or credentials.

Each team member must configure these in their own n8n environment.

### Movement Decision Rules

The agent evaluates the predicted movement and confidence.

- LEFT with confidence >= 0.85: ACT / MOVE_LEFT
- RIGHT with confidence >= 0.85: ACT / MOVE_RIGHT
- REST: WAIT / NONE
- Confidence below 0.85: WAIT / NONE
- Invalid input: WAIT / NONE
- Conflicting consecutive predictions require additional confidence before accepting a change.

The agent returns a JSON response containing:

- prediction
- decision
- command
- reason

Refer to the agent instructions for the complete decision and safety rules.

## 13. Complete System Architecture

```text
EEG Dataset
     |
     v
Preprocessing
     |
     v
Subject-Wise Splitting
     |
     v
CNNTransformer Model
     |
     v
LEFT / RIGHT / REST
     |
     v
Python Prediction Server
     |
     v
React Frontend
     |
     v
n8n Webhook
     |
     v
NeuroBot Decision Agent
     |
     v
ACT / WAIT
     |
     v
Movement Command
```

The physical robotic hardware extension is future work. The current prototype demonstrates EEG classification and software-based decision-making.

## 14. Troubleshooting

### Dataset files are not downloaded

Run:

```powershell
git lfs install
git lfs pull
```

### Missing Python modules

Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

### Model file not found

Check that:

```text
models/best_model.pth
```

exists.

### Test data not found

Run:

```powershell
python preprocess.py
python split_dataset.py
```

Check that:

```text
processed_data/X_test.npy
```

exists.

### Frontend cannot connect to the prediction server

1. Ensure the Python server is running.
2. Check whether port 8000 is available.
3. Verify that the frontend is running on port 5173.
4. Open the health endpoint to check server status.

### n8n workflow does not execute

1. Check whether the workflow is active.
2. Verify webhook configuration.
3. Confirm the agent reference is valid.
4. Check AI provider credentials.
5. Verify the agent response format.

## 15. Important Notes

- The raw EEG dataset is managed using Git LFS.
- Processed EEG arrays are generated locally.
- The existing trained model is included in the repository.
- Training is optional when using the provided model.
- Each team member must configure their own n8n agent and AI credentials.
- Never upload API keys or private credentials to GitHub.

---

**NeuroBot – EEG-Based Brain-Controlled Intelligent Robot System**