import os
import numpy as np
import torch
import requests
import tkinter as tk

from model import CNNTransformer
from robot_simulator import RobotSimulator


# ============================================================
# CONFIGURATION
# ============================================================

N8N_WEBHOOK_URL = "http://localhost:5678/webhook/neurobot-decision"

NUM_WINDOWS = 10

LABELS = {
    0: "LEFT",
    1: "RIGHT",
    2: "REST"
}

# Test data
X_TEST_PATH = "processed_data/X_test.npy"
Y_TEST_PATH = "processed_data/y_test.npy"

# Model
MODEL_PATH = "models/best_model.pth"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("        NEUROBOT MULTI-WINDOW DEMO")
print("=" * 60)

print("\nLoading test data...")

X_test = np.load(X_TEST_PATH)
y_test = np.load(Y_TEST_PATH)

print("Test data shape :", X_test.shape)
print("Labels shape    :", y_test.shape)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading CNN + Transformer model...")

device = torch.device("cpu")

model = CNNTransformer(
    num_classes=3,
    d_model=128,
    num_heads=8,
    num_layers=2
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print(
        f"Checkpoint loaded from epoch "
        f"{checkpoint.get('epoch', 'unknown')}"
    )

else:

    model.load_state_dict(checkpoint)

model.to(device)
model.eval()

print("Model loaded successfully.")


# ============================================================
# ROBOT SIMULATOR
# ============================================================

root = tk.Tk()

robot = RobotSimulator(root)


# ============================================================
# STATE
# ============================================================

current_window = 0

previous_prediction = None
previous_confidence = None


# ============================================================
# PROCESS ONE EEG WINDOW
# ============================================================

def process_next_window():

    global current_window
    global previous_prediction
    global previous_confidence

    # --------------------------------------------------------
    # Stop after NUM_WINDOWS
    # --------------------------------------------------------

    if current_window >= NUM_WINDOWS:

        print("\n" + "=" * 60)
        print("MULTI-WINDOW DEMO COMPLETE")
        print("=" * 60)

        robot.status_label.config(
            text="Robot Status: DEMO COMPLETE"
        )

        return

    # --------------------------------------------------------
    # Select EEG window
    # --------------------------------------------------------

    sample_index = current_window

    eeg_window = X_test[sample_index]

    actual_label = LABELS[int(y_test[sample_index])]

    # --------------------------------------------------------
    # Model prediction
    # --------------------------------------------------------

    input_tensor = torch.tensor(
        eeg_window,
        dtype=torch.float32
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        predicted_class = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = probabilities[
            0,
            predicted_class
        ].item()

    prediction = LABELS[predicted_class]

    # --------------------------------------------------------
    # Print EEG prediction
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print(
        f"EEG WINDOW {current_window + 1}/{NUM_WINDOWS}"
    )
    print("=" * 60)

    print(
        f"Sample index       : {sample_index}"
    )

    print(
        f"Actual label       : {actual_label}"
    )

    print(
        f"Prediction         : {prediction}"
    )

    print(
        f"Confidence         : {confidence:.4f}"
    )

    # --------------------------------------------------------
    # Send prediction to n8n
    # --------------------------------------------------------

    payload = {

        "prediction": prediction,

        "confidence": float(confidence),

        "previous_prediction":
            previous_prediction,

        "previous_confidence":
            previous_confidence,

        "timestamp":
            str(np.datetime64("now"))
    }

    print("\nSending prediction to n8n...")

    try:

        response = requests.post(
            N8N_WEBHOOK_URL,
            json=payload,
            timeout=30
        )

        print(
            "HTTP Status Code :",
            response.status_code
        )

        # ----------------------------------------------------
        # Read n8n response
        # ----------------------------------------------------

        if response.status_code == 200:

            result = response.json()

            decision = result.get(
                "decision",
                "WAIT"
            )

            command = result.get(
                "command",
                "NONE"
            )

            reason = result.get(
                "reason",
                ""
            )

            print("\n--- n8n DECISION ---")

            print(
                "Prediction :",
                result.get("prediction")
            )

            print(
                "Decision   :",
                decision
            )

            print(
                "Command    :",
                command
            )

            print(
                "Reason     :",
                reason
            )

            # ------------------------------------------------
            # Update robot simulator
            # ------------------------------------------------

            robot.execute_command(
                prediction=result.get(
                    "prediction",
                    prediction
                ),

                confidence=float(
                    confidence
                ),

                decision=decision,

                command=command
            )

            # ------------------------------------------------
            # Update previous state
            # ------------------------------------------------

            previous_prediction = prediction

            previous_confidence = confidence

        else:

            print(
                "\nERROR: n8n request failed."
            )

            print(
                response.text
            )

    except requests.exceptions.RequestException as e:

        print(
            "\nERROR connecting to n8n:"
        )

        print(e)

        robot.status_label.config(
            text="Robot Status: n8n ERROR"
        )

    except ValueError:

        print(
            "\nERROR: n8n returned invalid JSON."
        )

        print(
            response.text
        )

    # --------------------------------------------------------
    # Move to next EEG window
    # --------------------------------------------------------

    current_window += 1

    root.after(
        3000,
        process_next_window
    )


# ============================================================
# START DEMO
# ============================================================

print("\nStarting multi-window demo...")

print(
    f"Processing {NUM_WINDOWS} EEG windows."
)

root.after(
    1000,
    process_next_window
)

root.mainloop()