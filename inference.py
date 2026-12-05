import os
import time
import json
import requests
import numpy as np
import torch
import torch.nn.functional as F

from model import CNNTransformer


# ============================================================
# NEUROBOT PROTOTYPE DEMO
# EEG -> CNN-Transformer -> n8n Agent -> Robot command
# ============================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(PROJECT_DIR, "models", "best_model.pth")
X_TEST_PATH = os.path.join(PROJECT_DIR, "processed_data", "X_test.npy")
Y_TEST_PATH = os.path.join(PROJECT_DIR, "processed_data", "y_test.npy")
ROBOT_COMMAND_PATH = os.path.join(PROJECT_DIR, "robot_command.json")

# Published n8n production webhook.
# For test mode, use:
# http://localhost:5678/webhook-test/neurobot-decision

N8N_URL = "http://localhost:5678/webhook/neurobot-decision"

CLASS_NAMES = {
    0: "LEFT",
    1: "RIGHT",
    2: "REST",
}

SAMPLES_PER_CLASS = 2
WAIT_BETWEEN_COMMANDS = 3.0
BATCH_SIZE = 64
REQUEST_TIMEOUT = 120

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():

    print("\nLoading trained CNN-Transformer model...")

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Model checkpoint not found:\n{MODEL_PATH}"
        )

    model = CNNTransformer(
        num_classes=3,
        d_model=128,
        num_heads=8,
        num_layers=2
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    # Support different checkpoint formats.

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise TypeError(
            "Checkpoint does not contain a valid state_dict."
        )

    # Handle DataParallel checkpoints.

    if state_dict and all(
        key.startswith("module.") for key in state_dict.keys()
    ):
        state_dict = {
            key.replace("module.", "", 1): value
            for key, value in state_dict.items()
        }

    # Load trained weights.

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model = model.to(DEVICE)

    model.eval()

    print("✓ Trained model loaded successfully.")
    print(f"✓ Device: {DEVICE}")

    return model


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():

    print("\nLoading held-out test dataset...")

    if not os.path.isfile(X_TEST_PATH):
        raise FileNotFoundError(
            f"Test features not found:\n{X_TEST_PATH}"
        )

    if not os.path.isfile(Y_TEST_PATH):
        raise FileNotFoundError(
            f"Test labels not found:\n{Y_TEST_PATH}"
        )

    X_test = np.load(X_TEST_PATH)
    y_test = np.load(Y_TEST_PATH)

    if X_test.ndim != 3 or X_test.shape[1:] != (64, 320):
        raise ValueError(
            "Unexpected X_test shape. "
            f"Expected (N, 64, 320), received {X_test.shape}"
        )

    if len(X_test) != len(y_test):
        raise ValueError(
            "Feature and label counts do not match."
        )

    if not np.isfinite(X_test).all():
        raise ValueError(
            "Test dataset contains NaN or infinite values."
        )

    print(f"✓ Test EEG windows: {X_test.shape}")
    print(f"✓ Test labels: {y_test.shape}")

    return X_test, y_test


# ============================================================
# RUN LOCAL MODEL INFERENCE
# ============================================================

def get_predictions(model, X_test):

    """
    Run the trained model over the held-out test dataset.

    EEG windows remain local.
    Only selected predictions and confidence values
    are sent to n8n.
    """

    print("\nRunning local model inference...")

    print(
        "The test EEG windows remain local; "
        "only demo predictions go to n8n."
    )

    predictions = []
    confidences = []

    with torch.inference_mode():

        for start in range(0, len(X_test), BATCH_SIZE):

            end = min(
                start + BATCH_SIZE,
                len(X_test)
            )

            batch = torch.as_tensor(
                X_test[start:end],
                dtype=torch.float32,
                device=DEVICE
            )

            logits = model(batch)

            probabilities = F.softmax(
                logits,
                dim=1
            )

            confidence, prediction = torch.max(
                probabilities,
                dim=1
            )

            predictions.extend(
                prediction.cpu().numpy().tolist()
            )

            confidences.extend(
                confidence.cpu().numpy().tolist()
            )

            print(
                f"\rProcessed {end}/{len(X_test)} test windows",
                end="",
                flush=True
            )

    print("\n✓ Local inference completed.")

    return (
        np.asarray(predictions),
        np.asarray(confidences)
    )


# ============================================================
# SELECT DEMO SAMPLES
# ============================================================

def choose_demo_samples(
    y_test,
    predictions,
    confidences
):

    """
    Select genuine held-out test samples.

    Correctly classified examples are preferred.
    If there are insufficient correct examples,
    remaining samples are selected and their actual
    predictions are displayed honestly.
    """

    print(
        "\nSelecting illustrative held-out test samples..."
    )

    selected_by_class = {}

    for class_id in (0, 1, 2):

        class_indices = np.where(
            y_test == class_id
        )[0]

        if len(class_indices) == 0:
            raise RuntimeError(
                f"No test samples found for "
                f"{CLASS_NAMES[class_id]}."
            )

        correct_indices = class_indices[
            predictions[class_indices] == class_id
        ]

        correct_sorted = correct_indices[
            np.argsort(
                confidences[correct_indices]
            )[::-1]
        ]

        chosen = correct_sorted[
            :SAMPLES_PER_CLASS
        ].tolist()

        # Fill remaining positions if necessary.

        if len(chosen) < SAMPLES_PER_CLASS:

            remaining = [
                int(index)
                for index in class_indices
                if int(index) not in chosen
            ]

            remaining_sorted = sorted(
                remaining,
                key=lambda index: float(confidences[index]),
                reverse=True
            )

            needed = SAMPLES_PER_CLASS - len(chosen)

            chosen.extend(
                remaining_sorted[:needed]
            )

        selected_by_class[class_id] = chosen

        correct_count = sum(
            int(predictions[index]) == class_id
            for index in chosen
        )

        print(
            f"✓ {CLASS_NAMES[class_id]}: "
            f"selected {len(chosen)} samples, "
            f"{correct_count} correctly classified"
        )

    # LEFT -> RIGHT -> REST sequence.

    demo_sequence = []

    max_count = max(
        len(items)
        for items in selected_by_class.values()
    )

    for position in range(max_count):

        for class_id in (0, 1, 2):

            if position < len(selected_by_class[class_id]):

                demo_sequence.append(
                    selected_by_class[class_id][position]
                )

    return demo_sequence


# ============================================================
# SEND PREDICTION TO n8n
# ============================================================

def send_to_n8n(
    prediction,
    confidence,
    previous_prediction,
    previous_confidence
):

    """Send model prediction to the n8n decision workflow."""

    payload = {

        "prediction": prediction,

        "confidence": float(confidence),

        "previous_prediction": previous_prediction,

        "previous_confidence": (
            float(previous_confidence)
            if previous_confidence is not None
            else None
        ),

        "timestamp": str(
            np.datetime64("now")
        ),
    }

    print("\nSending prediction to n8n Agent...")

    print(f"Webhook: {N8N_URL}")

    try:

        response = requests.post(
            N8N_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )

        print(
            f"HTTP Status: {response.status_code}"
        )

        response.raise_for_status()

    except requests.exceptions.Timeout as error:

        raise RuntimeError(
            "n8n webhook timed out. "
            "Check that n8n is running."
        ) from error

    except requests.exceptions.ConnectionError as error:

        raise RuntimeError(
            "Could not connect to n8n at localhost:5678. "
            "Start n8n and activate the workflow."
        ) from error

    except requests.exceptions.HTTPError as error:

        raise RuntimeError(
            f"n8n returned HTTP {response.status_code}: "
            f"{response.text}"
        ) from error

    if not response.text.strip():

        raise RuntimeError(
            "n8n received the request but returned an empty response. "
            "Configure the workflow's Respond to Webhook node "
            "to return JSON containing decision and command."
        )

    try:

        result = response.json()

    except ValueError as error:

        raise RuntimeError(
            f"n8n response is not valid JSON: {response.text}"
        ) from error

    # Handle array responses.

    if isinstance(result, list) and result:

        result = result[0]

    # Handle wrapped responses.

    if (
        isinstance(result, dict)
        and isinstance(result.get("body"), dict)
    ):

        result = result["body"]

    if not isinstance(result, dict):

        raise RuntimeError(
            f"Unexpected n8n response format: {result!r}"
        )

    if (
        "decision" not in result
        or "command" not in result
    ):

        raise RuntimeError(
            "n8n response must contain decision and command. "
            f"Received: {result}"
        )

    return result


# ============================================================
# SAVE ROBOT COMMAND
# ============================================================

def save_robot_command(
    result,
    prediction,
    confidence
):

    """Save the final n8n decision for the robot simulator."""

    command_data = {

        "prediction": result.get(
            "prediction",
            prediction
        ),

        "confidence": float(
            result.get(
                "confidence",
                confidence
            )
        ),

        "decision": result["decision"],

        "command": result["command"],

        "reason": result.get(
            "reason",
            ""
        ),

        "timestamp": time.time(),
    }

    with open(
        ROBOT_COMMAND_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            command_data,
            file,
            indent=2
        )

    return command_data


# ============================================================
# DISPLAY RESULT
# ============================================================

def print_result(
    demo_number,
    total,
    actual_label,
    prediction,
    confidence,
    result
):

    decision = result.get(
        "decision",
        "UNKNOWN"
    )

    command = result.get(
        "command",
        "UNKNOWN"
    )

    reason = result.get(
        "reason",
        ""
    )

    print("\n")

    print("=" * 60)

    print(
        f"DEMO {demo_number} / {total}"
    )

    print("=" * 60)

    print(
        f"Actual EEG Label : {actual_label}"
    )

    print(
        f"Model Prediction : {prediction}"
    )

    print(
        f"Confidence       : {confidence:.4f}"
    )

    print(
        f"AI Decision      : {decision}"
    )

    print(
        f"Robot Command    : {command}"
    )

    if reason:

        print(
            f"Reason           : {reason}"
        )

    if command == "MOVE_LEFT":

        print(
            "\nROBOT -> MOVING LEFT"
        )

    elif command == "MOVE_RIGHT":

        print(
            "\nROBOT -> MOVING RIGHT"
        )

    else:

        print(
            "\nROBOT -> WAITING / STATIONARY"
        )

    print("=" * 60)


# ============================================================
# MAIN DEMO
# ============================================================

def run_demo():

    print("\n" + "=" * 60)

    print(
        "              NEUROBOT PROTOTYPE DEMO"
    )

    print("=" * 60)

    print(
        "EEG -> CNN -> Transformer -> "
        "n8n Agent -> Robot"
    )

    print("=" * 60)

    # Load trained model.

    model = load_model()

    # Load held-out test dataset.

    X_test, y_test = load_test_data()

    # Run local predictions.

    predictions, confidences = get_predictions(
        model,
        X_test
    )

    # Select demonstration samples.

    demo_indices = choose_demo_samples(
        y_test,
        predictions,
        confidences
    )

    print("\nIllustrative demo sequence:")

    for number, sample_index in enumerate(
        demo_indices,
        start=1
    ):

        prediction = CLASS_NAMES[
            int(predictions[sample_index])
        ]

        actual_label = CLASS_NAMES[
            int(y_test[sample_index])
        ]

        confidence = float(
            confidences[sample_index]
        )

        print(
            f"{number}. Test sample {sample_index}: "
            f"actual={actual_label}, "
            f"predicted={prediction}, "
            f"confidence={confidence:.2%}"
        )

    input(
        "\nPress ENTER to start the NeuroBot demo..."
    )

    previous_prediction = None

    previous_confidence = None

    total = len(demo_indices)

    # Process demo sequence.

    for demo_number, sample_index in enumerate(
        demo_indices,
        start=1
    ):

        prediction_id = int(
            predictions[sample_index]
        )

        prediction = CLASS_NAMES[
            prediction_id
        ]

        actual_label = CLASS_NAMES[
            int(y_test[sample_index])
        ]

        confidence = float(
            confidences[sample_index]
        )

        print("\n" + "-" * 60)

        print(
            f"Processing held-out test sample {sample_index}..."
        )

        print("-" * 60)

        # Send prediction to n8n.

        result = send_to_n8n(
            prediction=prediction,
            confidence=confidence,
            previous_prediction=previous_prediction,
            previous_confidence=previous_confidence
        )

        # Save robot command.

        command_data = save_robot_command(
            result=result,
            prediction=prediction,
            confidence=confidence
        )

        # Display output.

        print_result(
            demo_number=demo_number,
            total=total,
            actual_label=actual_label,
            prediction=prediction,
            confidence=confidence,
            result=command_data
        )

        # Update previous prediction.

        previous_prediction = prediction

        previous_confidence = confidence

        # Wait before next command.

        if demo_number < total:

            print(
                f"\nWaiting {WAIT_BETWEEN_COMMANDS:.1f} seconds "
                "before the next command..."
            )

            time.sleep(
                WAIT_BETWEEN_COMMANDS
            )

    # Demo completed.

    print("\n" + "=" * 60)

    print(
        "             DEMO COMPLETED"
    )

    print("=" * 60)

    print(
        "✓ LEFT / RIGHT / REST samples processed"
    )

    print(
        "✓ n8n Agent decisions received"
    )

    print(
        "✓ Robot command file updated"
    )

    print(
        f"✓ Command file: {ROBOT_COMMAND_PATH}"
    )

    print("=" * 60)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        run_demo()

    except KeyboardInterrupt:

        print(
            "\n\nDemo stopped by user."
        )

    except Exception as error:

        print("\n\n✗ ERROR:")

        print(
            f"{type(error).__name__}: {error}"
        )

        raise
