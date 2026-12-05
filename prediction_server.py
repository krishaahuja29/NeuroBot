import os
import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
import torch.nn.functional as F

from model import CNNTransformer


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    PROJECT_DIR, "models", "best_model.pth"
)

DATA_PATH = os.path.join(
    PROJECT_DIR, "processed_data", "X_test.npy"
)

CLASS_NAMES = {
    0: "LEFT",
    1: "RIGHT",
    2: "REST"
}

HOST = "127.0.0.1"
PORT = 8000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# LOAD MODEL
# ==========================================

print("\nLoading NeuroBot CNNTransformer...")

model = CNNTransformer(
    num_classes=3,
    d_model=128,
    num_heads=8,
    num_layers=2
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(MODEL_PATH)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]

elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]

else:
    state_dict = checkpoint

if state_dict and all(
    key.startswith("module.") for key in state_dict
):
    state_dict = {
        key.replace("module.", "", 1): value
        for key, value in state_dict.items()
    }

model.load_state_dict(state_dict, strict=True)

model.to(DEVICE)
model.eval()

print("Model loaded successfully.")
print("Device:", DEVICE)


# ==========================================
# LOAD EEG DATA
# ==========================================

print("\nLoading EEG test samples...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(DATA_PATH)

X_test = np.load(DATA_PATH, mmap_mode="r")

if X_test.ndim != 3 or X_test.shape[1:] != (64, 320):
    raise ValueError(
        f"Unexpected EEG shape: {X_test.shape}"
    )

if len(X_test) == 0:
    raise ValueError("No EEG samples found.")

print("EEG samples:", X_test.shape)


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_eeg():

    sample_index = random.randrange(len(X_test))

    sample = np.array(
        X_test[sample_index],
        dtype=np.float32,
        copy=True
    )

    if not np.isfinite(sample).all():
        raise ValueError("EEG sample contains invalid values.")

    input_tensor = torch.from_numpy(
        sample
    ).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():

        logits = model(input_tensor)

        probabilities = F.softmax(logits, dim=1)

        confidence, predicted_class = torch.max(
            probabilities, dim=1
        )

    prediction = CLASS_NAMES[
        int(predicted_class.item())
    ]

    confidence_value = float(confidence.item())

    probability_values = {
        CLASS_NAMES[i]: round(
            float(probabilities[0, i].item()), 4
        )
        for i in range(3)
    }

    return {
        "prediction": prediction,
        "confidence": round(confidence_value, 4),
        "probabilities": probability_values,
        "sample_index": sample_index,
        "source": "CNNTransformer"
    }


# ==========================================
# HTTP SERVER
# ==========================================

class NeuroBotHandler(BaseHTTPRequestHandler):

    def send_json(self, status, data):

        response = json.dumps(data).encode("utf-8")

        self.send_response(status)

        self.send_header(
            "Content-Type", "application/json"
        )

        self.send_header(
            "Access-Control-Allow-Origin",
            "http://localhost:5173"
        )

        self.send_header(
            "Access-Control-Allow-Methods",
            "GET, OPTIONS"
        )

        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type"
        )

        self.send_header(
            "Content-Length", str(len(response))
        )

        self.end_headers()
        self.wfile.write(response)

    def do_OPTIONS(self):

        self.send_response(204)

        self.send_header(
            "Access-Control-Allow-Origin",
            "http://localhost:5173"
        )

        self.send_header(
            "Access-Control-Allow-Methods",
            "GET, OPTIONS"
        )

        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type"
        )

        self.end_headers()

    def do_GET(self):

        if self.path == "/health":

            self.send_json(200, {
                "status": "online",
                "model": "CNNTransformer"
            })

            return

        if self.path == "/predict":

            try:

                result = predict_eeg()

                print(
                    f"Prediction: {result['prediction']} | "
                    f"Confidence: {result['confidence']:.2%}"
                )

                self.send_json(200, result)

            except Exception as error:

                self.send_json(500, {
                    "error": str(error)
                })

            return

        self.send_json(404, {
            "error": "Endpoint not found"
        })

    def log_message(self, format, *args):
        print("[NeuroBot]", format % args)


# ==========================================
# START SERVER
# ==========================================

if __name__ == "__main__":

    server = ThreadingHTTPServer(
        (HOST, PORT),
        NeuroBotHandler
    )

    print("\n" + "=" * 45)
    print("       NEUROBOT PREDICTION SERVER")
    print("=" * 45)

    print(f"Server: http://localhost:{PORT}")
    print(f"Health: http://localhost:{PORT}/health")
    print(f"Predict: http://localhost:{PORT}/predict")

    print("\nWaiting for React requests...")
    print("Press Ctrl+C to stop.")

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        print("\nStopping NeuroBot server...")

    finally:
        server.server_close()