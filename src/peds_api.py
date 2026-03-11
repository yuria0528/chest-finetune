import io
import os
from datetime import datetime

from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image

import torch

from dataset import get_transforms
from model import PneumoniaClassifier


# ===== Config (can be overridden by environment variables) =====
CKPT_PATH = os.environ.get("CKPT_PATH", "checkpoints/best_model.pth")
THRESHOLD_DEFAULT = float(os.environ.get("THRESHOLD", "0.7"))
DEVICE = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
PORT = int(os.environ.get("PORT", "5001"))
IMG_SIZE = int(os.environ.get("IMG_SIZE", "224"))


app = Flask(__name__)
CORS(app)

device = torch.device(DEVICE)
model = None
val_tf = None


def load_model():
    global model, val_tf
    _, val_tf = get_transforms(IMG_SIZE)

    model = PneumoniaClassifier().to(device)
    state = torch.load(CKPT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()


def _read_image_from_request() -> Image.Image:
    """
    Support:
    - multipart/form-data: field name 'file'
    - JSON: {"image": "data:image/png;base64,...."} or {"image": "<base64>"}
    """
    # 1) multipart/form-data
    if "file" in request.files:
        f = request.files["file"]
        b = f.read()
        if not b:
            raise ValueError("empty uploaded file")
        return Image.open(io.BytesIO(b)).convert("RGB")

    # 2) JSON base64
    if request.is_json:
        data = request.get_json(silent=True) or {}
        img_data = data.get("image", "")
        if not img_data:
            raise ValueError("missing json field 'image'")
        import base64

        if img_data.startswith("data:image"):
            img_data = img_data.split(",", 1)[1]
        b = base64.b64decode(img_data)
        return Image.open(io.BytesIO(b)).convert("RGB")

    raise ValueError("no image found (use form-data 'file' or json {'image': base64})")


@torch.no_grad()
def predict_one(img: Image.Image, threshold: float):
    x = val_tf(img).unsqueeze(0).to(device)  # [1,3,H,W]
    logits = model(x).squeeze(1)  # [1]
    prob = torch.sigmoid(logits)[0].item()
    pred = 1 if prob > threshold else 0
    return prob, pred


@app.get("/")
def home():
    return jsonify({
        "service": "Peds Pneumonia Classifier API",
        "model": "DenseNet121 finetune (binary)",
        "endpoints": {
            "health": "GET /api/health",
            "predict": "POST /api/predict  (multipart file=... or json image=base64)",
        },
        "timestamp": datetime.now().isoformat(),
    })


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "ckpt_path": CKPT_PATH,
        "threshold_default": THRESHOLD_DEFAULT,
        "img_size": IMG_SIZE,
        "timestamp": datetime.now().isoformat(),
    })


@app.post("/api/predict")
def api_predict():
    start = datetime.now()
    try:
        threshold = request.form.get("threshold", None)
        if threshold is None and request.is_json:
            threshold = (request.get_json(silent=True) or {}).get("threshold", None)
        threshold = float(threshold) if threshold is not None else THRESHOLD_DEFAULT

        img = _read_image_from_request()
        prob, pred = predict_one(img, threshold)

        out = {
            "success": True,
            "prob_pneumonia": prob,
            "pred": pred,  # 0 normal, 1 pneumonia
            "pred_label": "PNEUMONIA" if pred == 1 else "NORMAL",
            "threshold": threshold,
            "processing_time_seconds": round((datetime.now() - start).total_seconds(), 4),
            "timestamp": datetime.now().isoformat(),
        }
        return jsonify(out)
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "timestamp": datetime.now().isoformat(),
        }), 400


if __name__ == "__main__":
    load_model()
    # NOTE: your environment needs this workaround before running python:
    #   set KMP_DUPLICATE_LIB_OK=TRUE
    app.run(host="0.0.0.0", port=PORT, debug=True)