# app_with_ai_forward.py (no timestamps)
import os
import threading
from typing import Tuple, Optional

from flask import Flask, request, jsonify
from pymongo.mongo_client import MongoClient
from pymongo.errors import PyMongoError
import joblib
import numpy as np
import requests

# ---------------- Configuration (hardcoded here) ----------------
MONGO_URI = "mongodb+srv://halimadicahya24_db_user:wkekdine@cluster0.wvwiltq.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0"
DB_NAME = "water_monitor"
COLLECTION = "readings"

MODEL_PATH = "water_rf_classifier.joblib"

# Ubidots config
UBIDOTS_TOKEN = "BBUS-4tSQ1AeY8raSZfQOqerH1sz98Y7KaM"    # set empty string or None to disable forward
UBIDOTS_DEVICE = "puredrop_apps"
UBIDOTS_BASE = "https://industrial.api.ubidots.com/api/v1.6/devices"

# ---------------- Connect to MongoDB ----------------
client = None
col = None
if MONGO_URI:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=10000)
        client.admin.command("ping")
        db = client[DB_NAME]
        col = db[COLLECTION]
        # helpful indexes (no time-based index)
        col.create_index("device")
        col.create_index("forwarded_to_ubidots")
        print("MongoDB connected")
    except Exception as e:
        print("MongoDB connection error:", e)
else:
    print("MONGO_URI not provided; Mongo disabled")

# ---------------- Load ML model (joblib) ----------------
model = None
model_has_proba = False
if os.path.exists(MODEL_PATH):
    try:
        model = joblib.load(MODEL_PATH)
        model_has_proba = hasattr(model, "predict_proba")
        print("Loaded model from", MODEL_PATH, "predict_proba:", model_has_proba)
    except Exception as e:
        print("Failed to load model:", e)
else:
    print("Model file not found at", MODEL_PATH, "- continuing without ML (will use rule fallback)")

# ---------------- Flask app ----------------
app = Flask(__name__)

# ---------------- Helpers ----------------
def predict_status(ph: float, tds: float, turb: float) -> Tuple[int, float]:
    """
    Return (label_int, prob_good_float).
    label_int: 1=good, 0=bad
    prob_good: probability that sample is good (0..1).
    If model not available, fallback to rule (0/1) with prob 1.0.
    """
    X = np.array([[ph, tds, turb]], dtype=float)
    if model is not None:
        try:
            pred = int(model.predict(X)[0])
            prob = float(model.predict_proba(X)[0][1]) if model_has_proba else (1.0 if pred == 1 else 0.0)
            return pred, prob
        except Exception as e:
            print("Model predict error:", e)
    # fallback rule: good if 6.5 <= ph <= 8.5 and turb <= 25 and tds <= 600
    rule_good = 1 if (6.5 <= ph <= 8.5 and turb <= 25 and tds <= 600) else 0
    return rule_good, float(rule_good)

def forward_to_ubidots_async(doc_id, doc):
    """Thread target: forward one document to Ubidots and update Mongo result.
       Does NOT add any timestamps.
    """
    if not UBIDOTS_TOKEN:
        # nothing to do
        if col:
            col.update_one({"_id": doc_id}, {"$set": {"forwarded_to_ubidots": False, "ubidots_response": "no_token"}})
        return

    url = f"{UBIDOTS_BASE}/{UBIDOTS_DEVICE}"
    headers = {"X-Auth-Token": UBIDOTS_TOKEN, "Content-Type": "application/json"}
    payload = {
        "ph": doc.get("ph"),
        "tds": doc.get("tds"),
        "turbidity": doc.get("turbidity"),
        "status": doc.get("status"),               # text status
        "status_numeric": 1 if doc.get("status") == "good" else 0,
        "probability_good": doc.get("probability_good"),
        "device": doc.get("device")
        # intentionally NOT including any timestamp field
    }
    try:
        r = requests.post(url, json=payload, headers=headers, timeout=8)
        ok = r.status_code in (200, 201)
        update = {
            "forwarded_to_ubidots": bool(ok),
            "ubidots_status": r.status_code,
            "ubidots_response": r.text
            # intentionally NOT storing forwarded timestamp
        }
    except Exception as e:
        update = {
            "forwarded_to_ubidots": False,
            "ubidots_status": None,
            "ubidots_response": str(e)
            # intentionally NOT storing forward_attempt timestamp
        }
    # update mongo doc if possible
    if col:
        try:
            col.update_one({"_id": doc_id}, {"$set": update})
        except Exception as e:
            print("Failed to update forward status to Mongo:", e)

# ---------------- Route: receive reading, predict, save, forward ----------------
@app.route("/api/v1/readings", methods=["POST"])
def add_reading():
    # quick DB check
    if col is None:
        return jsonify({"ok": False, "error": "MongoDB not connected"}), 500

    # JSON check
    if not request.is_json:
        return jsonify({"ok": False, "error": "Request must be application/json"}), 400
    payload = request.get_json()
    if isinstance(payload, list):
        return jsonify({"ok": False, "error": "Array not allowed; send a single JSON object"}), 400

    # required fields & parsing
    for f in ("tds", "ph", "turbidity"):
        if f not in payload:
            return jsonify({"ok": False, "error": f"Field '{f}' required"}), 400
    try:
        tds = float(payload["tds"])
        ph = float(payload["ph"])
        turb = float(payload["turbidity"])
    except Exception:
        return jsonify({"ok": False, "error": "Fields 'tds','ph','turbidity' must be numeric"}), 400

    # device (optional). We DO NOT parse or store any timestamp here.
    device = str(payload.get("device", "esp32-unknown"))

    # predict using model (or rule fallback)
    pred_label, prob_good = predict_status(ph, tds, turb)
    status_text = "good" if pred_label == 1 else "bad"

    # build doc and insert to Mongo (no timestamps)
    doc = {
        "device": device,
        "ph": ph,
        "tds": tds,
        "turbidity": turb,
        "status": status_text,
        "probability_good": prob_good,
        "model_used": os.path.basename(MODEL_PATH) if model is not None else "rule_fallback",
        "raw_payload": payload  # keep original payload for audit (but no timestamps added)
    }

    try:
        res = col.insert_one(doc)
    except PyMongoError as e:
        return jsonify({"ok": False, "error": f"DB insert error: {e}"}), 500

    # forward to Ubidots in background thread (non-blocking)
    t = threading.Thread(target=forward_to_ubidots_async, args=(res.inserted_id, doc), daemon=True)
    t.start()

    # return response (no timestamps returned)
    return jsonify({
        "ok": True,
        "inserted_id": str(res.inserted_id),
        "prediction": int(pred_label),
        "status": status_text,
        "probability_good": float(prob_good)
    }), 201

# ---------------- health ----------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "ok": True,
        "mongo_connected": col is not None,
        "model_loaded": model is not None,
        "ubidots_enabled": bool(UBIDOTS_TOKEN)
    }), 200

# ---------------- run ----------------
if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
