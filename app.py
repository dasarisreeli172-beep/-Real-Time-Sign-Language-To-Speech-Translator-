"""Flask backend server for SignVoice AI — Real-Time Sign Language to Speech Translator.

Provides REST API endpoints for:
- Serving the interactive web dashboard (`GET /`)
- Real-time MediaPipe landmark extraction & ML sign classification (`POST /api/predict`)
- Model metadata & metrics inspection (`GET /api/status`, `GET /api/classes`)
- Interruption-safe Python Text-to-Speech via pyttsx3 (`POST /api/speak`, `POST /api/stop_speech`, `GET /api/speech_status`)
"""

from __future__ import annotations

import base64
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

from predict import (
    ALL_SIGN_DEFINITIONS,
    COMMAND_SIGNS,
    DEFAULT_DUAL_MODEL_PATH,
    DEFAULT_MODEL_PATH,
    DUAL_SIGN_CLASSES,
    SIGN_CLASSES,
    HandLandmarkDetector,
    SignPredictor,
)

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)


class SpeechManager:
    """Thread-safe controller for pyttsx3 speech synthesis with instant stop support."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None

    def is_speaking(self) -> bool:
        with self._lock:
            if self._process is None:
                return False
            if self._process.poll() is not None:
                self._process = None
                return False
            return True

    def speak(self, text: str, rate: int = 165) -> None:
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Cannot speak empty text.")

        clamped_rate = max(90, min(260, int(rate)))
        self.stop()

        with self._lock:
            self._process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "--tts-speak", clean_text, str(clamped_rate)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

    def stop(self) -> None:
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                self._process.terminate()
                try:
                    self._process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self._process.kill()
            self._process = None


# Lazy-initialized inference resources (protected by lock for MediaPipe thread safety)
_inference_lock = threading.Lock()
_detector: HandLandmarkDetector | None = None
_predictor = SignPredictor(
    model_path=DEFAULT_MODEL_PATH,
    dual_model_path=DEFAULT_DUAL_MODEL_PATH,
    smoothing_window=3,
)
_speech_manager = SpeechManager()


def _get_detector() -> HandLandmarkDetector:
    global _detector
    if _detector is None:
        _detector = HandLandmarkDetector(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.5,
        )
    return _detector


def _decode_base64_image(image_data: str) -> np.ndarray | None:
    """Decode a base64 data-URL or raw base64 string into an OpenCV BGR image."""
    if not image_data:
        return None
    if "," in image_data:
        _, encoded = image_data.split(",", 1)
    else:
        encoded = image_data
    try:
        raw_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.get("/api/health")
def api_health() -> Any:
    return jsonify({"status": "ok", "model_loaded": _predictor.is_loaded})


@app.get("/api/status")
def api_status() -> Any:
    if (not _predictor.is_loaded and DEFAULT_MODEL_PATH.exists()) or (
        not _predictor.is_dual_loaded and DEFAULT_DUAL_MODEL_PATH.exists()
    ):
        _predictor.load()

    total_classes = (
        len(_predictor.classes)
        if _predictor.is_loaded
        else len(SIGN_CLASSES) + len(DUAL_SIGN_CLASSES)
    )
    return jsonify({
        "model_loaded": _predictor.is_loaded,
        "dual_model_loaded": _predictor.is_dual_loaded,
        "num_classes": total_classes,
        "classes": _predictor.classes if _predictor.is_loaded else (SIGN_CLASSES + DUAL_SIGN_CLASSES),
        "single_classes": _predictor.single_classes if _predictor.is_loaded else SIGN_CLASSES,
        "dual_classes": _predictor.dual_classes if _predictor.is_dual_loaded else DUAL_SIGN_CLASSES,
        "confidence_threshold": _predictor.confidence_threshold,
        "dual_confidence_threshold": _predictor.dual_confidence_threshold,
        "metrics": _predictor.metrics,
        "dual_metrics": _predictor.dual_metrics,
    })


@app.get("/api/classes")
def api_classes() -> Any:
    all_labels = SIGN_CLASSES + DUAL_SIGN_CLASSES
    catalog = [
        {
            "label": label,
            "category": ALL_SIGN_DEFINITIONS[label]["category"],
            "description": ALL_SIGN_DEFINITIONS[label]["description"],
            "is_command": label in COMMAND_SIGNS,
            "command": COMMAND_SIGNS.get(label),
        }
        for label in all_labels
    ]
    return jsonify({"classes": catalog})


@app.post("/api/predict")
def api_predict() -> Any:
    if not _predictor.is_loaded:
        if not _predictor.load():
            return jsonify({
                "error": "Trained ML model not found. Run `python train_model.py` first."
            }), 503

    payload = request.get_json(silent=True) or {}
    image_b64 = payload.get("image", "")
    frame = _decode_base64_image(image_b64)
    if frame is None:
        return jsonify({"error": "Invalid or empty image frame."}), 400

    with _inference_lock:
        detector = _get_detector()
        result = _predictor.predict_from_bgr(frame, detector)

    return jsonify(result)


@app.post("/api/speak")
def api_speak() -> Any:
    payload = request.get_json(silent=True) or {}
    text = str(payload.get("text", "")).strip()
    rate = payload.get("rate", 165)

    if not text:
        return jsonify({"error": "Text to speak cannot be empty."}), 400

    # In headless Linux cloud containers (Render/Railway/Docker/HF Spaces),
    # audio hardware isn't connected to the user; signal browser Web Speech fallback.
    is_headless_linux = sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
    if is_headless_linux or os.environ.get("TTS_MODE") == "browser":
        return jsonify({
            "status": "client_tts",
            "use_browser_tts": True,
            "text": text,
            "rate": int(rate),
        })

    try:
        _speech_manager.speak(text, rate=int(rate))
    except Exception as exc:
        return jsonify({"error": f"Text-to-Speech failed: {exc}"}), 500

    return jsonify({"status": "speaking", "use_browser_tts": False, "text": text})


@app.post("/api/stop_speech")
def api_stop_speech() -> Any:
    _speech_manager.stop()
    return jsonify({"status": "stopped"})


@app.get("/api/speech_status")
def api_speech_status() -> Any:
    return jsonify({"speaking": _speech_manager.is_speaking()})


def _run_tts_worker(text: str, rate: int) -> None:
    """Isolated pyttsx3 worker invoked via subprocess for clean Windows SAPI5 audio."""
    import pyttsx3

    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    engine.setProperty("volume", 1.0)
    engine.say(text)
    engine.runAndWait()
    engine.stop()


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--tts-speak":
        _run_tts_worker(sys.argv[2], int(sys.argv[3]))
    else:
        port = int(os.environ.get("PORT", 5000))
        host = os.environ.get("HOST", "0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
        app.run(host=host, port=port, debug=False, threaded=True)
