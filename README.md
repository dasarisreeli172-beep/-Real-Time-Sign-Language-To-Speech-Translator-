# SignVoice AI — Real-Time Sign Language to Speech Translator

An AI-powered full-stack web application that tracks 3D hand landmarks in real time via webcam, classifies sign language gestures into text, builds readable sentences, and converts translated text into spoken audio.

---

## 1. Project Objectives & Capabilities
- **Real-Time Hand Tracking:** Uses MediaPipe Hands to extract 21 3D hand landmarks (`x, y, z`) from webcam frames.
- **Landmark-Based Sign Recognition:** Classifies **39** ASL signs across both single-hand (**31 classes**: full A–Z alphabet including dynamic/static `J` and `Z`, `HELLO, YES, NO, I_LOVE_YOU`, plus the **`SPEAK` Sentence-to-Speech gesture command**) and double-hand (**8 classes**: `BOOK, HELP, LOVE, MEET, MORE, PLAY, STOP, WORK`) using geometric feature engineering and Scikit-learn ML pipelines.
- **Sentence-to-Speech Gesture (`SPEAK`):** Hands-free audio trigger — extend your **thumb, index, and middle fingers** (3-hand, with ring and pinky curled) and hold steady for `1.2s` to speak the built sentence aloud via Python `pyttsx3` without touching the keyboard or mouse.
- **Unknown Gesture Rejection:** Rejects out-of-distribution or ambiguous hand poses using both probability confidence thresholding and standardized centroid-distance gating instead of outputting random guesses.
- **Sentence Builder:** Includes `+ Add Word`, `Auto-Add on Hold (1.2s)`, `Space`, `Delete`, and `Clear` controls.
- **Text-to-Speech Output:** Converts translated sentences into spoken audio via Python `pyttsx3`, with adjustable speech rate and an instant `Stop Speech` button.
- **Error Resilience:** Handles camera permission denials, missing webcams, camera-in-use conflicts, and frames where no hand is detected.

---

## 2. Project Structure

```text
sign-language-translator/
├── app.py                  # Flask backend server, REST APIs, and pyttsx3 speech manager
├── collect_data.py         # Webcam landmark collector & 3D kinematic dataset generator
├── train_model.py          # Feature extraction, ML training, evaluation & model export
├── predict.py              # MediaPipe hand detector, feature engineering & OOD-aware predictor
├── requirements.txt        # Python package dependencies
├── README.md               # Complete project documentation & presentation guide
├── models/
│   ├── sign_model.joblib          # Trained single-hand ML pipeline + OOD centroid metadata
│   ├── dual_sign_model.joblib     # Trained double-hand ML pipeline + OOD centroid metadata
│   ├── metrics.json               # Accuracy, precision, recall, F1, and confusion matrices
│   ├── confusion_matrix.png       # Single-hand confusion matrix heatmap
│   └── dual_confusion_matrix.png  # Double-hand confusion matrix heatmap
├── dataset/
│   ├── sign_landmarks.csv         # Normalized 21-point (63-coord) single-hand landmark dataset
│   └── dual_sign_landmarks.csv    # Normalized 42-point (126-coord) double-hand landmark dataset
├── templates/
│   └── index.html          # Responsive AI dashboard frontend
└── static/
    ├── style.css           # Modern blue, purple, and white theme styling
    └── script.js           # Browser webcam capture, landmark overlay & API integration
```

---

## 3. System Architecture Diagram

```mermaid
flowchart LR
    A["User Webcam (Browser getUserMedia)"] -->|JPEG Frame| B["Flask Backend (/api/predict)"]
    B --> C["OpenCV Decode + MediaPipe Hands (21 3D Landmarks)"]
    C --> D["Normalization & 96 (1H) / 204 (2H) Geometric Features"]
    D --> E["Trained Scikit-learn Classifier + OOD Gate"]
    E -->|Sign + Confidence + Landmarks| F["Web Dashboard UI (HTML/CSS/JS)"]
    F -->|Overlay Skeleton + Sentence Builder| G["Translated Text"]
    G -->|POST /api/speak| H["Python pyttsx3 Speech Engine"]
    H --> I["Spoken Audio Output"]
```

---

## 4. Installation & Setup (VS Code / Terminal)

### Prerequisites
- Python 3.10 or 3.11 (recommended for MediaPipe compatibility)
- A working webcam (for live sign translation)

### Step 1: Open Project in VS Code
1. Open VS Code and click **File -> Open Folder...**
2. Select the `sign-language-translator` directory.
3. Open an integrated terminal (`Ctrl + ~`).

### Step 2: Create Virtual Environment & Install Dependencies
Using standard `venv` + `pip`:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Or using `uv`:
```powershell
uv venv --python 3.11 .venv
uv pip install -r requirements.txt
```

> **Windows Note:** `requirements.txt` includes `msvc-runtime` on Windows and `predict.py` preloads the VC++ runtime DLLs automatically so MediaPipe loads cleanly even if the system-wide Microsoft Visual C++ Redistributable is outdated.

---

## 5. Dataset Preparation & Model Training

### Option A: Generate the 39-Class Anatomical Reference Dataset
```powershell
.\.venv\Scripts\python.exe collect_data.py --generate-base --samples 240
```
This creates `dataset/sign_landmarks.csv` (7,440 single-hand samples across 31 classes including `SPEAK`) and `dataset/dual_sign_landmarks.csv` (1,920 double-hand samples across 8 classes) with translation- and scale-normalized 3D hand poses.

### Option B: Collect Real Webcam Samples (Optional Fine-Tuning)
```powershell
.\.venv\Scripts\python.exe collect_data.py
```
1. Choose a sign label from the menu (or enter a custom label).
2. Press `SPACE` to start/pause capturing live MediaPipe hand landmarks.
3. Press `Q` to save and append the samples to `dataset/sign_landmarks.csv`.

Check dataset counts anytime:
```powershell
.\.venv\Scripts\python.exe collect_data.py --stats
```

### Train & Evaluate the Machine Learning Model
```powershell
.\.venv\Scripts\python.exe train_model.py
```
This script:
1. Splits the dataset (`80%` train / `20%` stratified test).
2. Trains and compares `MLPClassifier`, `SVC (RBF)`, and `RandomForestClassifier`.
3. Prints **Accuracy**, **Precision**, **Recall**, **F1-Score**, **Classification Report**, and **Confusion Matrix**.
4. Saves `models/sign_model.joblib`, `models/metrics.json`, and `models/confusion_matrix.png`.

---

## 6. Running the Application

Start the Flask server:
```powershell
.\.venv\Scripts\python.exe app.py
```
Then open your browser and navigate to:
```text
http://127.0.0.1:5000
```

### Running in VS Code
1. Select the `.venv` Python interpreter in VS Code (`Ctrl+Shift+P` -> `Python: Select Interpreter`).
2. Open `app.py` and click **Run Python File** (`▶` button in the top-right corner).
3. `Ctrl + Click` the `http://127.0.0.1:5000` URL printed in the terminal.

---

## 7. Testing Procedure
1. **Model & Health Verification:** Confirm the top-right badge displays `AI Ready (39 Signs)` and the ML metrics card displays accuracy, precision, and recall.
2. **Camera Permission Handling:** Click **Start Camera**. Test denying permission once to verify the friendly error banner appears, then allow permission to verify live video begins.
3. **No-Hand State:** Point the camera away from hands and verify the badge displays `No Hand Detected` with `--` output.
4. **Known Sign Recognition:** Show signs such as `HELLO` (open 5-hand), `L`, `V`, `YES` (thumbs-up), `I_LOVE_YOU`, or double-hand `BOOK` / `HELP` and verify the 21-point skeleton overlay and confidence bar update smoothly.
5. **Unknown Gesture Rejection:** Show an arbitrary non-trained hand shape and verify the system displays `Unknown` rather than making a random prediction.
6. **Sentence Builder Buttons:** Test `+ Add Word`, `Space`, `Delete`, and `Clear` buttons, as well as the `Auto-Add on Hold (1.2s)` toggle.
7. **Sentence-to-Speech Gesture (`SPEAK`):** Build a sentence (e.g., `HELLO`), then hold the **SPEAK** gesture (thumb, index, and middle fingers extended wide; ring and pinky curled) for `1.2s`. Verify the status switches to `Speech Gesture` and speaks the sentence aloud automatically without appending `"SPEAK"` to the text box.
8. **Speech Controls:** Test clicking **Speak** and **Stop Speech** mid-sentence, as well as adjusting the speech speed slider.

---

## 8. Academic Module Explanation
- **`collect_data.py` (Data Acquisition & Kinematics Module):** Captures 21 3D hand coordinates via MediaPipe or generates anatomically structured 3D hand poses, normalizing coordinates relative to wrist position and hand scale.
- **`predict.py` (Feature Engineering & Inference Module):** Converts 63 normalized single-hand coordinates into a 96-dimensional geometric feature vector (or 126 dual-hand coordinates into a 204-dimensional vector), detects dynamic `J`/`Z` motion trajectories, tags command gestures like `SPEAK`, and enforces dual unknown-gesture rejection (confidence threshold + centroid distance bound).
- **`train_model.py` (ML Training & Evaluation Module):** Compares multiple Scikit-learn classifiers on a stratified split, computes evaluation metrics and confusion matrix artifacts, and calibrates per-class OOD thresholds.
- **`app.py` (Backend API & Speech Synthesis Module):** Orchestrates Flask endpoints (`/api/health`, `/api/status`, `/api/classes`, `/api/predict`, `/api/speak`, `/api/stop_speech`), thread-safe MediaPipe inference, and interruption-safe `pyttsx3` subprocess synthesis (with automatic browser Web Speech API fallback on headless cloud hosts).
- **`templates/index.html`, `static/style.css`, `static/script.js` (Frontend Dashboard):** Provides real-time webcam capture, canvas skeleton rendering, sentence construction controls, and user instructions.

---

## 9. Cloud Deployment Guide (Docker / Render / Railway / Hugging Face Spaces)

The repository includes `Dockerfile`, `.dockerignore`, `Procfile`, `render.yaml`, and `.gitignore` for cloud deployment:
- **Render (Recommended one-click Blueprint):** Push this folder to GitHub, select **New + -> Blueprint** in Render, and point it to your repo (`render.yaml` deploys via `Dockerfile` with health check `/api/health` and `TTS_MODE=browser`).
- **Railway / Heroku:** Uses `Procfile` (`gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120 app:app`) or `Dockerfile`.
- **Docker (Any VPS / Cloud Run / HF Spaces):**
  ```bash
  docker build -t signvoice-ai .
  docker run -p 5000:5000 -e PORT=5000 -e TTS_MODE=browser signvoice-ai
  ```
- **Webcam & Audio Notes for Cloud Hosts:**
  - Browsers require **HTTPS** (automatically provided by Render, Railway, and Hugging Face Spaces) or `http://127.0.0.1:5000` for `navigator.mediaDevices.getUserMedia()` webcam access.
  - On headless Linux cloud containers where `pyttsx3` cannot access the user's speakers, `/api/speak` signals `use_browser_tts: true` so the browser speaks the sentence using the built-in Web Speech API (`window.speechSynthesis`).
