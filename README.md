# DigitScope AI

A responsive Streamlit application for handwritten digit recognition and deep-learning model analysis.

## Included project assets

- `models/digitscope_ann.keras` — your trained ANN model
- `models/digitscope_cnn.keras` — your trained CNN model
- `training_history/ann_history.json` — actual ANN training history (copied from your `history.json`)
- `training_history/cnn_history.json` — actual CNN training history
- `reference/DigitScope_AI_project.ipynb` — your original Colab notebook

## Features

1. Overview dashboard with recorded test metrics.
2. Training accuracy and loss charts for ANN and CNN.
3. ANN vs CNN comparison.
4. Educational explanations of your actual ANN and CNN architectures.
5. Confusion matrix, precision, recall and F1-score calculated on MNIST test data.
6. Upload-based handwritten digit prediction with image preprocessing and top-3 probabilities.
7. Responsive layout designed for laptop, tablet and mobile screens.

## Requirements

Use Python 3.11 or 3.12 in a virtual environment. The supplied notebook used TensorFlow 2.22.0, so the requirements file pins that version for model compatibility.

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL shown in the terminal (usually http://localhost:8501).

## Notes

- The first model load can take a little time.
- The first test-set evaluation may download MNIST from Keras.
- Upload one clear digit (0–9), ideally centered and with a simple background.
- The uploaded image is converted to grayscale, normalized and fitted to a 28×28 MNIST-like canvas.
- The recorded test accuracy/loss values shown in the dashboard are copied from the evaluation outputs in your notebook; they are not recalculated at app startup.
- Evaluation page predictions and confusion matrix are calculated live when you press the evaluation button.
- This is a learning/demo project, not a production-grade OCR system.

## Troubleshooting

- If `tensorflow==2.22.0` has no compatible wheel for your operating system or CPU, use a Python version/platform supported by TensorFlow 2.22.0. Do not silently downgrade TensorFlow without checking model compatibility.
- If model loading reports a Keras/TensorFlow compatibility error, share the full traceback before changing package versions.
- If Streamlit says a port is in use, run `streamlit run app.py --server.port 8502`.
