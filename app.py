from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

# ---------------------------------------------------------------------
# Page setup and responsive styling
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="DigitScope AI",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown(
    """
    <style>
    :root { color-scheme: dark; }
    .stApp { background: #0b1020; }
    [data-testid="stHeader"] { background: rgba(11,16,32,.88); }
    [data-testid="stSidebar"] {
        background: #111a2e;
        border-right: 1px solid rgba(148,163,184,.16);
    }
    .block-container { max-width: 1440px; padding-top: 1.6rem; padding-bottom: 3rem; }
    .hero {
        padding: 1.5rem 1.6rem; border-radius: 20px;
        background: linear-gradient(120deg, #172554 0%, #14213d 55%, #18233b 100%);
        border: 1px solid rgba(129,140,248,.28); margin-bottom: 1.1rem;
    }
    .hero h1 { margin: 0 0 .35rem 0; font-size: clamp(1.8rem, 4vw, 2.8rem); }
    .hero p { color: #cbd5e1; margin: 0; font-size: 1rem; }
    .metric-card {
        background: #131d32; border: 1px solid rgba(148,163,184,.18);
        border-radius: 16px; padding: 1rem 1.1rem; min-height: 112px;
    }
    .metric-label { color: #aab8cf; font-size: .88rem; }
    .metric-value { color: #f8fafc; font-size: clamp(1.5rem, 3vw, 2.1rem); font-weight: 750; }
    .metric-note { color: #94a3b8; font-size: .78rem; }
    .section-card {
        background: #111a2d; border: 1px solid rgba(148,163,184,.15);
        border-radius: 16px; padding: 1rem 1.15rem; margin: .4rem 0 1rem 0;
    }
    .pill {
        display: inline-block; padding: .25rem .65rem; border-radius: 999px;
        background: rgba(99,102,241,.16); color: #c7d2fe; font-size: .78rem;
        border: 1px solid rgba(129,140,248,.25); margin-right: .35rem;
    }
    .small-muted { color: #94a3b8; font-size: .88rem; }
    div[data-testid="stDataFrame"] { border: 1px solid rgba(148,163,184,.18); border-radius: 12px; }
    .stButton button, .stDownloadButton button { border-radius: 10px; }
    @media (max-width: 768px) {
        .block-container { padding-left: .85rem; padding-right: .85rem; padding-top: 1rem; }
        .hero { padding: 1.1rem; border-radius: 15px; }
        .metric-card { min-height: 95px; padding: .8rem; }
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: .65rem !important; }
        [data-testid="column"] { min-width: min(100%, 240px) !important; flex: 1 1 240px !important; }
        h1 { font-size: 1.75rem !important; }
        h2 { font-size: 1.35rem !important; }
        h3 { font-size: 1.1rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
HISTORY_DIR = ROOT / "training_history"

# Values below are taken from the evaluation outputs in the supplied notebook.
TEST_RESULTS = {
    "ANN": {"accuracy": 0.9768999814987183, "loss": 0.09568643569946289},
    "CNN": {"accuracy": 0.9901999831199646, "loss": 0.029141400009393692},
}

@st.cache_data
def load_history(filename: str):
    path = HISTORY_DIR / filename
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

@st.cache_resource
def load_model(model_name: str):
    # Import TensorFlow only when a page needs a model.
    import tensorflow as tf
    path = MODEL_DIR / ("digitscope_ann.keras" if model_name == "ANN" else "digitscope_cnn.keras")
    return tf.keras.models.load_model(path)

@st.cache_data(show_spinner="Loading the MNIST test set...")
def load_mnist_test():
    from tensorflow import keras
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_test = x_test.astype("float32") / 255.0
    return x_test, y_test

def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )

def history_frame(history, metric):
    key = "accuracy" if metric == "accuracy" else "loss"
    val_key = "val_" + key
    return pd.DataFrame({
        "Epoch": np.arange(1, len(history[key]) + 1),
        "Training": np.asarray(history[key], dtype=float),
        "Validation": np.asarray(history[val_key], dtype=float),
    }).set_index("Epoch")

def show_training_charts(model_name, history):
    st.subheader(f"{model_name} training curves")
    left, right = st.columns(2)
    with left:
        st.markdown("**Accuracy by epoch**")
        acc = history_frame(history, "accuracy") * 100
        st.line_chart(acc, height=280, use_container_width=True)
        st.caption("Higher is better. Training and validation accuracy should generally improve.")
    with right:
        st.markdown("**Loss by epoch**")
        loss = history_frame(history, "loss")
        st.line_chart(loss, height=280, use_container_width=True)
        st.caption("Lower is better. A widening train/validation gap can indicate overfitting.")
    summary = pd.DataFrame({
        "Metric": ["Final training accuracy", "Best validation accuracy",
                   "Final training loss", "Lowest validation loss"],
        "Value": [
            f'{history["accuracy"][-1] * 100:.2f}%',
            f'{max(history["val_accuracy"]) * 100:.2f}%',
            f'{history["loss"][-1]:.4f}',
            f'{min(history["val_loss"]):.4f}',
        ],
    })
    st.dataframe(summary, hide_index=True, use_container_width=True)


def preprocess_uploaded_image(uploaded_file):
    """Convert an uploaded digit into an MNIST-like 28x28 image."""

    image = Image.open(uploaded_file).convert("L")
    original = image.copy()

    # Preserve original MNIST pixels without modification.
    if image.size == (28, 28):
        arr = np.asarray(image)

        corners = np.array([
            arr[0, 0], arr[0, -1],
            arr[-1, 0], arr[-1, -1]
        ])

        if corners.mean() > 127:
            image = ImageOps.invert(image)

        processed = np.asarray(image).astype("float32") / 255.0

        return original, processed

    # Continue with normal preprocessing for larger images.
    image = ImageOps.autocontrast(image)

    # Process larger uploaded images.
    arr = np.asarray(image)

    corners = np.array([
        arr[0, 0], arr[0, -1],
        arr[-1, 0], arr[-1, -1]
    ])

    if corners.mean() > 127:
        image = ImageOps.invert(image)

    arr = np.asarray(image)
    mask = arr > 30

    if not mask.any():
        raise ValueError("No clear digit detected.")

    ys, xs = np.where(mask)

    cropped = image.crop((
        xs.min(), ys.min(),
        xs.max() + 1, ys.max() + 1
    ))

    cropped.thumbnail((20, 20), Image.Resampling.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)

    x = (28 - cropped.width) // 2
    y = (28 - cropped.height) // 2

    canvas.paste(cropped, (x, y))

    processed = np.asarray(canvas).astype("float32") / 255.0

    return original, processed



def predict_digit(image_28, model_name):
    """Predict a digit using the selected trained model."""

    model = load_model(model_name)

    image_28 = np.asarray(image_28, dtype=np.float32)

    if model_name == "ANN":
        model_input = image_28.reshape(1, 784)
    elif model_name == "CNN":
        model_input = image_28.reshape(1, 28, 28, 1)
    else:
        raise ValueError("Invalid model name.")

    probabilities = model.predict(model_input, verbose=0)[0]

    return probabilities



# ---------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔢 DigitScope AI")
    st.caption("Deep Learning • MNIST • ANN & CNN")
    page = st.radio(
        "Navigate",
        ["Overview", "Training Analysis", "ANN vs CNN", "How Models Work",
         "Model Evaluation", "Digit Prediction", "About"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Built with TensorFlow / Keras and Streamlit")
    st.caption("Responsive layout for laptop, tablet and mobile.")

st.markdown(
    '<div class="hero"><h1>DigitScope AI</h1>'
    '<p>Handwritten digit recognition, deep-learning model analysis, and interactive learning.</p>'
    '<span class="pill">MNIST</span><span class="pill">ANN</span><span class="pill">CNN</span>'
    '<span class="pill">TensorFlow</span></div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------
if page == "Overview":
    st.subheader("Project dashboard")
    st.write("Explore two trained neural networks and understand how they learn to recognize handwritten digits.")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("ANN test accuracy", "97.69%", "10 training epochs")
    with c2:
        metric_card("CNN test accuracy", "99.02%", "5 training epochs")
    with c3:
        metric_card("Test images", "10,000", "MNIST test split")
    st.markdown("### Model snapshot")
    comparison = pd.DataFrame({
        "Model": ["ANN", "CNN"],
        "Test accuracy": [TEST_RESULTS["ANN"]["accuracy"], TEST_RESULTS["CNN"]["accuracy"]],
        "Test loss": [TEST_RESULTS["ANN"]["loss"], TEST_RESULTS["CNN"]["loss"]],
        "Training epochs": [10, 5],
    })
    comparison["Test accuracy"] = (comparison["Test accuracy"] * 100).round(2).astype(str) + "%"
    comparison["Test loss"] = comparison["Test loss"].round(4)
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.info(
        "In the supplied notebook's test evaluation, the CNN achieved 99.02% accuracy "
        "and the ANN achieved 97.69%. These are the recorded results from your experiment."
    )
    st.markdown("### What can you explore?")
    a, b = st.columns(2)
    with a:
        st.markdown('<div class="section-card"><h4>📈 Training analysis</h4>'
                    '<p>Review real training and validation accuracy/loss curves for each epoch.</p></div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="section-card"><h4>🧠 Understand the networks</h4>'
                    '<p>Learn how dense layers, convolution, pooling and backpropagation fit together.</p></div>',
                    unsafe_allow_html=True)
    with b:
        st.markdown('<div class="section-card"><h4>⚖️ Compare ANN and CNN</h4>'
                    '<p>Compare test performance and understand the role of spatial image structure.</p></div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="section-card"><h4>✍️ Try a digit</h4>'
                    '<p>Upload a handwritten digit image and see the model prediction and class probabilities.</p></div>',
                    unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Training analysis
# ---------------------------------------------------------------------
elif page == "Training Analysis":
    st.subheader("Training performance")
    st.write("These plots use the training histories exported from your original Colab notebook.")
    model_choice = st.selectbox("Choose model", ["ANN", "CNN"])
    filename = "ann_history.json" if model_choice == "ANN" else "cnn_history.json"
    try:
        hist = load_history(filename)
        show_training_charts(model_choice, hist)
        st.markdown("### Read the curves")
        st.markdown(
            "- **Training accuracy** measures performance on examples used to update the weights.\n"
            "- **Validation accuracy** measures performance on the held-out validation split during training.\n"
            "- **Training loss** is the model's error on training batches.\n"
            "- **Validation loss** helps reveal whether the model is generalizing."
        )
        if model_choice == "ANN":
            st.warning(
                "In this ANN run, training accuracy rises to 99.46%, while validation accuracy "
                "peaks at about 97.72% and fluctuates later. This train/validation gap is a sign "
                "to investigate possible overfitting; it does not by itself prove the cause."
            )
        else:
            st.success(
                "In this CNN run, validation accuracy peaks at about 99.09% during the 5 epochs. "
                "The final training accuracy is about 99.05%."
            )
    except Exception as exc:
        st.error(f"Could not read training history: {exc}")

# ---------------------------------------------------------------------
# ANN vs CNN comparison
# ---------------------------------------------------------------------
elif page == "ANN vs CNN":
    st.subheader("ANN vs CNN: experiment comparison")
    st.write("Both models were evaluated on the MNIST test split in your notebook.")
    left, right = st.columns(2)
    with left:
        metric_card("ANN test accuracy", "97.69%", "Test loss: 0.0957")
    with right:
        metric_card("CNN test accuracy", "99.02%", "Test loss: 0.0291")
    chart_data = pd.DataFrame({
        "ANN": [97.69, 0.0957],
        "CNN": [99.02, 0.0291],
    }, index=["Test accuracy (%)", "Test loss"])
    st.markdown("### Recorded test metrics")
    st.dataframe(chart_data, use_container_width=True)
    st.markdown("### Why might CNN perform better on images?")
    st.markdown(
        "The ANN receives a flattened vector of 784 pixel values. Flattening removes the explicit "
        "2D grid structure from the input. The CNN receives a 28 × 28 image and applies small "
        "learnable filters across local neighborhoods, helping it learn edges, curves and shapes."
    )
    st.caption(
        "This comparison reports your recorded experiment. Differences can depend on architecture, "
        "training settings, random initialization and preprocessing; it is not a universal guarantee "
        "that every CNN will outperform every ANN."
    )

# ---------------------------------------------------------------------
# How models work
# ---------------------------------------------------------------------
elif page == "How Models Work":
    st.subheader("How do the models work?")
    tab_ann, tab_cnn = st.tabs(["Artificial Neural Network (ANN)", "Convolutional Neural Network (CNN)"])
    with tab_ann:
        st.markdown("### Your ANN architecture")
        st.code(
            "Input: 784 values\n"
            "Dense(256, activation='relu')\n"
            "Dense(128, activation='relu')\n"
            "Dense(10, activation='softmax')",
            language="text",
        )
        st.markdown(
            """
            1. **Flattening:** a 28 × 28 image is reshaped into 784 pixel values.
            2. **Dense layer 1:** each of 256 neurons calculates a weighted sum plus a bias, then applies ReLU.
            3. **Dense layer 2:** 128 neurons learn more complex combinations of the previous features.
            4. **Output layer:** 10 softmax values represent the model's probabilities for digits 0–9.
            5. **Learning:** during training, the loss measures prediction error; backpropagation computes gradients
               and the Adam optimizer updates weights and biases.
            """
        )
        st.latex(r"z = Wx + b")
        st.latex(r"a = \operatorname{ReLU}(z) = \max(0,z)")
        st.latex(r"\operatorname{softmax}(z_i)=\frac{e^{z_i}}{\sum_j e^{z_j}}")
        st.info("ANN sees the image as a list of numbers. It can learn useful patterns, but does not explicitly preserve the image's 2D neighborhood structure.")
    with tab_cnn:
        st.markdown("### Your CNN architecture")
        st.code(
            "Input: 28 × 28 × 1\n"
            "Conv2D(32, 3 × 3, ReLU)\n"
            "MaxPooling2D(2 × 2)\n"
            "Conv2D(64, 3 × 3, ReLU)\n"
            "MaxPooling2D(2 × 2)\n"
            "Flatten()\n"
            "Dense(128, ReLU)\n"
            "Dropout(0.3)\n"
            "Dense(10, Softmax)",
            language="text",
        )
        st.markdown(
            """
            1. **Convolution:** learnable filters slide over local image regions and produce feature maps.
            2. **ReLU:** keeps positive activations and adds non-linearity.
            3. **Max pooling:** downsamples feature maps, retaining strong local responses.
            4. **Second convolution block:** learns richer combinations of visual features.
            5. **Flatten + Dense:** converts learned maps into a vector and classifies it.
            6. **Dropout:** randomly drops some activations during training to help reduce overfitting.
            7. **Softmax:** returns probabilities for the 10 digit classes.
            """
        )
        st.latex(r"Y(i,j)=\sum_m\sum_n X(i+m,j+n)K(m,n)")
        st.info("CNN processes local image patterns while retaining spatial layout through its convolutional feature maps.")
    st.markdown("### Training loop in both models")
    st.code(
        "Forward pass → calculate loss → backpropagation → optimizer update\n"
        "Repeat this process over batches and epochs.",
        language="text",
    )

# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------
elif page == "Model Evaluation":
    st.subheader("Test-set evaluation")
    st.write("Generate a confusion matrix and per-class precision, recall and F1-score from the MNIST test set.")
    selected = st.selectbox("Evaluate model", ["CNN", "ANN"])
    if st.button("Run test-set evaluation", type="primary", use_container_width=True):
        try:
            from sklearn.metrics import confusion_matrix, classification_report
            with st.spinner("Loading model and running predictions on 10,000 test images..."):
                x_test, y_test = load_mnist_test()
                model = load_model(selected)
                model_input = x_test.reshape(-1, 784) if selected == "ANN" else x_test[..., np.newaxis]
                probs = model.predict(model_input, batch_size=256, verbose=0)
                y_pred = np.argmax(probs, axis=1)
                cm = confusion_matrix(y_test, y_pred)
                report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            st.success(f"Evaluation complete. Accuracy: {(y_pred == y_test).mean() * 100:.2f}%")
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_title(f"{selected} confusion matrix")
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("True label")
            ax.set_xticks(range(10))
            ax.set_yticks(range(10))
            for i in range(10):
                for j in range(10):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() * .55 else "#111827", fontsize=7)
            fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            rows = []
            for digit in range(10):
                item = report[str(digit)]
                rows.append({
                    "Digit": digit,
                    "Precision": item["precision"],
                    "Recall": item["recall"],
                    "F1-score": item["f1-score"],
                    "Support": int(item["support"]),
                })
            st.markdown("### Per-digit classification report")
            st.dataframe(pd.DataFrame(rows).style.format({
                "Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"
            }), hide_index=True, use_container_width=True)
            st.caption("Rows in the confusion matrix are actual labels; columns are predicted labels.")
        except Exception as exc:
            st.error("Evaluation could not run. Check that TensorFlow and scikit-learn are installed and that the model files are present.")
            st.exception(exc)
    else:
        st.info("Press the button to run evaluation. The first run may download the MNIST test dataset.")

# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------

# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------
elif page == "Digit Prediction":

    st.subheader("Handwritten Digit Recognition")

    st.write(
        "Upload an image containing a single handwritten digit (0–9). "
        "Our deep learning model will predict the digit."
    )

    # Model selection
    model_choice = st.selectbox(
        "Choose Prediction Model",
        ["CNN", "ANN"]
    )

    # Upload image
    uploaded = st.file_uploader(
        "Upload your digit image",
        type=["png", "jpg", "jpeg", "webp"]
    )

    if uploaded is not None:

        try:
            # Preprocess uploaded image
            original, processed = preprocess_uploaded_image(uploaded)

            # Display uploaded and processed images
            left, right = st.columns(2)

            with left:
                st.markdown("**Original Image**")
                st.image(
                    original,
                    use_container_width=True
                )

            with right:
                st.markdown("**Processed Image (28 × 28)**")
                st.image(
                    processed,
                    clamp=True,
                    use_container_width=True
                )

            st.markdown("---")

            # Prediction button
            if st.button(
                "Predict Digit",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("Analyzing your handwritten digit..."):

                    probabilities = predict_digit(
                        processed,
                        model_choice
                    )

                # Get predicted digit
                predicted = int(np.argmax(probabilities))

                # Calculate confidence
                confidence = float(
                    probabilities[predicted] * 100
                )

                # Prediction result
                st.markdown("### Prediction Result")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        label="Predicted Digit",
                        value=predicted
                    )

                with col2:
                    st.metric(
                        label="Model Confidence",
                        value=f"{confidence:.2f}%"
                    )

                # Top 3 predictions
                st.markdown("### Top 3 Predictions")

                top_indices = np.argsort(probabilities)[::-1][:3]

                top_df = pd.DataFrame({
                    "Digit": top_indices,
                    "Confidence": [
                        f"{probabilities[i] * 100:.2f}%"
                        for i in top_indices
                    ]
                })

                st.dataframe(
                    top_df,
                    hide_index=True,
                    use_container_width=True
                )

                st.caption(
                    f"Prediction generated using the {model_choice} model."
                )

        except Exception as exc:

            st.error(
                f"Unable to process this image: {exc}"
            )

    else:

        st.info(
            "Upload a clear image containing one handwritten digit to get started."
        )

# ---------------------------------------------------------------------
# About
# ---------------------------------------------------------------------
elif page == "About":
    st.subheader("About DigitScope AI")
    st.markdown(
        """
        **DigitScope AI** is a deep-learning project that studies handwritten digit recognition
        using the MNIST dataset and compares a fully connected ANN with a CNN.

        **Dataset**
        - 60,000 training images and 10,000 test images.
        - Each image is a 28 × 28 grayscale image.
        - There are 10 classes: digits 0 through 9.

        **Technologies**
        - TensorFlow / Keras for neural networks.
        - NumPy and Pandas for data handling.
        - Matplotlib and Streamlit for visualization and interaction.
        - scikit-learn for evaluation metrics.

        **Important limitation**
        The prediction interface is designed for MNIST-like handwritten digits. Camera photos,
        colored backgrounds, multiple digits, unusual writing styles or off-center digits may need
        more advanced preprocessing or additional training data.
        """
    )
    st.markdown("### Recorded experiment results")
    st.write("ANN: 97.69% test accuracy • CNN: 99.02% test accuracy")
    st.caption("Results shown here are from the evaluation outputs in the provided project notebook.")
