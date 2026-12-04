import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path


# Keep this function defined before loading the Joblib file.
# The notebook's FunctionTransformer stores a reference to this function.
def engineer_features(X):
    """Recreate the four engineered features used during model training."""
    X = np.asarray(X, dtype=float)
    sepal_len = X[:, 0]
    sepal_wid = X[:, 1]
    petal_len = X[:, 2]
    petal_wid = X[:, 3]

    return np.column_stack(
        [
            petal_len / sepal_len,  # Petal_Sepal_Length_Ratio
            petal_len * petal_wid,  # Petal_Length * Petal_Width
            petal_wid,              # Petal_Width
            petal_wid / sepal_wid,  # Petal_Sepal_Width_Ratio
        ]
    )


st.set_page_config(
    page_title="Iris Species Classifier",
    page_icon="🌿",
    layout="centered",
)

RAW_FEATURES = [
    "Sepal_Length",
    "Sepal_Width",
    "Petal_Length",
    "Petal_Width",
]

CLASS_NAMES = {
    0: "Iris setosa",
    1: "Iris versicolor",
    2: "Iris virginica",
}

SPECIES_DETAILS = {
    0: "Setosa is typically the easiest of the three species to distinguish.",
    1: "Versicolor can overlap in measurements with Virginica.",
    2: "Virginica can overlap in measurements with Versicolor.",
}

FLOWER_IMAGES = {
    0: {
        "url": "https://upload.wikimedia.org/wikipedia/commons/d/d9/Wild_iris_flower_iris_setosa.jpg",
        "credit": "U.S. Fish and Wildlife Service · Public domain",
        "source": "https://commons.wikimedia.org/wiki/File:Wild_iris_flower_iris_setosa.jpg",
    },
    1: {
        "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7a/Iris_versicolor.jpg/960px-Iris_versicolor.jpg",
        "credit": "Nichole Ouellette · CC BY-SA 4.0",
        "source": "https://commons.wikimedia.org/wiki/File:Iris_versicolor.jpg",
    },
    2: {
        "url": "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9f/Iris_virginica.jpg/960px-Iris_virginica.jpg",
        "credit": "Frank Mayfield · CC BY-SA 2.0",
        "source": "https://commons.wikimedia.org/wiki/File:Iris_virginica.jpg",
    },
}

OBSERVED_RANGES = {
    "Sepal length": (4.3, 7.9),
    "Sepal width": (2.0, 4.4),
    "Petal length": (1.0, 6.9),
    "Petal width": (0.1, 2.5),
}

MODEL_PATH = Path(__file__).resolve().parent / "final_iris_pipeline.joblib"
TRAINING_ROWS = 111  # 75% of the 149 deduplicated rows in the notebook's split.


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Place final_iris_pipeline.joblib in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp { background: #F6F8F5; color: #23352E; }
    [data-testid="stHeader"] { background: rgba(246,248,245,0.92); }
    .block-container { max-width: 900px; padding-top: 2.2rem; padding-bottom: 3rem; }
    h1, h2, h3 { color: #203A31 !important; letter-spacing: -0.035em; }
    .eyebrow { color: #52796F; text-transform: uppercase; letter-spacing: .16em;
               font-size: .76rem; font-weight: 800; margin-bottom: .5rem; }
    .subtitle { color: #63736B; font-size: 1.02rem; line-height: 1.65;
                margin-top: -.35rem; margin-bottom: 1.5rem; }
    [data-testid="stForm"] { background: #FFFFFF; border: 1px solid #E1E9E2;
        border-radius: 18px; padding: 1.25rem 1.35rem 1rem 1.35rem; }
    [data-testid="stNumberInput"] label { color: #344A40; font-weight: 600; }
    [data-testid="stNumberInput"] input { background: #FBFCFA; border-radius: 10px; }
    div[data-testid="stFormSubmitButton"] > button {
        background: #52796F; color: #FFFFFF; border: 1px solid #52796F;
        border-radius: 10px; font-weight: 700; min-height: 2.8rem;
    }
    div[data-testid="stFormSubmitButton"] > button:hover {
        background: #3F655B; border-color: #3F655B; color: #FFFFFF;
    }
    .result-card { background: #FFFFFF; border: 1px solid #E1E9E2;
                   border-radius: 18px; padding: 1.3rem 1.4rem; }
    .small-note { color: #6B7B72; font-size: .84rem; line-height: 1.5; }
    [data-testid="stMetric"] { background: #F0F5F0; border: 1px solid #DFE9DF;
                                border-radius: 13px; padding: .85rem 1rem; }
    [data-testid="stProgressBar"] > div > div { background-color: #6B9080; }
    hr { border-color: #E1E9E2; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="eyebrow">Gen AI Assignment</div>',
    unsafe_allow_html=True,
)
st.title("Iris Species Classifier")

try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

st.markdown("### Flower measurements")
st.caption("Enter measurements in centimetres (cm). All four values must be positive.")
import sklearn
import joblib

st.write("Scikit-learn version:", sklearn.__version__)
st.write("Joblib version:", joblib.__version__)
with st.form("iris_input_form"):
    left, right = st.columns(2)
    with left:
        sepal_length = st.number_input(
            "Sepal length (cm)", min_value=0.1, max_value=10.0,
            value=5.8, step=0.1, format="%.2f"
        )
        petal_length = st.number_input(
                    "Petal length (cm)", min_value=0.1, max_value=10.0,
                    value=3.7, step=0.1, format="%.2f"
        )
    with right:
        sepal_width = st.number_input(
            "Sepal width (cm)", min_value=0.1, max_value=10.0,
            value=3.0, step=0.1, format="%.2f"
        )
        petal_width = st.number_input(
            "Petal width (cm)", min_value=0.1, max_value=10.0,
            value=1.2, step=0.1, format="%.2f"
        )
    submitted = st.form_submit_button("Classify flower", use_container_width=True)

if submitted:
    values = [sepal_length, sepal_width, petal_length, petal_width]
    raw_sample = pd.DataFrame([values], columns=RAW_FEATURES, dtype=float)
    raw_values = raw_sample.to_numpy(dtype=float)

    if not np.isfinite(raw_values).all() or (raw_values <= 0).any():
        st.error("Enter four finite, positive measurements.")
    else:
        outside = [
            f"{label} ({value:.2f} cm; observed {low:.1f}–{high:.1f} cm)"
            for (label, (low, high)), value in zip(OBSERVED_RANGES.items(), values)
            if value < low or value > high
        ]
        if outside:
            st.warning(
                "One or more measurements are outside the ranges observed in the "
                "training dataset. A prediction is still produced, but may be less "
                "reliable: " + "; ".join(outside)
            )

        try:
            predicted_class = int(model.predict(raw_sample)[0])
            probabilities = model.predict_proba(raw_sample)[0]
            classes = model.named_steps["classifier"].classes_
            probability_by_class = {
                int(class_id): float(probability)
                for class_id, probability in zip(classes, probabilities)
            }
            confidence = probability_by_class[predicted_class]
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.stop()

        st.markdown("---")
        st.markdown("### Prediction")
        result_col, image_col = st.columns([1.05, 0.95], gap="large")

        with result_col:
            st.markdown('<div class="eyebrow">Predicted species</div>', unsafe_allow_html=True)
            st.markdown(f"## {CLASS_NAMES[predicted_class]}")
            st.metric("Model confidence", f"{confidence * 100:.1f}%")
            st.markdown(
                f'<p class="small-note">{SPECIES_DETAILS[predicted_class]}</p>',
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with image_col:
            image_info = FLOWER_IMAGES[predicted_class]
            st.image(image_info["url"], use_container_width=True)
            st.caption(
                f'{CLASS_NAMES[predicted_class]} · Photo: {image_info["credit"]} '
                f'([source]({image_info["source"]}))'
            )

        st.markdown("### Class probability scores")
        st.caption(
            "Random Forest class probabilities are based on tree votes; they are "
            "not calibrated probabilities."
        )
        for class_id in sorted(probability_by_class):
            probability = probability_by_class[class_id]
            st.markdown(f"**{CLASS_NAMES[class_id]}** — {probability * 100:.1f}%")
            st.progress(probability)

st.markdown("---")
st.markdown(
    f'<p class="small-note">Model: Random Forest · </p>',
    unsafe_allow_html=True,
)
