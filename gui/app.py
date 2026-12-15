"""Streamlit interface for the trained models. It only loads the saved models, it never retrains.

Run from the project folder:  streamlit run gui/app.py
"""

import html
import json
from base64 import b64encode
import random
import re
import unicodedata
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from nltk.tokenize import WordPunctTokenizer
from skimage.feature import hog

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
DATASETS = ROOT / "datasets"


# ----------------------------------------------------------------------------------------------
# Preprocessing: the same code as in the notebooks
# ----------------------------------------------------------------------------------------------

# Part B: flower images
IMAGE_SIZE = (64, 64)


def decode_rgb(image_bytes):
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image cannot be decoded.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_rgb(image):
    if image.shape[:2] == IMAGE_SIZE[::-1]:
        return image
    return cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def hsv_histogram(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hue = np.histogram(hsv[..., 0], bins=36, range=(0, 360))[0]
    saturation = np.histogram(hsv[..., 1], bins=16, range=(0, 1))[0]
    value = np.histogram(hsv[..., 2], bins=16, range=(0, 1))[0]
    pixels = image.shape[0] * image.shape[1]
    return np.concatenate([hue, saturation, value]) / pixels


def image_features(images, mode="hog_color"):
    features = []
    for image in images:
        normalized = resize_rgb(image).astype(np.float32) / 255
        if mode == "pixels":
            features.append(normalized.ravel())
            continue
        center = normalized[16:48, 16:48]
        color = np.concatenate([hsv_histogram(normalized), hsv_histogram(center)])
        if mode == "color":
            features.append(color)
            continue
        gray = cv2.cvtColor(normalized, cv2.COLOR_RGB2GRAY)
        shape = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
        features.append(np.concatenate([shape, color]))
    return np.asarray(features, dtype=np.float32)


# Part C: Arabic text
LINK = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MENTION = re.compile(r"(?<!\w)@\w+")
TAG = re.compile(r"<[^>]*>")
ALEF_VARIANTS = str.maketrans("أإآٱ", "اااا")
STOPWORDS = frozenset("في على عن الى من هذا هذه ذلك تلك الذي التي الذين هو هي هم هن انا انت انتم نحن كان كانت يكون تكون".split())
TOKENIZER = WordPunctTokenizer()


def normalize_tweet(text):
    text = unicodedata.normalize("NFKC", html.unescape(text)).lower()
    text = MENTION.sub(" ", LINK.sub(" ", TAG.sub(" ", text)))
    text = text.translate(ALEF_VARIANTS).replace("ـ", "")
    cleaned = []
    for character in text:
        category = unicodedata.category(character)
        if category.startswith("M"):
            continue
        cleaned.append(character if category[0] == "L" or category == "So" else " ")
    return " ".join("".join(cleaned).split())


def tokenize_tweet(text):
    return [token for token in TOKENIZER.tokenize(normalize_tweet(text)) if token not in STOPWORDS]


# ----------------------------------------------------------------------------------------------
# Loading models and data
# ----------------------------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model(filename, modified_ns):
    # the modification time is part of the cache key, so a re-trained model is reloaded
    return joblib.load(MODELS / filename)


def get_models(files):
    """Return {name: model} for the model files that exist."""
    models = {}
    for name, filename in files.items():
        path = MODELS / filename
        if path.is_file():
            models[name] = load_model(filename, path.stat().st_mtime_ns)
    missing = files.keys() - models.keys()
    if missing:
        st.warning(f"Missing models: {', '.join(sorted(missing))}. Run the notebook for this part first.")
    return models


@st.cache_data(show_spinner=False)
def load_csv(relative_path):
    path = REPORTS / relative_path
    return pd.read_csv(path) if path.is_file() else None


@st.cache_data(show_spinner=False)
def load_results(part):
    path = REPORTS / part / "results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def pick_example(table, key, label_column=None):
    """Widgets to choose one test-set row: an optional class filter, a row selector and a random button."""
    rows = table
    if label_column is not None:
        choice = st.selectbox("Filter by true class", ["All classes"] + sorted(table[label_column].unique()),
                              key=f"{key}_filter")
        if choice != "All classes":
            rows = table[table[label_column] == choice]
    positions = list(range(len(rows)))
    if st.session_state.get(f"{key}_pos", 0) >= len(rows):
        st.session_state[f"{key}_pos"] = 0

    def randomize():
        st.session_state[f"{key}_pos"] = random.randrange(len(rows))

    left, right = st.columns([3, 1], vertical_alignment="bottom")
    position = left.selectbox(f"Test example (1 – {len(rows)})", positions, key=f"{key}_pos",
                              format_func=lambda i: f"#{i + 1}")
    right.button("🎲 Random", key=f"{key}_random", on_click=randomize, width="stretch")
    return rows.iloc[position]


def show_scores(part, model_names, metrics):
    results = load_results(part)
    if not results or "test" not in results:
        return
    table = pd.DataFrame(results["test"]).T
    names = [name for name in model_names if name in table.index]
    columns = [m for m in metrics if m in table.columns]
    if names and columns:
        st.caption("Test-set scores from the notebook")
        st.dataframe(table.loc[names, columns].astype(float).round(3), width="stretch")


# ----------------------------------------------------------------------------------------------
# Part A: concrete strength
# ----------------------------------------------------------------------------------------------

CONCRETE_FIELDS = {
    "cement": "Cement (kg/m³)",
    "slag": "Blast furnace slag (kg/m³)",
    "fly_ash": "Fly ash (kg/m³)",
    "water": "Water (kg/m³)",
    "superplasticizer": "Superplasticizer (kg/m³)",
    "coarse_aggregate": "Coarse aggregate (kg/m³)",
    "fine_aggregate": "Fine aggregate (kg/m³)",
    "age_days": "Age (days)",
}


@st.cache_data(show_spinner=False)
def concrete_ranges():
    """Min, median and max of every feature in the dataset, used for the sliders."""
    path = DATASETS / "concrete" / "Concrete_Data.xls"
    if path.is_file():
        data = pd.read_excel(path)
        data.columns = list(CONCRETE_FIELDS) + ["strength_mpa"]
    else:
        data = load_csv("concrete/test_set.csv")
    return {name: (float(data[name].min()), float(data[name].median()), float(data[name].max()))
            for name in CONCRETE_FIELDS}


def concrete_tab():
    st.subheader("Predict the compressive strength of concrete")
    models = get_models({"Linear Regression": "concrete_linear_regression.joblib",
                         "KNN Regressor": "concrete_knn_regressor.joblib"})
    if not models:
        return
    test_set = load_csv("concrete/test_set.csv")
    sources = ["Enter my own mix", "Pick from the test set"] if test_set is not None else ["Enter my own mix"]
    source = st.radio("Input", sources, horizontal=True, key="concrete_source")

    actual = None
    if source == "Pick from the test set":
        row = pick_example(test_set, "concrete")
        values = {name: float(row[name]) for name in CONCRETE_FIELDS}
        actual = float(row["strength_mpa"])
        st.dataframe(pd.DataFrame([values]).rename(columns=CONCRETE_FIELDS), hide_index=True,
                     width="stretch")
    else:
        ranges = concrete_ranges()
        # the values are kept in one dict, so they survive switching between sliders and number boxes
        store = st.session_state.setdefault("concrete_values", {n: r[1] for n, r in ranges.items()})

        def reset():
            store.update({n: r[1] for n, r in ranges.items()})
            for name in CONCRETE_FIELDS:
                for suffix in ("slider", "number"):
                    st.session_state.pop(f"concrete_{name}_{suffix}", None)

        precise = st.toggle("Type exact numbers instead of sliders", key="concrete_precise")
        st.button("Reset to a typical mix (dataset medians)", on_click=reset)
        columns = st.columns(2)
        values = {}
        for i, (name, label) in enumerate(CONCRETE_FIELDS.items()):
            low, median, high = ranges[name]
            column = columns[i % 2]
            if precise:
                st.session_state.pop(f"concrete_{name}_slider", None)
                values[name] = column.number_input(label, min_value=0.0, step=1.0, value=float(store[name]),
                                                   key=f"concrete_{name}_number")
                if not low <= values[name] <= high:
                    column.caption(f"⚠️ outside the training range {low:g} – {high:g}")
            else:
                st.session_state.pop(f"concrete_{name}_number", None)
                start = min(max(float(store[name]), low), high)  # a slider cannot go outside its range
                values[name] = column.slider(label, min_value=low, max_value=high, value=start,
                                             key=f"concrete_{name}_slider")
            store[name] = values[name]
        if values["water"] <= 0:
            st.error("Water must be greater than 0.")
            return
        binder = values["cement"] + values["slag"] + values["fly_ash"]
        if binder > 0:
            st.caption(f"Water / binder ratio: {values['water'] / binder:.2f}  (lower usually means stronger concrete)")

    inputs = pd.DataFrame([values])[list(CONCRETE_FIELDS)]
    st.markdown("#### Predictions")
    columns = st.columns(len(models) + (actual is not None))
    for column, (name, model) in zip(columns, models.items()):
        prediction = float(model.predict(inputs)[0])
        delta = None if actual is None else f"{prediction - actual:+.2f} MPa vs actual"
        column.metric(name, f"{prediction:.2f} MPa", delta=delta, delta_color="off")
    if actual is not None:
        columns[-1].metric("Actual (measured)", f"{actual:.2f} MPa")
    show_scores("concrete", list(models), ["MAE", "RMSE", "R2", "R²"])


# ----------------------------------------------------------------------------------------------
# Part B: flowers
# ----------------------------------------------------------------------------------------------

def show_image(image, caption, max_side=600):
    """Show an RGB array as an embedded JPEG (works without Streamlit's media server)."""
    height, width = image.shape[:2]
    scale = min(1, max_side / max(height, width))
    preview = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                         interpolation=cv2.INTER_AREA) if scale < 1 else image
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    if not ok:
        st.warning("The image could not be displayed.")
        return
    data = b64encode(encoded.tobytes()).decode("ascii")
    st.html(f'<figure style="margin:0;max-width:320px"><img src="data:image/jpeg;base64,{data}" '
            f'alt="{html.escape(caption)}" style="width:100%;height:auto;border-radius:0.5rem">'
            f'<figcaption style="text-align:center;opacity:0.7;font-size:0.9rem">{html.escape(caption)}'
            '</figcaption></figure>')


def flower_tab():
    st.subheader("Classify a flower photo")
    models = get_models({"Logistic Regression": "flowers_logistic_regression.joblib",
                         "KNN": "flowers_knn_classifier.joblib",
                         "K-Means": "flowers_kmeans.joblib"})
    if not models:
        return
    test_set = load_csv("flowers/test_set.csv")
    have_photos = test_set is not None and (DATASETS / "flower_photos").is_dir()
    sources = ["Pick from the test set", "Upload my own photo"] if have_photos else ["Upload my own photo"]
    source = st.radio("Input", sources, horizontal=True, key="flower_source")

    image, actual = None, None
    if source == "Pick from the test set":
        row = pick_example(test_set, "flower", label_column="label")
        actual = row["label"]
        image = decode_rgb((DATASETS / "flower_photos" / row["file"]).read_bytes())
    else:
        uploaded = st.file_uploader("Flower photo (JPG or PNG)", type=["jpg", "jpeg", "png"], key="flower_upload")
        if uploaded is not None:
            try:
                image = decode_rgb(uploaded.getvalue())
            except (ValueError, cv2.error):
                st.error("This file could not be read. Upload a valid JPG or PNG image.")
    if image is None:
        st.info("Choose a photo to see the predictions.")
        return

    left, right = st.columns([1, 1])
    with left:
        show_image(image, "Input photo" + (f" (true class: {actual})" if actual else ""))
    with right:
        # nearest-neighbour upscaling so the 64×64 pixels stay visible
        small = cv2.resize(resize_rgb(image), (320, 320), interpolation=cv2.INTER_NEAREST)
        show_image(small, "What the models see (64×64)")

    st.markdown("#### Predictions")
    probabilities = {}
    columns = st.columns(len(models))
    for column, (name, bundle) in zip(columns, models.items()):
        features = image_features([image], bundle["feature_mode"])
        pipeline = bundle["pipeline"]
        prediction = pipeline.predict(features)[0]
        note = ""
        if "cluster_to_label" in bundle:
            note = f"cluster {prediction} → "
            prediction = bundle["cluster_to_label"][prediction]
        else:
            probabilities[name] = pd.Series(pipeline.predict_proba(features)[0], index=pipeline.classes_)
        mark = "" if actual is None else (" ✅" if prediction == actual else " ❌")
        column.metric(name, f"{prediction.capitalize()}{mark}")
        if note:
            column.caption(note + prediction)
    if probabilities:
        st.caption("Probability of each class")
        st.bar_chart(pd.DataFrame(probabilities), stack=False, height=260)
    show_scores("flowers", list(models) + ["K-Means (mapped)"], ["accuracy", "macro F1"])


# ----------------------------------------------------------------------------------------------
# Part C: Arabic sentiment
# ----------------------------------------------------------------------------------------------

SENTIMENT_AR = {"Positive": "إيجابي", "Negative": "سلبي", "Neutral": "محايد", "Mixed": "مختلط"}
EXAMPLES = ["الخدمة ممتازة جدا وشكرا لكم", "اسوأ تجربة في حياتي، خدمة سيئة",
            "المباراة غدا الساعة الخامسة", "الفيلم جميل لكن النهاية كانت مخيبة"]


def rtl_box(text):
    st.html(f'<div dir="rtl" style="text-align:right;font-size:1.15rem;padding:0.75rem 1rem;'
            f'border-radius:0.5rem;background:rgba(128,128,128,0.12)">{html.escape(text)}</div>')


def sentiment_tab():
    st.subheader("Detect the sentiment of Arabic text")
    models = get_models({"Logistic Regression": "sentiment_logistic_regression.joblib",
                         "Linear SVM": "sentiment_linear_svm.joblib"})
    if not models:
        return
    test_set = load_csv("sentiment/test_set.csv")
    sources = ["Write my own text", "Pick from the test set"] if test_set is not None else ["Write my own text"]
    source = st.radio("Input", sources, horizontal=True, key="sentiment_source")

    actual = None
    if source == "Pick from the test set":
        row = pick_example(test_set, "tweet", label_column="Sentiment_label")
        text, actual = row["Tweet_text"], row["Sentiment_label"]
        rtl_box(text)
        st.caption(f"True label: **{actual}** ({SENTIMENT_AR[actual]})")
    else:
        def use_example():
            st.session_state["arabic_text"] = st.session_state["sentiment_example"]

        st.selectbox("Start from an example (optional)", EXAMPLES, index=None, key="sentiment_example",
                     on_change=use_example, placeholder="Choose an example sentence")
        text = st.text_area("Arabic text", placeholder="اكتب النص هنا", max_chars=5000, key="arabic_text")
    if not text or not text.strip():
        st.info("Write or choose a text to see the predictions.")
        return

    tokens = tokenize_tweet(text)
    with st.expander("Text after cleaning"):
        rtl_box(" ".join(tokens) if tokens else "(nothing left)")
    if not tokens:
        st.error("Nothing is left after cleaning. Write Arabic words or emoji.")
        return
    cleaned = [" ".join(tokens)]
    first = next(iter(models.values()))
    if first.named_steps["tfidf"].transform(cleaned).nnz == 0:
        st.warning("None of these words are in the model vocabulary, so the prediction is not meaningful.")

    st.markdown("#### Predictions")
    columns = st.columns(len(models))
    for column, (name, pipeline) in zip(columns, models.items()):
        prediction = pipeline.predict(cleaned)[0]
        mark = "" if actual is None else (" ✅" if prediction == actual else " ❌")
        column.metric(name, f"{prediction}{mark}")
        column.caption(SENTIMENT_AR[prediction])
    if "Logistic Regression" in models:
        lr = models["Logistic Regression"]
        st.caption("Logistic Regression: probability of each class")
        st.bar_chart(pd.Series(lr.predict_proba(cleaned)[0], index=lr.classes_, name="probability"), height=240)
    show_scores("sentiment", list(models), ["accuracy", "macro F1"])


# ----------------------------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Machine Learning Project", page_icon="🤖", layout="wide")
    st.html("<style>.st-key-arabic_text textarea {direction: rtl; text-align: right; font-size: 1.1rem;}</style>")
    with st.sidebar:
        st.title("🤖 ML Project")
        st.markdown(
            "**How to use**\n"
            "1. Choose a tab.\n"
            "2. Pick an example from the **test set** (data the models never saw during training), "
            "or enter your own input.\n"
            "3. The predictions of all the models appear right away, side by side.\n\n"
            "The app only **loads** the saved models. It never retrains them."
        )
        st.caption("Models are created by running the notebooks in part_a / part_b / part_c.")
    concrete, flowers, sentiment = st.tabs(["🧱 Concrete strength", "🌼 Flower classification", "💬 Arabic sentiment"])
    with concrete:
        concrete_tab()
    with flowers:
        flower_tab()
    with sentiment:
        sentiment_tab()


if __name__ == "__main__":
    main()
