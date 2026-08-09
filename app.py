import os
import json
import re

import joblib
import numpy as np
import streamlit as st

from scipy.sparse import hstack


# ============================================================
# Page configuration
# ============================================================

st.set_page_config(
    page_title="Smart MCQ Solver",
    page_icon="🧠",
    layout="centered",
)


# ============================================================
# Configuration
# ============================================================

ARTIFACT_DIR = "mcq_deployment_artifacts"

OPTIONS = ["A", "B", "C", "D", "E"]


# ============================================================
# Prompt preprocessing
# ============================================================

LEADING_SCAFFOLD = re.compile(
    r"^(Pick the best possible answer:\s*|"
    r"Determine the correct option:\s*|"
    r"Select the most accurate option:\s*|"
    r"Select the correct option:\s*|"
    r"Identify the correct statement:\s*|"
    r"Choose the correct answer:\s*|"
    r"Based on the given context,?\s*|"
    r"Which of the following is correct\?\s*)",
    re.I,
)

TRAILING_SCAFFOLD = re.compile(
    r"\s*(among the listed options\.?|carefully\.?|"
    r"from the given choices\.?|based on the given context\.?|"
    r"from the following choices\.?)\s*$",
    re.I,
)


def normalize_ws(text):
    return re.sub(
        r"\s+",
        " ",
        str(text),
    ).strip()


def core_prompt(text):
    t = normalize_ws(text)

    t = LEADING_SCAFFOLD.sub(
        "",
        t,
    )

    t = TRAILING_SCAFFOLD.sub(
        "",
        t,
    )

    return normalize_ws(t)


def view_full(question, options):

    return (
        f"Question: {question}\n\n"
        f"A. {options['A']}\n"
        f"B. {options['B']}\n"
        f"C. {options['C']}\n"
        f"D. {options['D']}\n"
        f"E. {options['E']}"
    )


def view_core(question, options):

    return (
        f"Question: {core_prompt(question)}\n\n"
        f"A. {options['A']}\n"
        f"B. {options['B']}\n"
        f"C. {options['C']}\n"
        f"D. {options['D']}\n"
        f"E. {options['E']}"
    )


def view_concat(question, options):

    return " ".join(
        [core_prompt(question)]
        + [
            str(options[o])
            for o in OPTIONS
        ]
    )


# ============================================================
# Load configuration
# ============================================================

@st.cache_data
def load_config():

    with open(
        os.path.join(
            ARTIFACT_DIR,
            "deployment_config.json",
        ),
        "r",
    ) as f:

        return json.load(f)


# ============================================================
# Load TF-IDF and Pairwise artifacts
# ============================================================

@st.cache_resource
def load_models():

    config = load_config()

    tfidf_models = {}

    for name in config["tfidf_models"]:

        path = os.path.join(
            ARTIFACT_DIR,
            f"{name}.joblib",
        )

        tfidf_models[name] = joblib.load(
            path
        )


    pairwise = joblib.load(
        os.path.join(
            ARTIFACT_DIR,
            "pairwise.joblib",
        )
    )


    return (
        config,
        tfidf_models,
        pairwise,
    )


# ============================================================
# Load Cross-Encoder
# ============================================================

@st.cache_resource
def load_cross_encoder():

    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification,
    )


    config = load_config()

    model_name = config[
        "cross_encoder_model"
    ]


    tokenizer = (
        AutoTokenizer.from_pretrained(
            model_name
        )
    )

    model = (
        AutoModelForSequenceClassification.from_pretrained(
            model_name
        )
    )

    model.eval()


    return tokenizer, model


# ============================================================
# TF-IDF prediction
# ============================================================

def predict_single_tfidf(
    artifact,
    text,
):

    word_vec = artifact[
        "word_vectorizer"
    ]

    char_vec = artifact[
        "char_vectorizer"
    ]

    clf = artifact[
        "classifier"
    ]


    Xw = word_vec.transform(
        [text]
    )


    if char_vec is not None:

        Xc = char_vec.transform(
            [text]
        )

        X = hstack(
            [Xw, Xc]
        ).tocsr()

    else:

        X = Xw


    return clf.predict_proba(
        X
    )[0]


def predict_tfidf(
    question,
    options,
    tfidf_models,
):

    texts = {

        "text_full": view_full(
            question,
            options,
        ),

        "text_core": view_core(
            question,
            options,
        ),

        "text_concat": view_concat(
            question,
            options,
        ),
    }


    # Five base TF-IDF configurations
    base_names = [
        "ref_full_w12",
        "full_w12_C2",
        "full_w13_char",
        "core_w12_char",
        "concat_char",
    ]


    base_predictions = []


    for name in base_names:

        artifact = tfidf_models[
            name
        ]

        text = texts[
            artifact["text_column"]
        ]

        p = predict_single_tfidf(
            artifact,
            text,
        )

        base_predictions.append(
            p
        )


    # Average five base models
    base_tfidf = np.mean(
        np.stack(
            base_predictions,
            axis=0,
        ),
        axis=0,
    )


    # Best-Hyperparameter model
    best_hp = tfidf_models[
        "best_hp"
    ]

    best_hp_text = texts[
        best_hp["text_column"]
    ]

    best_hp_p = predict_single_tfidf(
        best_hp,
        best_hp_text,
    )


    # Exact notebook construction:
    # 50% base TF-IDF ensemble
    # 50% best-HP model
    final = np.mean(
        np.stack(
            [
                base_tfidf,
                best_hp_p,
            ],
            axis=0,
        ),
        axis=0,
    )


    return final


# ============================================================
# Pairwise prediction
# ============================================================

def predict_pairwise(
    question,
    options,
    pairwise,
):

    cp = core_prompt(
        question
    )


    pair_texts = [
        f"{cp} [SEP] {options[o]}"
        for o in OPTIONS
    ]


    word_vec = pairwise[
        "word_vectorizer"
    ]

    char_vec = pairwise[
        "char_vectorizer"
    ]

    clf = pairwise[
        "classifier"
    ]


    Xw = word_vec.transform(
        pair_texts
    )

    Xc = char_vec.transform(
        pair_texts
    )


    X = hstack(
        [Xw, Xc]
    ).tocsr()


    scores = clf.predict_proba(
        X
    )[:, 1]


    # Exact notebook normalization
    probabilities = (
        scores
        / np.clip(
            scores.sum(),
            1e-12,
            None,
        )
    )


    return probabilities


# ============================================================
# Cross-Encoder prediction
# ============================================================

def predict_cross_encoder(
    question,
    options,
    tokenizer,
    model,
):

    import torch


    cp = core_prompt(
        question
    )


    sentence1 = [
        cp
    ] * 5

    sentence2 = [
        options[o]
        for o in OPTIONS
    ]


    encoded = tokenizer(
        sentence1,
        sentence2,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )


    with torch.no_grad():

        output = model(
            **encoded
        )

        logits = output.logits


        if logits.shape[-1] == 1:

            scores = (
                logits
                .squeeze(-1)
                .cpu()
                .numpy()
            )

        else:

            scores = (
                logits[:, 1]
                .cpu()
                .numpy()
            )


    # Softmax normalization
    scores = (
        scores
        - scores.max()
    )

    exp_scores = np.exp(
        scores
    )

    probabilities = (
        exp_scores
        / np.clip(
            exp_scores.sum(),
            1e-12,
            None,
        )
    )


    return probabilities


# ============================================================
# Final ensemble prediction
# ============================================================

def predict_mcq(
    question,
    options,
):

    config, tfidf_models, pairwise = (
        load_models()
    )


    tokenizer, cross_encoder = (
        load_cross_encoder()
    )


    tfidf_probs = predict_tfidf(
        question,
        options,
        tfidf_models,
    )


    pair_probs = predict_pairwise(
        question,
        options,
        pairwise,
    )


    cross_probs = (
        predict_cross_encoder(
            question,
            options,
            tokenizer,
            cross_encoder,
        )
    )


    final_probs = (
        config["tfidf_ensemble_weight"]
        * tfidf_probs

        + config["pairwise_weight"]
        * pair_probs

        + config["cross_encoder_weight"]
        * cross_probs
    )


    final_probs = (
        final_probs
        / np.clip(
            final_probs.sum(),
            1e-12,
            None,
        )
    )


    return {
        "tfidf": tfidf_probs,
        "pairwise": pair_probs,
        "cross_encoder": cross_probs,
        "final": final_probs,
    }


# ============================================================
# Streamlit UI
# ============================================================

st.title(
    "🧠 Smart MCQ Solver"
)

st.write(
    "Enter a multiple-choice question "
    "and the five answer options. "
    "The ensemble ranks the most likely answers."
)


st.info(
    "Model: TF-IDF + Logistic Regression, "
    "Pairwise TF-IDF + Logistic Regression, "
    "and Cross-Encoder ensemble."
)


st.subheader(
    "Question"
)

question = st.text_area(
    "Enter your question",
    height=120,
    placeholder=(
        "Example: What is the capital of France?"
    ),
)


st.subheader(
    "Answer Options"
)


option_a = st.text_input(
    "A",
)

option_b = st.text_input(
    "B",
)

option_c = st.text_input(
    "C",
)

option_d = st.text_input(
    "D",
)

option_e = st.text_input(
    "E",
)


if st.button(
    "Predict Answer",
    type="primary",
):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

        st.stop()


    options = {
        "A": option_a.strip(),
        "B": option_b.strip(),
        "C": option_c.strip(),
        "D": option_d.strip(),
        "E": option_e.strip(),
    }


    missing = [
        letter
        for letter in OPTIONS
        if not options[letter]
    ]


    if missing:

        st.warning(
            "Please provide all five "
            "answer options."
        )

        st.stop()


    with st.spinner(
        "Running the ensemble..."
    ):

        results = predict_mcq(
            question,
            options,
        )


    final_probs = results[
        "final"
    ]


    order = np.argsort(
        final_probs
    )[::-1]


    # --------------------------------------------------------
    # Top prediction
    # --------------------------------------------------------

    best_idx = order[0]

    best_label = OPTIONS[
        best_idx
    ]

    best_answer = options[
        best_label
    ]

    best_confidence = (
        final_probs[best_idx]
        * 100
    )


    st.divider()

    st.subheader(
        "Predicted Answer"
    )


    st.success(
        f"Option {best_label}: "
        f"{best_answer}"
    )


    st.write(
        f"Ensemble confidence: "
        f"**{best_confidence:.2f}%**"
    )


    # --------------------------------------------------------
    # Top 3
    # --------------------------------------------------------

    st.subheader(
        "Top 3 Predictions"
    )


    medals = [
        "🥇",
        "🥈",
        "🥉",
    ]


    for rank, idx in enumerate(
        order[:3]
    ):

        label = OPTIONS[
            idx
        ]

        probability = (
            final_probs[idx]
        )

        st.markdown(
            f"### {medals[rank]} "
            f"Option {label}"
        )

        st.write(
            options[label]
        )

        st.write(
            f"Confidence: "
            f"**{probability * 100:.2f}%**"
        )

        st.progress(
            float(probability)
        )


    # --------------------------------------------------------
    # Model details
    # --------------------------------------------------------

    with st.expander(
        "View model scores"
    ):

        for model_name, probs in [
            (
                "TF-IDF Ensemble",
                results["tfidf"],
            ),
            (
                "Pairwise TF-IDF",
                results["pairwise"],
            ),
            (
                "Cross-Encoder",
                results["cross_encoder"],
            ),
        ]:

            st.write(
                f"**{model_name}**"
            )

            model_order = np.argsort(
                probs
            )[::-1]


            for idx in model_order:

                st.write(
                    f"Option "
                    f"{OPTIONS[idx]}: "
                    f"{probs[idx] * 100:.2f}%"
                )


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:

    st.header(
        "About the Model"
    )

    st.write(
        "This application uses an ensemble "
        "of three components."
    )


    st.write(
        "**TF-IDF + Logistic Regression**"
    )

    st.write(
        "Weight: 10%"
    )


    st.write(
        "**Pairwise TF-IDF + Logistic Regression**"
    )

    st.write(
        "Weight: 80%"
    )


    st.write(
        "**Cross-Encoder**"
    )

    st.write(
        "Weight: 10%"
    )


    st.divider()


    st.caption(
        "The model was developed for the "
        "Smart MCQ Solver Kaggle competition."
    )

    st.caption(
        "Predictions are most reliable for "
        "questions similar to the competition "
        "data."
    )