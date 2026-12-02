from pathlib import Path
import re

import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


DATA_PATH = Path(__file__).parent / "spam.csv"


def preprocess_text(text: str, stop_words: set[str], stemmer: PorterStemmer) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(
        stemmer.stem(word) for word in text.split() if word not in stop_words
    )


@st.cache_resource
def train_model():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Training data not found: {DATA_PATH}. Keep spam.csv next to app.py."
        )

    try:
        data = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    except UnicodeDecodeError:
        data = pd.read_csv(DATA_PATH, encoding="latin-1")

    required_columns = {"label", "message"}
    if not required_columns.issubset(data.columns):
        raise ValueError("spam.csv must contain 'label' and 'message' columns.")

    data = data.dropna(subset=["label", "message"]).copy()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data["message"] = data["message"].astype(str).str.strip()
    data = data[data["message"].ne("")].drop_duplicates().reset_index(drop=True)

    if not data["label"].isin(["ham", "spam"]).all():
        raise ValueError("The label column may contain only 'ham' and 'spam'.")

    data["target"] = data["label"].map({"ham": 0, "spam": 1})
    class_counts = data["target"].value_counts()
    if len(class_counts) != 2 or class_counts.min() < 2:
        raise ValueError("Training data needs at least two examples of each label.")

    if not nltk.download("stopwords", quiet=True):
        raise RuntimeError(
            "Could not download the NLTK stopwords corpus. Check network access "
            "and restart the app."
        )
    stop_words = set(stopwords.words("english")) - {"no", "not", "nor"}
    stemmer = PorterStemmer()
    cleaned_messages = [
        preprocess_text(message, stop_words, stemmer) for message in data["message"]
    ]
    labels = data["target"]

    classifiers = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": LinearSVC(random_state=42),
    }
    folds = min(3, int(class_counts.min()))
    cross_validation = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)

    scores = {
        name: cross_val_score(
            Pipeline([("tfidf", TfidfVectorizer()), ("model", classifier)]),
            cleaned_messages,
            labels,
            cv=cross_validation,
            scoring="f1",
        ).mean()
        for name, classifier in classifiers.items()
    }
    best_name = max(scores, key=scores.get)
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("model", classifiers[best_name]),
        ]
    )
    model.fit(cleaned_messages, labels)
    return model, best_name, scores[best_name], stop_words, stemmer, len(data)


st.set_page_config(page_title="Spam Message Detector", page_icon="📨")
st.title("Spam Message Detector")
st.write("Enter a text message to check whether it looks like spam.")

model, model_name, cv_f1, stop_words, stemmer, training_rows = train_model()

with st.sidebar:
    st.subheader("Model information")
    st.write(f"Selected model: **{model_name}**")
    st.write(f"Training examples: **{training_rows}**")
    st.write(f"Cross-validation F1: **{cv_f1:.2f}**")
    st.warning(
        "The bundled dataset has only 22 examples. This is an educational demo, "
        "not a reliable production spam filter."
    )

with st.form("message_form"):
    message = st.text_area("Message", placeholder="Type or paste a message...")
    submitted = st.form_submit_button("Check message")

if submitted:
    if not message.strip():
        st.warning("Enter a message before checking it.")
    else:
        cleaned_message = preprocess_text(message, stop_words, stemmer)
        prediction = model.predict([cleaned_message])[0]
        if prediction == 1:
            st.error("This message looks like **spam**.")
        else:
            st.success("This message looks like **ham** (not spam).")
