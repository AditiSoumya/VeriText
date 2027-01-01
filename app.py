import streamlit as st
import numpy as np
import re
import nltk

from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
from tensorflow.keras.models import load_model


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="VeriText | AI Text Detector",
    page_icon="🔍",
    layout="centered"
)


# ---------------- CUSTOM STYLING ----------------

st.title("🔍 VeriText")
st.subheader("AI-Generated Text Detection System")

st.write(
    "Analyse your text and explore whether it is "
    "human-written or AI-generated."
)

st.divider()


# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_models():

    lstm = load_model("models/lstm_model.keras")

    word2vec = Word2Vec.load("models/word2vec.model")

    return lstm, word2vec


# ---------------- TEXT PREPROCESSING ----------------

def clean_text(text):

    text = re.sub(r'\\n', ' ', text)
    text = re.sub(r'\\', '', text)
    text = re.sub(r'\.{3}', '', text)
    text = re.sub(r'[".,:!]', '', text)
    text = re.sub(r"(?<!\w)\'|\'(?!\w)", '', text)
    text = re.sub(r'\s+', ' ', text)

    return text


def preprocess_text(text):

    return text.lower()


# ---------------- TEXT VECTORISATION ----------------

def get_text_vector(tokens, word2vec):

    valid_tokens = [
        word for word in tokens
        if word in word2vec.wv
    ]

    if not valid_tokens:
        return np.zeros(word2vec.vector_size)

    vector = np.mean(
        [word2vec.wv[word] for word in valid_tokens],
        axis=0
    )

    return vector


# ---------------- PREDICTION ----------------

def predict_text(text, lstm, word2vec):

    text = clean_text(text)
    text = preprocess_text(text)

    tokens = word_tokenize(text)

    vector = get_text_vector(tokens, word2vec)

    input_data = np.array(vector).reshape(1, 1, 100)

    prediction = lstm.predict(input_data, verbose=0)[0][0]

    if prediction >= 0.5:
        label = "AI Generated"
        confidence = float(prediction) * 100
    else:
        label = "Human Written"
        confidence = (1 - float(prediction)) * 100

    return label, confidence


# ---------------- USER INTERFACE ----------------

user_text = st.text_area(
    "Enter your text below:",
    height=220,
    placeholder="Paste your paragraph here..."
)

if st.button("Analyse Text", use_container_width=True):

    if not user_text.strip():

        st.warning("Please enter some text first.")

    else:

        try:

            with st.spinner("Analysing your text..."):

                nltk.download("punkt", quiet=True)
                nltk.download("punkt_tab", quiet=True)

                lstm, word2vec = load_models()

                label, confidence = predict_text(
                    user_text,
                    lstm,
                    word2vec
                )

            st.divider()

            st.subheader("Analysis Result")

            if label == "AI Generated":

                st.error("🤖 AI Generated Text")

            else:

                st.success("✍️ Human Written Text")

            st.metric(
                "Model Prediction Score",
                f"{confidence:.2f}%"
            )

            st.progress(int(confidence))

            st.caption(
                "This score represents the model's prediction "
                "confidence, not a guaranteed probability of authorship."
            )

        except Exception as e:

            st.error(f"An error occurred: {e}")


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "VeriText | AI-Generated Text Detection using Word2Vec and LSTM"
)
