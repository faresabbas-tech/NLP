import json, pickle, re
import numpy as np
import streamlit as st
import torch, torch.nn as nn
import nltk, emoji, contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

SAVE_DIR = "saved_models"
st.set_page_config(page_title="COVID Tweet Sentiment", page_icon="💬")

for p in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(p, quiet=True)
STOP = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
LEM = WordNetLemmatizer()


def preprocess_text(text):
    # Must match the notebook's preprocess_text exactly
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = contractions.fix(text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [t for t in text.split() if t not in STOP]
    return " ".join(LEM.lemmatize(t) for t in tokens)


def light_clean(text):
    text = re.sub(r"http\S+|www\.\S+", "", str(text))
    text = re.sub(r"@\w+", "@user", text)
    return re.sub(r"\s+", " ", text).strip()


class SeqClassifier(nn.Module):
    # Must match the notebook's SeqClassifier exactly
    def __init__(self, vocab_size, rnn_type="lstm", emb_dim=128, hidden=64, bidirectional=False, num_classes=3, dropout=0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.rnn = {"rnn": nn.RNN, "lstm": nn.LSTM}[rnn_type](emb_dim, hidden, batch_first=True, bidirectional=bidirectional)
        out_dim = hidden * (2 if bidirectional else 1)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(out_dim, 32)
        self.fc2 = nn.Linear(32, num_classes)
        self.rnn_type, self.bi = rnn_type, bidirectional

    def forward(self, x):
        lengths = (x != 0).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        if self.rnn_type == "lstm":
            h = h[0]
        h = torch.cat([h[-2], h[-1]], dim=1) if self.bi else h[-1]
        return self.fc2(self.drop(torch.relu(self.fc1(self.drop(h)))))


@st.cache_resource
def load_label_encoder():
    return pickle.load(open(f"{SAVE_DIR}/label_encoder.pkl", "rb"))


@st.cache_resource
def load_seq_model(name):
    cfg = json.load(open(f"{SAVE_DIR}/sequence_config.json"))
    model = SeqClassifier(len(cfg["vocab"]), **cfg[f"{name}_cfg"])
    model.load_state_dict(torch.load(f"{SAVE_DIR}/{name}_model.pt", map_location="cpu"))
    return model.eval(), cfg


@st.cache_resource
def load_bert():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    path = f"{SAVE_DIR}/bert_sentiment_model"
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).eval()


def predict_seq(name, text):
    model, cfg = load_seq_model(name)
    ids = [cfg["vocab"].get(w, 1) for w in preprocess_text(text).split()][: cfg["max_len"]]
    x = np.zeros((1, cfg["max_len"]), dtype=np.int64)
    x[0, : len(ids)] = ids
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(x)), dim=-1)[0].numpy()


def predict_bert(text):
    tok, model = load_bert()
    enc = tok(light_clean(text), return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        return torch.softmax(model(**enc).logits, dim=-1)[0].numpy()


st.title("💬 COVID-19 Tweet Sentiment Analyzer")
st.caption("LSTM/RNN and DistilBERT models trained on the COVID-19 NLP dataset")

text = st.text_area("Enter a tweet or any text", height=140, placeholder="Type something here...")
choice = st.selectbox("Choose a model", ["BERT / DistilBERT", "LSTM / BiLSTM", "Simple RNN"])

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        le = load_label_encoder()
        try:
            with st.spinner("Predicting..."):
                if choice.startswith("BERT"):
                    probs = predict_bert(text)
                elif choice.startswith("LSTM"):
                    probs = predict_seq("lstm", text)
                else:
                    probs = predict_seq("rnn", text)
        except Exception as e:
            st.error(f"Could not load or run the model. Check the '{SAVE_DIR}' folder. Details: {e}")
            st.stop()

        idx = int(np.argmax(probs))
        label = le.classes_[idx]
        icon = {"Positive": "🟢", "Negative": "🔴", "Neutral": "🟡"}.get(label, "")
        st.subheader(f"Predicted sentiment: {icon} {label}")
        st.metric("Confidence", f"{probs[idx] * 100:.2f}%")
        st.write("Class probabilities")
        st.bar_chart({c: float(p) for c, p in zip(le.classes_, probs)})
