import streamlit as st
import torch
import torch.nn.functional as F
import pickle
import numpy as np
import re
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from groq import Groq
import os



# ========== Setup ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

nltk.download('stopwords')
nltk.download('wordnet')
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# ========== Groq Setup ==========
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY)

# ========== Tokenizer ==========
class SimpleTokenizer:
    def __init__(self, texts):
        tokens = set()
        for text in texts:
            tokens.update(text.split())
        self.word2idx = {word: idx + 2 for idx, word in enumerate(sorted(tokens))}
        self.word2idx["<PAD>"] = 0
        self.word2idx["<UNK>"] = 1
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}

    def encode(self, text, max_len=30):
        tokens = text.split()
        ids = [self.word2idx.get(t, 1) for t in tokens][:max_len]
        ids += [0] * (max_len - len(ids))
        return ids

# ========== Load Tokenizer & Label Encoder ==========
with open(r"C:\Users\srikar\OneDrive\Desktop\nlp\tokenizer (1).pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open(r"C:\Users\srikar\OneDrive\Desktop\nlp\label_encoder (1).pkl", "rb") as f:
    label_encoder = pickle.load(f)

# ========== Model ==========
class TransformerClassifier(torch.nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, ff_dim, num_classes, max_len):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = torch.nn.Parameter(torch.randn(1, max_len, embed_dim))
        encoder_layer = torch.nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim)
        self.transformer = torch.nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = torch.nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        embed = self.embedding(x) + self.pos_embedding[:, :x.size(1), :]
        transformed = self.transformer(embed)
        pooled = transformed.mean(dim=1)
        return self.fc(pooled)

# ========== Load Trained Model ==========
model = TransformerClassifier(
    vocab_size=len(tokenizer.word2idx),
    embed_dim=64,
    num_heads=4,
    ff_dim=128,
    num_classes=len(label_encoder.classes_),
    max_len=30
).to(device)

model.load_state_dict(torch.load(r"C:\Users\srikar\OneDrive\Desktop\nlp\disease3_model.pt", map_location=device))
model.eval()

# ========== Helper Functions ==========
def get_synonyms(word):
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonym = lemma.name().replace("_", " ")
            if synonym != word:
                synonyms.add(synonym)
    return list(synonyms)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s,]", "", text)
    words = text.split()
    filtered = []
    for word in words:
        if word not in stop_words:
            lemma = lemmatizer.lemmatize(word)
            filtered.append(lemma)
            synonyms = get_synonyms(lemma)
            filtered.extend(synonyms[:1])  # Just 1 synonym for simplicity
    return " ".join(filtered)

def predict_disease(symptom_input):
    cleaned = clean_text(symptom_input)
    encoded = tokenizer.encode(cleaned)
    input_tensor = torch.tensor([encoded], dtype=torch.long).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1).cpu().numpy()[0]
        top3_idx = np.argsort(probs)[-3:][::-1]
        top3_labels = label_encoder.inverse_transform(top3_idx)
        top3_scores = probs[top3_idx]

    return [(label, float(score)) for label, score in zip(top3_labels, top3_scores)]

# ========== Groq Chatbot Function ==========
def generate_bot_response(user_message):
    try:
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a helpful healthcare assistant. Only respond to medical or health-related questions. If a question is unrelated, politely refuse."},
                {"role": "user", "content": user_message},
            ],
            model="llama3-70b-8192"

        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        return f"Sorry, I couldn't process your request. ({str(e)})"

# ========== Streamlit UI ==========
st.title("🩺 Smart Heal")
st.markdown("Enter your symptoms, and the model will predict the top 3 possible diseases.")

# Initialize session state
if "symptoms" not in st.session_state:
    st.session_state.symptoms = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Input field
user_input = st.text_area("Symptoms", value=st.session_state.symptoms, key="symptoms")

# Predict button
col1, col2, col3 = st.columns([3, 5, 1])

with col1:
    if st.button("Predict"):
        if user_input.strip():
            predictions = predict_disease(user_input)
            st.subheader("Top 3 Predictions:")
            for idx, (label, confidence) in enumerate(predictions, 1):
                st.markdown(f"**{idx}. {label}**")
                st.progress(confidence)
                st.write(f"Confidence: `{confidence:.2f}`")
        else:
            st.warning("Please enter some symptoms.")

with col3:
    st.button("Clear", on_click=lambda: st.session_state.update({"symptoms": ""}))

# ========== Chatbot UI ==========
st.markdown("---")
st.subheader("🤖 Chat with Smart Heal")

user_query = st.text_input("You:", key="chat_input")

if user_query:
    st.session_state.chat_history.append(("You", user_query))
    response = generate_bot_response(user_query)
    st.session_state.chat_history.append(("Smart Heal", response))

for sender, message in st.session_state.chat_history:
    if sender == "You":
        st.markdown(f"**🧑 {sender}:** {message}")
    else:
        st.markdown(f"**🤖 {sender}:** {message}")
