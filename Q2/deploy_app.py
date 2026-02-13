
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import tf_keras  # REQUIRED for loading the model
from transformers import AutoTokenizer, TFAutoModel
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import os

# Force legacy keras for transformers
os.environ["TF_USE_LEGACY_KERAS"] = "1"

# Download NLTK data
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')

class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

    def preprocess_text(self, text):
        if not isinstance(text, str):
            return ""

        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        tokens = nltk.word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                 if token not in self.stop_words and len(token) > 2]
        return ' '.join(tokens)

class ProductRanker:
    def __init__(self, model_path, tokenizer_path):
        # Load model using tf_keras
        self.model = tf_keras.models.load_model(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.preprocessor = TextPreprocessor()

    def rank_products(self, query, products, top_k=10):
        processed_query = self.preprocessor.preprocess_text(query)
        scores = []

        for product in products:
            encoded = self.tokenizer(
                processed_query,
                product,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="tf"
            )

            # Predict using dictionary inputs
            score = self.model.predict({
                'input_ids': encoded['input_ids'],
                'attention_mask': encoded['attention_mask'], 
                'token_type_ids': encoded['token_type_ids']
            }, verbose=0).flatten()[0]
            scores.append(score)

        ranked_indices = np.argsort(scores)[::-1]
        ranked_products = [products[i] for i in ranked_indices[:top_k]]
        ranked_scores = [scores[i] for i in ranked_indices[:top_k]]

        return ranked_products, ranked_scores

# Load model and tokenizer
@st.cache_resource
def load_ranker():
    return ProductRanker('bert_relevance_model', 'bert_tokenizer')

def main():
    st.set_page_config(page_title="Semantic Product Search", page_icon="🔍", layout="wide")
    st.title("🔍 Semantic Product Search and Ranking")

    try:
        ranker = load_ranker()
        st.success("Model loaded successfully!")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return

    # Your products database would go here
    sample_products = [
        "Wireless Bluetooth Headphones with Noise Cancellation - High-quality sound",
        "Smartphone 128GB - Latest Android with triple camera system",
        "Laptop Computer 15.6-inch - Intel i7 processor, 16GB RAM, 512GB SSD",
        "Fitness Tracker Watch - Heart rate monitor, sleep tracking, waterproof design",
        "Coffee Maker Programmable - 12-cup capacity with built-in grinder and timer",
    ]

    query = st.text_input("Enter your search query:")
    top_k = st.slider("Number of results:", 1, 10, 5)

    if st.button("Search") and query:
        with st.spinner("Searching..."):
            products, scores = ranker.rank_products(query, sample_products, top_k)

            for i, (product, score) in enumerate(zip(products, scores), 1):
                st.write(f"**{i}. {product}** (Score: {score:.3f})")

if __name__ == "__main__":
    main()
