import streamlit as st
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("fake reviews dataset.csv")

# Label conversion
df["label"] = df["label"].map({
    "CG": 1,
    "OR": 0
})

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

df["clean_text"] = df["text_"].apply(clean_text)

# TF-IDF
tfidf = TfidfVectorizer(max_features=5000)

X = tfidf.fit_transform(df["clean_text"])
y = df["label"]

# Train model
model = LogisticRegression()
model.fit(X, y)

# Streamlit UI
st.title("Fake Review Detection System")

review = st.text_area("Enter Review")

if st.button("Predict"):

    cleaned_review = clean_text(review)

    sample_vector = tfidf.transform([cleaned_review])

    prediction = model.predict(sample_vector)

    if prediction[0] == 1:
        st.error("Fake Review 🚨")
    else:
        st.success("Genuine Review ✅")