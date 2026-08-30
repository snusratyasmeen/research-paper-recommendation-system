import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Research Paper Recommender", page_icon="📚")
st.title("📚 Research Paper Recommendation System")
st.write("Content-based recommendation using TF-IDF and cosine similarity.")

df = pd.read_csv("data/papers.csv")
text = df["title"] + " " + df["abstract"]
vectorizer = TfidfVectorizer(stop_words="english")
matrix = vectorizer.fit_transform(text)
similarity = cosine_similarity(matrix)

choice = st.selectbox("Select a research paper", df["title"])
idx = df.index[df["title"] == choice][0]
scores = list(enumerate(similarity[idx]))
scores = sorted(scores, key=lambda x: x[1], reverse=True)

st.subheader("Recommended Papers")
shown = 0
for i, score in scores:
    if i == idx:
        continue
    st.markdown(f"### {df.loc[i, 'title']}")
    st.write(df.loc[i, "abstract"])
    st.caption(f"Similarity score: {score:.3f}")
    shown += 1
    if shown == 5:
        break
