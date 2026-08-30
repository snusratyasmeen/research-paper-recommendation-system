# Research Paper Recommendation System

A content-based recommendation system that recommends research papers using TF-IDF and cosine similarity.

## Technologies
Python, Pandas, Scikit-learn, Streamlit

## How it works
1. Convert paper titles/abstracts into TF-IDF vectors.
2. Compare the selected paper with other papers using cosine similarity.
3. Display the most similar papers.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```
