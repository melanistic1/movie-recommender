import pickle
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

@st.cache_resource
def load_data():
    with open("movie_metadata.pkl", "rb") as f:
        movies = pickle.load(f)
    with open("indices.pkl", "rb") as f:
        indices = pickle.load(f)
    matrix = load_npz("tfidf_matrix.npz")
    return movies, indices, matrix

movies_df, indices, tfidf_matrix = load_data()

st.title("🎬 Movie Recommendation System")
st.caption("Content-Based Filtering via TF-IDF & Cosine Similarity")

movie_titles = sorted(movies_df["title"].drop_duplicates().tolist())
selected_movie = st.selectbox("Search or select a movie:", movie_titles)
top_k = st.slider("Number of recommendations:", min_value=3, max_value=10, value=5)

if st.button("Recommend", type="primary"):
    if selected_movie in indices:
        idx = indices[selected_movie]
        if isinstance(idx, pd.Series):
            idx = idx.iloc[0]

        # Calculate cosine similarity dynamically for the selected movie
        sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
        similar_indices = sim_scores.argsort()[::-1][1 : top_k + 1]

        st.divider()
        st.subheader(f"Top Recommendations for: {selected_movie}")

        for rank, movie_idx in enumerate(similar_indices, start=1):
            rec_title = movies_df.iloc[movie_idx]["title"]
            rating = movies_df.iloc[movie_idx]["vote_average"]
            score = sim_scores[movie_idx]

            st.markdown(f"**{rank}. {rec_title}**")
            st.caption(f"⭐ Rating: {rating} | 🎯 Similarity: {score:.3f}")
    else:
        st.error("Movie not found in index.")