import pickle
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

@st.cache_resource
def load_data():
    with open("df.pkl", "rb") as f:
        movies_df = pickle.load(f)
    with open("indices.pkl", "rb") as f:
        indices = pickle.load(f)
    with open("tfidf_matrix.pkl", "rb") as f:
        tfidf_matrix = pickle.load(f)
    return movies_df, indices, tfidf_matrix

movies_df, indices, tfidf_matrix = load_data()

st.title("🎬 Movie Recommendation System")
st.caption("Content-Based Filtering via TF-IDF & Cosine Similarity")

# Filter dropdown to top 3,000 rated movies to eliminate typing lag
popular_titles = sorted(
    movies_df[movies_df["vote_average"] > 5.0]["title"]
    .drop_duplicates()
    .tolist()[:5000]
)
selected_movie = st.selectbox("Search or choose a movie:", popular_titles)
top_n = st.slider("Number of recommendations:", min_value=3, max_value=10, value=5)

if st.button("Recommend", type="primary"):
    if selected_movie in indices:
        idx = indices[selected_movie]
        if isinstance(idx, pd.Series):
            idx = idx.iloc[0]

        # Calculate cosine similarity dynamically
        sim_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
        similar_indices = sim_scores.argsort()[::-1][1 : top_n + 1]

        st.divider()
        st.subheader(f"Top Recommendations for: {selected_movie}")

        for rank, movie_idx in enumerate(similar_indices, start=1):
            title = movies_df.iloc[movie_idx]["title"]
            rating = movies_df.iloc[movie_idx]["vote_average"]
            score = sim_scores[movie_idx]

            st.markdown(f"**{rank}. {title}**")
            st.caption(f"⭐ Rating: {rating} | 🎯 Similarity: {score:.3f}")
    else:
        st.error("Movie not found in index.")