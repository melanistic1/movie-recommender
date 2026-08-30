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

# 1. Responsive Text Input (Zero lag)
query = st.text_input("Search for any movie title:", value="Avatar")
top_n = st.slider("Number of recommendations:", min_value=3, max_value=10, value=5)

# 2. Filter matches dynamically across all 45,000+ movies (limits to 15 dropdown items)
if query.strip():
    q = query.strip().lower()
    matched_titles = [
        t for t in indices.index 
        if isinstance(t, str) and q in t.lower()
    ][:15]
else:
    matched_titles = []

if matched_titles:
    selected_movie = st.selectbox("Select exact movie:", matched_titles)
    
    if st.button("Recommend", type="primary"):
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
    if query.strip():
        st.warning(f"No movie found matching '{query}'. Try typing part of the title.")