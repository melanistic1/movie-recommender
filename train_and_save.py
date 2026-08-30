import ast
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

print("1/5. Loading dataset...")
df = pd.read_csv("movies_metadata.csv", low_memory=False)

# Clean and filter columns
df = df.drop_duplicates().reset_index(drop=True)
df = df[["title", "overview", "genres", "tagline", "vote_average", "popularity"]]
df = df.dropna(subset=["title"]).reset_index(drop=True)

df["overview"] = df["overview"].fillna("")
df["tagline"] = df["tagline"].fillna("")

print("2/5. Parsing genres...")
def parse_genres(genres_str):
    try:
        return " ".join([i["name"] for i in ast.literal_eval(genres_str)])
    except (ValueError, SyntaxError):
        return ""

df["genres"] = df["genres"].apply(parse_genres)
df["tags"] = df["overview"] + " " + df["genres"] + " " + df["tagline"]

print("3/5. Preprocessing text (lemmatization & cleaning)...")
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    words = [lemmatizer.lemmatize(word) for word in words]
    return " ".join(words)

df["tags"] = df["tags"].apply(preprocess_text)
df = df.reset_index(drop=True)

print("4/5. Vectorizing corpus (TF-IDF)...")
tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), stop_words="english")
tfidf_matrix = tfidf.fit_transform(df["tags"])

# Create title-to-index mapping series
indices = pd.Series(df.index, index=df["title"]).drop_duplicates()

print("5/5. Saving artifacts...")
# Minimal dataframe to keep file size small
df_minimal = df[["title", "vote_average"]].reset_index(drop=True)

with open("movie_metadata.pkl", "wb") as f:
    pickle.dump(df_minimal, f)

with open("indices.pkl", "wb") as f:
    pickle.dump(indices, f)

save_npz("tfidf_matrix.npz", tfidf_matrix)

print("Done! Artifacts generated successfully:")
print(" - movie_metadata.pkl")
print(" - indices.pkl")
print(" - tfidf_matrix.npz")