"""
Movie Recommendation System - Model Artifact Builder
---------------------------------------------------
Reads the TMDB 5,000 Movies and Credits datasets, turns each film into a bag of
stemmed words (overview, genres, keywords, top cast, director), and finds each
film's closest matches by cosine similarity.

The app only ever shows the closest few films, so only those are saved, in
`catalogue.json.gz` (about 1 MB). The full matrix of every film against every
other film would be 36 MB compressed.
"""

import ast
import gzip
import json
import os

import numpy as np
import pandas as pd
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CATALOGUE_PATH = "catalogue.json.gz"
MATCHES_PER_MOVIE = 20


def parse_names(json_str):
    """Extract list of names from JSON string."""
    try:
        return [item['name'] for item in ast.literal_eval(json_str)]
    except (ValueError, SyntaxError, TypeError):
        return []


def parse_top_cast(json_str, top_n=3):
    """Extract up to top_n cast members from JSON string."""
    try:
        items = ast.literal_eval(json_str)
        return [item['name'] for item in items[:top_n]]
    except (ValueError, SyntaxError, TypeError):
        return []


def parse_director(json_str):
    """Extract the Director name from crew JSON string."""
    try:
        items = ast.literal_eval(json_str)
        for item in items:
            if item.get('job') == 'Director':
                return [item['name']]
        return []
    except (ValueError, SyntaxError, TypeError):
        return []


def collapse_spaces(names_list):
    """Remove spaces from strings to create distinct single-token entities."""
    return [name.replace(" ", "") for name in names_list]


def stem_text(text, stemmer):
    """Apply Porter Stemmer to each whitespace-separated token in text."""
    return " ".join([stemmer.stem(token) for token in text.split()])


def build_tags(movies):
    """Combine every descriptive field into one string of stemmed words."""
    fields = {
        "genres": movies["genres"].apply(parse_names),
        "keywords": movies["keywords"].apply(parse_names),
        "cast": movies["cast"].apply(parse_top_cast),
        "crew": movies["crew"].apply(parse_director),
    }
    tags = movies["overview"].str.split()
    for names in fields.values():
        # "Sam Worthington" becomes one word, so it can't match "Sam Mendes"
        tags = tags + names.apply(collapse_spaces)
    stemmer = PorterStemmer()
    return tags.apply(lambda words: stem_text(" ".join(words).lower(), stemmer))


def build_recommendation_model(
    movies_path="tmdb_5000_movies.csv",
    credits_path="tmdb_5000_credits.csv",
    output_path=CATALOGUE_PATH,
):
    print(f"[1/4] Loading '{movies_path}' and '{credits_path}'...")
    movies_df = pd.read_csv(movies_path)
    credits_df = pd.read_csv(credits_path).drop(columns="title")

    # Join on the TMDB id. Titles are not unique ("The Host", "Batman" and
    # "Out of the Blue" each name two films), so joining on them mixes up casts.
    print("[2/4] Joining films with their cast and crew...")
    movies = movies_df.merge(credits_df, left_on="id", right_on="movie_id", validate="one_to_one")
    movies = movies.dropna(subset=["title", "overview"]).reset_index(drop=True)
    print(f"      - {len(movies)} films")

    print("[3/4] Stemming, vectorizing and comparing films...")
    vectors = CountVectorizer(max_features=5000, stop_words="english").fit_transform(build_tags(movies))
    similarity = cosine_similarity(vectors).astype(np.float32)
    np.fill_diagonal(similarity, -1)  # a film is not a recommendation for itself
    closest = np.argsort(-similarity, axis=1, kind="stable")[:, :MATCHES_PER_MOVIE]

    print(f"[4/4] Writing '{output_path}'...")
    catalogue = []
    for i, row in enumerate(movies.itertuples()):
        release = row.release_date if isinstance(row.release_date, str) else ""
        catalogue.append({
            "id": int(row.id),
            "title": row.title,
            "year": release[:4],
            "rating": round(float(row.vote_average), 1) if row.vote_count else None,
            "genres": parse_names(row.genres),
            "director": ", ".join(parse_director(row.crew)),
            "cast": parse_top_cast(row.cast),
            "overview": row.overview,
            # [position in this list, similarity in percent]
            "matches": [[int(j), round(float(similarity[i, j]) * 100, 1)] for j in closest[i]],
        })
    # mtime=0 keeps the file identical when nothing changed
    data = json.dumps(catalogue, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with open(output_path, "wb") as f:
        f.write(gzip.compress(data, mtime=0))
    print(f"      - {os.path.getsize(output_path) / (1024 * 1024):.2f} MB")
    return catalogue


if __name__ == "__main__":
    build_recommendation_model()
