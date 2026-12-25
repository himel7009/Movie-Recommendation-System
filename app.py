"""CineMatch: pick a film, get the films most like it."""
import gzip
import html
import json
import os

import requests
import streamlit as st

st.set_page_config(
    page_title="CineMatch | Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Netflix/Cinematic Theme
st.markdown("""
<style>
    /* Global Styles */
    .stApp {
        background-color: #0e1117;
        color: #ffffff;
    }
    
    /* Main Header */
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(90deg, #E50914 0%, #FF6B6B 50%, #FFA07A 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        padding-top: 0.5rem;
    }
    .sub-title {
        text-align: center;
        font-size: 1.1rem;
        color: #b3b3b3;
        margin-bottom: 2rem;
    }
    
    .movie-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #ffffff;
        margin-top: 8px;
        margin-bottom: 4px;
        text-align: center;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .badge-rating {
        background-color: #e50914;
        color: white;
        padding: 3px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }
    .badge-year {
        background-color: #2d3748;
        color: #cbd5e0;
        padding: 3px 8px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 500;
        display: inline-block;
        margin-left: 5px;
    }
    .no-poster {
        aspect-ratio: 2 / 3;
        display: flex;
        flex-direction: column;
        justify-content: center;
        gap: 0.6rem;
        padding: 12px;
        border-radius: 8px;
        border: 1px solid #2d3748;
        background: linear-gradient(160deg, #3a1016 0%, #1a1f2c 70%);
        text-align: center;
        color: #ffffff;
        font-weight: 700;
    }
    .no-poster small {
        color: #b3b3b3;
        font-weight: 400;
    }
    .meta-container {
        text-align: center;
        margin-top: 5px;
        margin-bottom: 8px;
    }
    
    /* Button Customization */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #E50914 0%, #B81D24 100%);
        color: white;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-size: 1.05rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 12px rgba(229, 9, 20, 0.3);
    }
    div.stButton > button:first-child:hover {
        background: linear-gradient(90deg, #ff1a25 0%, #E50914 100%);
        transform: scale(1.02);
        box-shadow: 0 6px 18px rgba(229, 9, 20, 0.5);
    }
</style>
""", unsafe_allow_html=True)

CATALOGUE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "catalogue.json.gz")
QUICK_PICKS = ["Avatar", "Interstellar", "The Avengers", "The Dark Knight"]


# ==============================================================================
# Data
# ==============================================================================
@st.cache_resource(show_spinner=False)
def load_catalogue():
    """Films with their details and closest matches, written by build_model.py."""
    with gzip.open(CATALOGUE_PATH, "rt", encoding="utf-8") as f:
        return json.load(f)


def owner_api_key():
    """The TMDB key set by whoever runs the app. It must never be shown on the page."""
    try:
        if "TMDB_API_KEY" in st.secrets:
            return st.secrets["TMDB_API_KEY"]
    except FileNotFoundError:
        pass
    return os.getenv("TMDB_API_KEY", "")


@st.cache_data(ttl=86400, max_entries=5000, show_spinner=False)
def fetch_poster_path(movie_id, _api_key):
    """Poster path from TMDB. Raises on failure, so that a failure is not cached."""
    response = requests.get(
        f"https://api.themoviedb.org/3/movie/{movie_id}", params={"api_key": _api_key}, timeout=4
    )
    response.raise_for_status()
    return response.json().get("poster_path")


def poster_url(movie_id, api_key):
    if not api_key:
        return None
    try:
        path = fetch_poster_path(movie_id, api_key)
    except (requests.RequestException, ValueError):
        return None
    return f"https://image.tmdb.org/t/p/w500{path}" if path else None


def label(movie):
    """Title and year, because some titles name two different films."""
    return f"{movie['title']} ({movie['year']})" if movie["year"] else movie["title"]


def show_poster(movie, api_key):
    url = poster_url(movie["id"], api_key)
    if url:
        st.image(url, width="stretch")
    else:
        st.markdown(
            f"<div class='no-poster'>{html.escape(movie['title'])}"
            f"<small>{html.escape(', '.join(movie['genres'][:2]))}</small></div>",
            unsafe_allow_html=True,
        )


def show_badges(movie):
    rating = movie["rating"] if movie["rating"] is not None else "N/A"
    st.markdown(
        f"<div class='meta-container'><span class='badge-rating'>⭐ {rating}</span>"
        f"<span class='badge-year'>{movie['year'] or 'N/A'}</span></div>",
        unsafe_allow_html=True,
    )


if not os.path.exists(CATALOGUE_PATH):
    st.error("`catalogue.json.gz` is missing. Run `python build_model.py` to create it.")
    st.stop()

catalogue = load_catalogue()
by_title = sorted(range(len(catalogue)), key=lambda i: label(catalogue[i]).lower())


def pick(title):
    """Quick pick: choose the film in the main box."""
    st.session_state["movie"] = next(i for i in by_title if catalogue[i]["title"] == title)


# ==============================================================================
# Sidebar
# ==============================================================================
with st.sidebar:
    st.title("⚙️ Settings & Info")

    api_key = owner_api_key()
    if not api_key:
        api_key = st.text_input(
            "Your TMDB API key (optional)",
            type="password",
            help="Adds film posters. Everything else works without it. Get a free key at themoviedb.org.",
        )

    num_recommendations = st.slider("Number of recommendations", 3, 10, 5)

    st.markdown("---")
    st.markdown("💡 **Quick picks**")
    columns = st.columns(2)
    for n, title in enumerate(QUICK_PICKS):
        columns[n % 2].button(title, on_click=pick, args=(title,), width="stretch")

    st.markdown("---")
    st.subheader("📊 How it works")
    st.markdown(f"""
    - **Filtering type:** Content-based
    - **Features:** 5,000 most common words
    - **Text processing:** Porter stemming, stopwords removed
    - **Comparison:** Cosine similarity
    - **Films:** {len(catalogue):,}
    """)


# ==============================================================================
# Main page
# ==============================================================================
st.markdown("<h1 class='main-title'>🎬 CINEMATCH</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='sub-title'>Discover your next favorite movie using Natural Language Processing & Cosine Similarity</p>",
    unsafe_allow_html=True,
)

selected = st.selectbox(
    "🔍 **Select or search for a movie you love:**",
    by_title,
    index=None,
    format_func=lambda i: label(catalogue[i]),
    placeholder="Type a film title",
    key="movie",
)

if selected is None:
    st.info("Choose a film, or use a quick pick from the sidebar.")
else:
    movie = catalogue[selected]
    st.markdown("---")
    st.markdown(f"### 🎯 Because you enjoyed **{label(movie)}**:")
    with st.expander("ℹ️ About this film"):
        rating = f"{movie['rating']}/10" if movie["rating"] is not None else "not rated"
        st.markdown(f"**Genres:** {', '.join(movie['genres']) or 'N/A'} | **Rating:** ⭐ {rating}")
        st.markdown(f"**Director:** {movie['director'] or 'N/A'} | **Cast:** {', '.join(movie['cast']) or 'N/A'}")
        st.write(movie["overview"])

    # At most five films a row, so that ten stay readable
    matches = movie["matches"][:num_recommendations]
    for start in range(0, len(matches), 5):
        columns = st.columns(5)
        for column, (position, score) in zip(columns, matches[start:start + 5]):
            match = catalogue[position]
            with column:
                show_poster(match, api_key)
                title = html.escape(label(match), quote=True)
                st.markdown(f"<div class='movie-title' title='{title}'>{title}</div>", unsafe_allow_html=True)
                show_badges(match)
                st.caption(f"Match: **{score}%**")
                with st.expander("Synopsis"):
                    st.write(match["overview"])

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #718096; font-size: 0.9rem; padding: 1rem 0;'>"
    "CineMatch • Film data and posters from TMDB. This product uses the TMDB API "
    "but is not endorsed or certified by TMDB."
    "</div>",
    unsafe_allow_html=True,
)
