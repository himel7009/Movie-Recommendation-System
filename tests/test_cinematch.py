import gzip
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def catalogue():
    with gzip.open(ROOT / "catalogue.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def page(monkeypatch):
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()


def film(catalogue, title, year):
    return next(m for m in catalogue if (m["title"], m["year"]) == (title, year))


def test_films_sharing_a_title_keep_their_own_cast(catalogue):
    assert len({m["id"] for m in catalogue}) == len(catalogue) == 4800
    assert "Saoirse Ronan" in film(catalogue, "The Host", "2013")["cast"]
    assert "Song Kang-ho" in film(catalogue, "The Host", "2006")["cast"]
    assert film(catalogue, "Batman", "1966")["cast"][0] == "Adam West"


def test_matches_are_ordered_and_never_the_film_itself(catalogue):
    for i, movie in enumerate(catalogue):
        positions = [m[0] for m in movie["matches"]]
        scores = [m[1] for m in movie["matches"]]
        assert len(set(positions)) == 20 and i not in positions
        assert scores == sorted(scores, reverse=True)


def test_quick_pick_shows_recommendations(page):
    assert not page.exception
    next(b for b in page.button if b.label == "The Dark Knight").click().run()
    assert not page.exception
    shown = " ".join(m.value for m in page.markdown)
    assert "Because you enjoyed **The Dark Knight (2008)**" in shown
    assert "The Dark Knight Rises (2012)" in shown

    # Results stay when a setting changes
    page.slider[0].set_value(10).run()
    assert sum("Match: " in c.value for c in page.caption) == 10


def test_owner_key_is_never_shown(monkeypatch):
    monkeypatch.setenv("TMDB_API_KEY", "owner-secret")
    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not page.exception
    assert not page.text_input
