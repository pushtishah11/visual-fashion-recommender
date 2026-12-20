"""Click through the app without a browser. Search is left out because it
downloads the CLIP model."""
import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture
def app():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    assert not at.exception
    return at


def headings(at):
    return [s.value for s in at.subheader]


def add_first(at):
    next(b for b in at.button if b.label == "Add").click().run()
    assert not at.exception


def test_opening_screen(app):
    assert headings(app) == ["Popular items to start with"]
    assert sum(b.label == "Add" for b in app.button) == 12


def test_adding_items_gives_recommendations(app):
    add_first(app)
    assert headings(app) == ["Your closet (1)", "Recommended for you"]
    for w in (0, 100):
        app.slider[0].set_value(w).run()
        assert not app.exception
        assert sum((b.key or "").startswith("rec-") for b in app.button) == 12


def test_clear_closet(app):
    add_first(app)
    next(b for b in app.button if b.label == "Clear closet").click().run()
    assert headings(app) == ["Popular items to start with"]


def test_bad_photo_shows_a_message(app):
    app.file_uploader[0].set_value(("x.jpg", b"not a photo", "image/jpeg")).run()
    assert not app.exception
    assert "couldn't be read" in app.error[0].value
