"""Linking a notebook the user made in Gemini Notebook to a Zotero collection."""

import pytest

from citebridge.config import AppConfig
from citebridge.notebook.base import Note, Notebook
from citebridge.sync import reverse
from citebridge.sync.executor import SyncEngine

from .conftest import make_item


def user_notebook(api, name="notebooks/mine", title="Tribal Capitalism: Native Power"):
    api.notebooks[name] = Notebook(name, title)
    api.sources[name] = []
    return name


def engine(api, zot, state):
    cfg = AppConfig()
    cfg.sync.include_bibliography = False
    cfg.sync.include_annotations = False
    return SyncEngine(cfg, api, zot, state)


def test_linked_notebook_keeps_its_name_and_is_reused(fake_api, fake_zot, state):
    nb = user_notebook(fake_api)
    fake_zot.add("C1", make_item("P1", "Paper One", "Smith"), pdf_md5="a")
    e = engine(fake_api, fake_zot, state)
    assert e.link_existing("C1", nb) == ("Tribal Capitalism: Native Power", 0)

    plan = e.plan("C1", "Railroads")
    assert plan.notebooks[0].existing.notebook_name == nb
    assert not plan.notebooks[0].rename
    e.execute(plan)
    assert fake_api.notebooks[nb].display_name == "Tribal Capitalism: Native Power"
    assert len(fake_api.notebooks) == 1                       # no new notebook
    assert [u[0] for u in fake_api.uploads] == [nb]


def test_sources_already_in_the_notebook_are_matched_not_reuploaded(fake_api, fake_zot, state):
    nb = user_notebook(fake_api)
    fake_api._src(nb, "Fairness in ML.pdf", "application/pdf")          # by file name
    fake_api._src(nb, "Jones (2021) Rail and Empire", "application/pdf")  # CiteBridge-style name
    fake_api._src(nb, "Something else entirely", "text/html", url="https://x.org")
    fake_zot.add("C1", make_item("P1", "Fairness in ML", "Smith"), pdf_md5="a")
    fake_zot.add("C1", make_item("P2", "Rail and Empire", "Jones", year="2021"), pdf_md5="b")
    fake_zot.add("C1", make_item("P3", "Not There Yet", "Lee"), pdf_md5="c")

    e = engine(fake_api, fake_zot, state)
    _, matched = e.link_existing("C1", nb)
    assert matched == 2
    plan = e.plan("C1", "Coll")
    assert {a.zotero_key for a in plan.actions} == {"P3"}

    # The unmatched source is the one "Bring back new sources" would import.
    rep = reverse.import_new_sources(nb, "Tribal Capitalism", fake_api, fake_zot, state)
    assert rep.imported == 1
    assert fake_zot.created_items[0]["title"] == "Something else entirely"


def test_ambiguous_titles_are_not_matched(fake_api, fake_zot, state):
    nb = user_notebook(fake_api)
    fake_api._src(nb, "Introduction", "application/pdf")
    fake_zot.add("C1", make_item("K1", "Introduction", "Abe"), pdf_md5="1")
    fake_zot.add("C1", make_item("K2", "Introduction", "Bo"), pdf_md5="2")
    assert engine(fake_api, fake_zot, state).link_existing("C1", nb)[1] == 0


def test_cannot_link_twice(fake_api, fake_zot, state):
    nb = user_notebook(fake_api)
    other = user_notebook(fake_api, "notebooks/other", "Other")
    e = engine(fake_api, fake_zot, state)
    e.link_existing("C1", nb)
    with pytest.raises(ValueError):
        e.link_existing("C2", nb)          # notebook already linked
    with pytest.raises(ValueError):
        e.link_existing("C1", other)       # collection already has a notebook


def test_notes_pull_from_a_linked_notebook(fake_api, fake_zot, state):
    nb = user_notebook(fake_api)
    fake_zot.add("C1", make_item("P1", "Paper One", "Smith", year="2020"), pdf_md5="a")
    engine(fake_api, fake_zot, state).link_existing("C1", nb)

    class Reader:
        def list_notes(self, notebook_id):
            assert notebook_id == "mine"
            return [Note("n1", "Key point", "Smith (2020) argues the railroads mattered.")]

    rep = reverse.pull_notes("C1", "Coll", Reader(), fake_zot, state)
    assert rep.attached == 1
    assert fake_zot.created_notes[0][0] == "P1"


def test_keep_name_column_is_added_to_an_existing_database(tmp_path):
    import sqlite3
    from citebridge.state import SyncState
    db = tmp_path / "s.db"
    SyncState(str(db), account="me")
    with sqlite3.connect(db) as c:          # simulate a database from before linking existed
        c.execute("ALTER TABLE notebooks DROP COLUMN keep_name")
        c.execute("INSERT INTO notebooks (account, collection_key, part, notebook_name, display_name)"
                  " VALUES ('me', 'C1', 1, 'notebooks/a', 'A')")
    st = SyncState(str(db), account="me")
    assert st.notebooks_for("C1")[0].keep_name is False
