"""UI building blocks, the home-screen overview, live progress events, and the splash page."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from citebridge.config import AppConfig
from citebridge.sync.executor import SyncEngine
from citebridge.ui import components as ui
from citebridge.zotero.client import ZoteroCollection

from .conftest import FakeNotebookAPI, make_item

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_ago():
    now = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    iso = lambda **d: (now - timedelta(**d)).isoformat()  # noqa: E731
    assert ui.ago(iso(seconds=20), now) == "just now"
    assert ui.ago(iso(minutes=12), now) == "12 min ago"
    assert ui.ago(iso(hours=3), now) == "3 h ago"
    assert ui.ago(iso(days=1), now) == "yesterday"
    assert ui.ago(iso(days=9), now) == "9 days ago"
    assert ui.ago(None) == ui.ago("Never") == "never"


def test_collection_paths_tell_same_named_collections_apart():
    cols = [ZoteroCollection("A", "Oklahoma"), ZoteroCollection("B", "Railroads", "A"),
            ZoteroCollection("C", "Railroads"), ZoteroCollection("D", "Railroads", "C"),
            ZoteroCollection("X", "Loop", "Y"), ZoteroCollection("Y", "Back", "X")]   # corrupt cycle
    paths = ui.collection_paths(cols)
    assert ui.full_path(paths, "B") == "Oklahoma › Railroads"
    assert ui.full_path(paths, "C") == "Railroads"
    assert ui.full_path(paths, "D") == "Railroads › Railroads"
    assert ui.full_path(paths, "X") == "Back › Loop"                  # stops instead of looping
    assert len({ui.full_path(paths, k) for k in "BCD"}) == 3


def test_plan_preview_groups_by_kind_and_escapes_names(fake_api, fake_zot, state):
    fake_zot.add("C1", make_item("P1", "<script>alert(1)</script>", "Smith"), pdf_md5="a")
    fake_zot.add("C1", make_item("W1", "Post", "Lee", item_type="blogPost", url="https://e.org/p"))
    fake_zot.add("C1", make_item("B1", "Book", "Ng", item_type="book"))
    plan = SyncEngine(AppConfig(), fake_api, fake_zot, state).plan("C1", "Coll & <Co>")
    out = ui.plan_html(plan)
    assert "<script>" not in out and "&lt;script&gt;" in out and "Coll &amp; &lt;Co&gt;" in out
    for label in ("PDF uploaded", "web page", "citation card", "Bibliography"):
        assert label in out


def test_progress_and_meter_markup():
    out = ui.progress_html([("A <b>", "ready"), ("B", "sending")])
    assert "A &lt;b&gt;" in out and 'class="st ready">Ready' in out and "Sending…" in out
    m = ui.meter(9, 1, 50)
    assert "9 / 50 sources" in m and "width:16.0%" in m and "width:2.0%" in m and "1 outdated" in m


def test_notebook_overview_counts_what_occupies_the_notebook(fake_zot, state):
    api = FakeNotebookAPI(fail_urls={"https://example.org/post": 7})
    fake_zot.add("C1", make_item("P1", "Paper", "Smith"), pdf_md5="a")
    fake_zot.add("C1", make_item("W1", "Post", "Lee", item_type="blogPost", url="https://example.org/post"))
    cfg = AppConfig()
    cfg.sync.include_annotations = False
    e = SyncEngine(cfg, api, fake_zot, state)
    e.execute(e.plan("C1", "Coll"))
    [row] = state.notebook_overview()
    # PDF + bibliography + fallback card are current; the failed page is outdated but still there
    assert (row["ready"], row["failed"], row["orphans"], row["in_notebook"]) == (3, 0, 1, 4)
    assert row["in_notebook"] == len(api.sources[row["notebook_name"]])
    assert row["url"].startswith("https://notebook.google.com/notebook/")


def test_send_reports_live_progress_per_source(fake_zot, state):
    api = FakeNotebookAPI(fail_urls={"https://example.org/post": 7})
    fake_zot.add("C1", make_item("P1", "Paper", "Smith"), pdf_md5="a")
    fake_zot.add("C1", make_item("W1", "Post", "Lee", item_type="blogPost", url="https://example.org/post"))
    cfg = AppConfig()
    cfg.sync.include_bibliography = cfg.sync.include_annotations = False
    events = []
    e = SyncEngine(cfg, api, fake_zot, state, on_source=lambda n, s: events.append((n, s)))
    e.execute(e.plan("C1", "Coll"))
    by_name = {}
    for n, s in events:
        by_name.setdefault(n, []).append(s)
    assert by_name["Smith (2023) — Paper"] == ["sending", "processing", "ready"]
    assert by_name["Lee (2023) — Post"] == ["sending", "processing", "card"]


def _run_app(tmp_path, monkeypatch, client: bool):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("CITEBRIDGE_HOME", str(tmp_path))
    if client:
        f = tmp_path / "client.json"
        f.write_text(json.dumps({"installed": {"client_id": "x", "client_secret": "y",
                                               "auth_uri": "a", "token_uri": "t"}}))
        monkeypatch.setenv("CITEBRIDGE_OAUTH_CLIENT", str(f))
    else:
        monkeypatch.delenv("CITEBRIDGE_OAUTH_CLIENT", raising=False)
    return AppTest.from_file(APP, default_timeout=30).run()


def test_splash_offers_sign_in(tmp_path, monkeypatch):
    at = _run_app(tmp_path, monkeypatch, client=True)
    assert not at.exception
    assert [b.label for b in at.button] == ["Sign in with Google"]
    assert any("in conversation" in m.value for m in at.markdown)


def test_splash_explains_a_missing_client_file(tmp_path, monkeypatch):
    at = _run_app(tmp_path, monkeypatch, client=False)
    assert not at.exception and not at.button
    assert "sign-in file is missing" in at.warning[0].value


def test_meter_counts_sources_you_added_in_gemini_notebook(fake_api, fake_zot, state):
    from citebridge.sync import reverse
    fake_zot.add("C1", make_item("P1", "Paper", "Smith"), pdf_md5="a")
    cfg = AppConfig()
    cfg.sync.include_annotations = False
    e = SyncEngine(cfg, fake_api, fake_zot, state)
    e.execute(e.plan("C1", "Coll"))
    nb = next(iter(fake_api.notebooks))
    for i in range(3):                                   # found via Discover, say
        fake_api._src(nb, f"Web find {i}", "text/html", f"https://ex.org/{i}")
    reverse.import_new_sources(nb, "Coll", fake_api, fake_zot, state)
    [row] = state.notebook_overview()
    assert (row["in_notebook"], row["added_by_you"]) == (5, 3)
    assert "3 added by you" in ui.meter(row["in_notebook"], row["orphans"], 50, added=row["added_by_you"])


def test_existing_v2_database_gains_live_count(tmp_path):
    import sqlite3
    from citebridge.state import SyncState
    db = tmp_path / "s.db"
    SyncState(str(db), account="me").upsert_notebook("C1", 1, "notebooks/n", "Coll")
    with sqlite3.connect(db) as c:                       # simulate a DB from before the column
        c.executescript("""CREATE TABLE nb2 AS SELECT id, account, collection_key, part, notebook_name,
                           display_name, created_at, last_synced FROM notebooks;
                           DROP TABLE notebooks; ALTER TABLE nb2 RENAME TO notebooks;""")
    st = SyncState(str(db), account="me")
    st.set_live_count("notebooks/n", 7)
    assert st.notebook_overview()[0]["in_notebook"] == 7
