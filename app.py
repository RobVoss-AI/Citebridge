"""
CiteBridge v2 — Zotero ↔ Gemini Notebook (formerly NotebookLM).

Run with:  streamlit run app.py
"""

from __future__ import annotations

import logging
import re
import sys
from collections import OrderedDict
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # however the app is launched

from citebridge import __version__  # noqa: E402
from citebridge.config import TIER_LIMITS, AppConfig, citebridge_home  # noqa: E402
from citebridge.notebook import auth  # noqa: E402
from citebridge.notebook.base import explain_failure  # noqa: E402
from citebridge.notebook.experimental import ExperimentalReader  # noqa: E402
from citebridge.notebook.official import ApiError, OfficialNotebookClient  # noqa: E402
from citebridge.state import SyncState  # noqa: E402
from citebridge.sync import reverse  # noqa: E402
from citebridge.sync.executor import SyncEngine  # noqa: E402
from citebridge.ui import components as ui  # noqa: E402
from citebridge.ui import scene  # noqa: E402
from citebridge.ui.theme import CSS  # noqa: E402
from citebridge.zotero.client import ZoteroLibrary, ZoteroUnavailable, detect_storage_path  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="CiteBridge — Zotero ↔ Gemini Notebook",
                   page_icon=str(HERE / "static" / "favicon.png"), layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

ss = st.session_state
if "cfg" not in ss:
    ss.cfg = AppConfig.load()
cfg: AppConfig = ss.cfg
ss.setdefault("plans", {})          # scope → [CollectionPlan]
ss.setdefault("results", {})        # scope → [send result dicts]
ss.setdefault("notices", {})        # collection key → [(kind, text)]
ss.setdefault("picked", set(cfg.sync.enabled_collections))


def save():
    cfg.save()


def friendly(e: Exception) -> str:
    return str(e) if isinstance(e, (ApiError, auth.AuthError, ZoteroUnavailable)) else f"{type(e).__name__}: {e}"


def md(text: str) -> str:
    """Escape Zotero names for Streamlit markdown labels."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|$~<>:])", r"\\\1", text or "")


# ── objects for the current account ──

account = cfg.google.account if cfg.google.account in auth.signed_in_accounts() else ""
state = SyncState(account=account)
zot = ZoteroLibrary(cfg.zotero)
CAP = cfg.sync.sources_per_notebook


def writer() -> OfficialNotebookClient:
    return OfficialNotebookClient(auth.token_provider(account), quota_project=cfg.google.quota_project)


def engine(progress=None, on_source=None) -> SyncEngine:
    return SyncEngine(cfg, writer(), zot, state, progress, on_source)


def reader():
    if not cfg.experimental.enabled:
        return None
    ok, _ = ExperimentalReader.available(cfg.experimental.storage_path)
    return ExperimentalReader(cfg.experimental.storage_path) if ok else None


@st.cache_data(ttl=120, show_spinner=False)
def load_collections(_signature: tuple):
    """Collections + how they were read. Cached briefly: reading them from zotero.org
    takes a second or two, and every click reruns the page."""
    lib = ZoteroLibrary(cfg.zotero)
    cols = lib.collections()
    return cols, lib.read_mode


def collections_or_error():
    sig = (cfg.zotero.use_local_api, cfg.zotero.library_id, cfg.zotero.library_type,
           bool(cfg.zotero.api_key), ss.get("zotero_refresh", 0))
    try:
        return (*load_collections(sig), None)
    except Exception as e:
        return [], "", friendly(e)


def do_sign_in():
    with st.spinner("Finish signing in in the browser tab that just opened…"):
        try:
            cfg.google.account = auth.sign_in()
            save()
            st.rerun()
        except Exception as e:
            st.error(friendly(e))


# ══════════════════ SPLASH (not signed in) ══════════════════

def splash():
    left, right = st.columns([1.1, 1], gap="large", vertical_alignment="center")
    with left:
        st.markdown(
            '<p class="cb-tag">VossAI Labs · free &amp; open source</p>'
            '<h1 class="cb-hero-title">Your Zotero library, <em>in conversation</em> with Gemini Notebook.</h1>'
            '<p class="cb-lede">CiteBridge sends a Zotero collection to Gemini Notebook with every '
            'source named by author and year, so its answers cite the way you do. Then it brings '
            'new sources back into Zotero. It runs on your computer: your research never passes '
            'through anyone else\'s server.</p>', unsafe_allow_html=True)
        if not auth.has_client_config():
            st.warning("CiteBridge's Google sign-in file is missing. Put `oauth_client.json` in "
                       f"`{citebridge_home()}` — it comes with your CiteBridge download.")
        else:
            if st.button("Sign in with Google", key="gold_signin"):
                do_sign_in()
            st.markdown('<p class="cb-fine">Use a personal Google account, such as @gmail.com. '
                        'Google\'s Notebook API doesn\'t support work or school accounts yet.</p>',
                        unsafe_allow_html=True)
    with right:
        scene.bridge("hero", height=420)
    st.markdown(
        '<div class="cb-flow">'
        '<div><span class="num">01</span><div class="h">Pick a collection</div>'
        '<p>Choose from your Zotero folders, sub-collections included.</p></div>'
        '<div><span class="num">02</span><div class="h">Send it</div>'
        '<p>PDFs, web pages and citation cards arrive named “Author (Year) — Title”, '
        'with a bibliography alongside.</p></div>'
        '<div><span class="num">03</span><div class="h">Bring it back</div>'
        '<p>Sources you find in Gemini Notebook become Zotero items, ready to cite.</p></div>'
        '</div>' + ui.footer(__version__), unsafe_allow_html=True)
    st.stop()


if not account:
    splash()


# ══════════════════ HEADER & NAV ══════════════════

overview = state.notebook_overview()
by_collection: "OrderedDict[str, list]" = OrderedDict()
for row in overview:
    by_collection.setdefault(row["collection_key"], []).append(row)

h_emblem, h_brand, h_who = st.columns([0.17, 0.5, 0.33], vertical_alignment="center")
with h_emblem:
    scene.bridge("emblem", height=78)
with h_brand:
    st.markdown('<div class="cb-brand"><span class="word">Cite<b>Bridge</b></span>'
                '<span class="sub">Zotero ↔ Gemini Notebook</span></div>', unsafe_allow_html=True)
with h_who:
    st.markdown(f'<div class="cb-who">Signed in as <b>{ui.esc(account)}</b></div>',
                unsafe_allow_html=True)

VIEWS = ["Your notebooks", "Add a collection", "Settings", "History"]
if "goto" in ss:
    ss.nav = ss.pop("goto")
ss.setdefault("nav", VIEWS[0] if by_collection else VIEWS[1])
picked_view = st.segmented_control("Navigate", VIEWS, key="nav", label_visibility="collapsed")
view = picked_view or ss.get("last_view", VIEWS[0])     # clicking the active item deselects it
ss.last_view = view

collections, read_mode, zot_error = collections_or_error()
paths = ui.collection_paths(collections)
names = {c.key: c.name for c in collections}

# setup strip — shown until every step is done
g_step = ("done", "Google", f"Signed in as {ui.esc(account)}")
if zot_error:
    z_step = ("todo", "Zotero", ui.esc(zot_error))
elif read_mode == "web":
    z_step = ("warn", "Zotero", "Reading from zotero.org. For speed and PDFs stored on this "
              "computer, turn on <b>Zotero → Settings → Advanced → Allow other applications on "
              "this computer to communicate with Zotero</b>.")
else:
    z_step = ("done", "Zotero", "Reading from Zotero desktop on this computer.")
n_step = (("done", "First notebook", f"{len(overview)} notebook(s) in Gemini Notebook.")
          if overview else ("todo", "First notebook", "Pick a collection under “Add a collection”."))
if any(s[0] != "done" for s in (g_step, z_step, n_step)):
    st.markdown(ui.steps([g_step, z_step, n_step]), unsafe_allow_html=True)


# ══════════════════ PREVIEW + SEND (shared) ══════════════════

def show_results(scope: str):
    for r in ss.results.pop(scope, None) or []:
        (st.success if r["ok"] else st.warning)(r["summary"] or f"{r['name']}: not sent")
        for f in r["problems"]:
            st.error(f)
        for url in r["links"]:
            st.link_button("Open in Gemini Notebook ↗", url)


def render_plans(scope: str):
    if ss.get("plans_account") != account:      # plans belong to the account that made them
        ss.plans = {}
    plans = ss.plans.get(scope) or []
    if not plans:
        return
    with st.container(key=f"panel_plan_{scope}"):
        for p in plans:
            st.markdown(ui.plan_html(p, paths, open_first=len(plans) == 1), unsafe_allow_html=True)
            for w in p.warnings:
                st.warning(w)
        if all(p.is_noop for p in plans):
            st.success("Everything here is already up to date in Gemini Notebook.")
            if st.button("Close", key=f"close_{scope}", type="tertiary"):
                ss.plans.pop(scope, None)
                st.rerun()
            return
        row = st.container(horizontal=True, gap="small", vertical_alignment="center")
        send = row.button("Send to Gemini Notebook", key=f"send_{scope}", type="primary")
        if row.button("Cancel", key=f"cancel_{scope}", type="tertiary"):
            ss.plans.pop(scope, None)
            st.rerun()
        if send:
            ss.plans.pop(scope, None)   # consume first: an interrupted run must not be re-sent stale
            rows = OrderedDict((a.display_name, "queued") for p in plans for a in
                               sorted(p.actions, key=lambda a: a.zotero_key is None))
            live = st.empty()
            live.markdown(ui.progress_html(list(rows.items())), unsafe_allow_html=True)

            def on_source(name, status):
                rows[name] = status
                live.markdown(ui.progress_html(list(rows.items())), unsafe_allow_html=True)

            results = []
            eng = engine(on_source=on_source)
            for p in plans:
                try:
                    rep = eng.execute(p)
                    results.append({"name": p.collection_name, "ok": rep.ok, "summary": rep.summary(),
                                    "problems": list(rep.failed + rep.errors), "links": list(rep.notebooks)})
                except Exception as e:
                    results.append({"name": p.collection_name, "ok": False, "summary": "",
                                    "problems": [friendly(e)], "links": []})
            try:
                eng.refresh_pending()   # e.g. citation cards added as fallbacks
            except Exception as e:
                logging.warning(f"Status refresh after send failed: {e}")
            ss.results[scope] = results
            st.rerun()


def plan_collections(scope: str, keys):
    ss.plans_account = account
    plans = []
    with st.spinner("Comparing Zotero with Gemini Notebook…"):
        eng = engine()
        for k in keys:
            try:
                plans.append(eng.plan(k, names.get(k, k)))
            except Exception as e:
                st.error(f"{ui.full_path(paths, k, names.get(k, k))}: {friendly(e)}")
    ss.plans[scope] = plans


# ══════════════════ YOUR NOTEBOOKS ══════════════════

def view_notebooks():
    if not by_collection:
        with st.container(key="card_empty"):
            st.markdown('<p class="cb-tag">Your notebooks</p><h2>Nothing in Gemini Notebook yet</h2>'
                        '<p class="cb-lede">Pick a Zotero collection and CiteBridge will build its '
                        'notebook: one source per item, named by author and year, plus a '
                        'bibliography.</p>', unsafe_allow_html=True)
            if st.button("Add a collection", type="primary", key="empty_add"):
                ss.goto = "Add a collection"
                st.rerun()
        link_panel()
        return

    last = max((r["last_synced"] or "" for r in overview), default="")
    t1, t2 = st.columns([0.7, 0.3], vertical_alignment="bottom")
    t1.markdown(f"<h1>Your notebooks</h1><p class='cb-muted'>{len(by_collection)} "
                f"collection{'s' if len(by_collection) != 1 else ''} in Gemini Notebook · last sync "
                f"{ui.ago(last)}</p>", unsafe_allow_html=True)
    if t2.button("Check processing status", use_container_width=True):
        try:
            eng = engine()
            n = eng.refresh_pending()
            eng.refresh_counts()
            st.toast(f"Updated {n} source(s)." if n else "Everything is up to date.")
            st.rerun()
        except Exception as e:
            st.error(friendly(e))

    failed_all = state.failed_sources()
    orphans_all = state.orphans()
    rd = reader()
    for ck, rows in by_collection.items():
        title = ui.full_path(paths, ck, names.get(ck) or rows[0]["display_name"])
        nb_names = {r["notebook_name"] for r in rows}
        failed = [f for f in failed_all if f.collection_key == ck]
        orphans = [o for o in orphans_all if o.notebook_name in nb_names]
        with st.container(key=f"card_{ck}"):
            st.markdown(f"<h3 style='margin:0'>{ui.esc(title)}</h3>"
                        f"<p class='cb-muted' style='margin:.1rem 0 .3rem'>Last synced "
                        f"{ui.ago(max(r['last_synced'] or '' for r in rows))}</p>", unsafe_allow_html=True)
            for r in rows:
                a, b = st.columns([0.72, 0.28], vertical_alignment="center")
                label = r["display_name"] if len(rows) > 1 else "Space used"
                a.markdown(ui.meter(r["in_notebook"], r["orphans"], CAP, label, r["added_by_you"]) + ui.notebook_badges(r),
                           unsafe_allow_html=True)
                b.link_button("Open in Gemini Notebook ↗", r["url"], use_container_width=True)

            actions = st.container(horizontal=True, gap="small")
            c1 = c2 = c3 = actions
            if c1.button("Sync changes", key=f"sync_{ck}", type="primary"):
                plan_collections(ck, [ck])
            if c2.button("Bring back new sources", key=f"back_{ck}",
                         help="Sources you added in Gemini Notebook become Zotero items."):
                if not cfg.is_zotero_writable():
                    ss.notices[ck] = [("warning", "Add your Zotero API key and library ID in Settings "
                                       "so CiteBridge can write into Zotero.")]
                else:
                    with st.spinner("Bringing sources back into Zotero…"):
                        msgs = []
                        for r in rows:
                            try:
                                rep = reverse.import_new_sources(r["notebook_name"], r["display_name"],
                                                                 writer(), zot, state, rd)
                                msgs.append(("success" if not rep.errors else "warning",
                                             rep.summary() + (" — look in the Zotero collection “From "
                                                              f"Gemini Notebook: {r['display_name']}”."
                                                              if rep.imported else "")))
                                msgs += [("error", e) for e in rep.errors]
                            except Exception as e:
                                msgs.append(("error", friendly(e)))
                        ss.notices[ck] = msgs
                        st.rerun()      # redraw the meter with the new count
            if rd is not None and c3.button("Pull notes", key=f"notes_{ck}",
                                            help="Experimental: copies your Gemini Notebook notes into Zotero."):
                with st.spinner("Pulling notes…"):
                    try:
                        rep = reverse.pull_notes(ck, names.get(ck, ""), rd, zot, state)
                        ss.notices[ck] = [("success" if not rep.errors else "warning", rep.summary())]
                    except Exception as e:
                        ss.notices[ck] = [("error", friendly(e))]

            for kind, text in ss.notices.pop(ck, []):
                getattr(st, kind)(text)
            show_results(ck)
            render_plans(ck)

            if failed or orphans:
                with st.expander(f"Needs your attention ({len(failed) + len(orphans)})"):
                    for f in failed:
                        st.markdown(f"**{md(f.display_name)}** — couldn't be added: "
                                    f"{md(explain_failure(f.error_code, f.error_message or ''))}")
                    if orphans:
                        st.markdown("Outdated sources still in the notebook. Google's API can't delete "
                                    "yet: delete them in Gemini Notebook, then tick them off here "
                                    "(CiteBridge also notices on the next sync).")
                    for o in orphans:
                        x, y = st.columns([0.8, 0.2], vertical_alignment="center")
                        x.markdown(f"**{md(o.display_name)}** — {md(o.reason)}")
                        if y.button("Deleted it", key=f"o_{o.source_name}", use_container_width=True):
                            state.resolve_orphan(o.source_name)
                            st.rerun()

    link_panel()


@st.cache_data(ttl=60, show_spinner=False)
def load_notebooks(_account: str, _refresh: int):
    return [(nb.name, nb.display_name) for nb in writer().list_notebooks()]


def link_panel():
    """Link a notebook made in Gemini Notebook to a Zotero collection, so its notes and
    sources can come back into Zotero and later syncs add to it instead of a new notebook."""
    for kind, text in ss.notices.pop("_link", []):
        getattr(st, kind)(text)
    with st.expander("Link a notebook you already have"):
        st.markdown("<p class='cb-muted'>Made a notebook in Gemini Notebook yourself? Link it to a "
                    "Zotero collection and its card appears here, with <b>Pull notes</b> and "
                    "<b>Bring back new sources</b>. The notebook keeps its name. Sources already in "
                    "it that match an item in the collection are recognised, so <b>Sync changes</b> "
                    "only adds what's missing.</p>", unsafe_allow_html=True)
        if zot_error:
            st.error(zot_error)
            return
        try:
            nbs = load_notebooks(account, ss.get("nb_refresh", 0))
        except Exception as e:
            st.error(friendly(e))
            return
        linked = {n.notebook_name for n in state.all_notebooks()}
        free_nbs = [(n, d) for n, d in nbs if n not in linked]
        free_cols = sorted((c for c in collections if c.key not in by_collection),
                           key=lambda c: ui.full_path(paths, c.key, c.name).lower())
        if not free_nbs:
            st.info("Every notebook in your Gemini Notebook account is already linked.")
            return
        a, b = st.columns(2)
        label = {n: d or f"Untitled notebook ({n.rsplit('/', 1)[-1][:8]})" for n, d in free_nbs}
        nb_pick = a.selectbox("Notebook in Gemini Notebook", [n for n, _ in free_nbs],
                              format_func=label.get, index=None, placeholder="Choose a notebook")
        col_pick = b.selectbox("Zotero collection", [c.key for c in free_cols],
                               format_func=lambda k: ui.full_path(paths, k, names.get(k, k)),
                               index=None, placeholder="Choose a collection")
        row = st.container(horizontal=True, gap="small")
        if row.button("Link", type="primary", disabled=not (nb_pick and col_pick), key="link_go"):
            with st.spinner("Linking and matching sources…"):
                try:
                    shown, matched = engine().link_existing(col_pick, nb_pick)
                    where = ui.full_path(paths, col_pick, names.get(col_pick, ""))
                    ss.notices["_link"] = [("success", f"Linked “{shown}” to {where}. "
                                            f"{matched} source(s) in it matched items in the "
                                            "collection.")]
                except Exception as e:
                    ss.notices["_link"] = [("error", friendly(e))]
            st.rerun()
        if row.button("Refresh list", type="tertiary", key="link_refresh"):
            ss.nb_refresh = ss.get("nb_refresh", 0) + 1
            st.rerun()


# ══════════════════ ADD A COLLECTION ══════════════════

def toggle_pick(key: str):
    if st.session_state.get(f"pick_{key}"):
        ss.picked.add(key)
    else:
        ss.picked.discard(key)


def view_add():
    st.markdown("<h1>Add a collection</h1>", unsafe_allow_html=True)
    if zot_error:
        st.error(zot_error)
        if st.button("Try again"):
            ss.zotero_refresh = ss.get("zotero_refresh", 0) + 1
            st.rerun()
        return
    show_results("add")
    synced = set(by_collection)
    s1, s2, s3 = st.columns([0.56, 0.22, 0.22], vertical_alignment="center")
    query = s1.text_input("Search", placeholder=f"Search {len(collections)} collections",
                          label_visibility="collapsed")
    hide_empty = s2.toggle("Hide empty", value=True)
    only_new = s3.toggle("Not yet sent", value=False)

    rows = sorted(collections, key=lambda c: ui.full_path(paths, c.key).lower())
    q = query.strip().lower()
    shown = [c for c in rows
             if (not q or q in ui.full_path(paths, c.key).lower())
             and (c.num_items or not hide_empty)
             and (c.key not in synced or not only_new)]
    with st.container(height=430 if len(shown) > 9 else "content", key="picker"):
        if not shown:
            st.markdown("<p class='cb-muted'>No collections match.</p>", unsafe_allow_html=True)
        for c in shown:
            parent, name = paths[c.key]
            label = (f"{md(parent)} › " if parent else "") + f"**{md(name)}**  ·  {c.num_items} items"
            if c.key in synced:
                label += "  :blue-badge[In Gemini Notebook]"
            st.checkbox(label, value=c.key in ss.picked, key=f"pick_{c.key}",
                        on_change=toggle_pick, args=(c.key,))
    picked = [k for k in ss.picked if k in paths]
    a, b = st.columns([0.7, 0.3], vertical_alignment="center")
    a.markdown(f"<p class='cb-muted'>{len(picked)} selected"
               + (": " + ui.esc(", ".join(ui.full_path(paths, k) for k in picked[:3]))
                  + ("…" if len(picked) > 3 else "") if picked else "") + "</p>", unsafe_allow_html=True)
    if b.button("Preview", type="primary", disabled=not picked, use_container_width=True):
        cfg.sync.enabled_collections = picked
        save()
        plan_collections("add", picked)
    render_plans("add")


# ══════════════════ SETTINGS ══════════════════

def view_settings():
    st.markdown("<h1>Settings</h1>", unsafe_allow_html=True)

    st.markdown("<h2>Google account</h2>", unsafe_allow_html=True)
    accounts = auth.signed_in_accounts()
    a1, a2, a3 = st.columns([0.5, 0.25, 0.25], vertical_alignment="bottom")
    choice = a1.selectbox("Signed-in account", accounts,
                          index=accounts.index(account) if account in accounts else 0)
    if choice != cfg.google.account:
        cfg.google.account = choice
        save()
        st.rerun()
    if a2.button("Add another account", use_container_width=True):
        do_sign_in()
    if a3.button("Sign out", use_container_width=True):
        auth.sign_out(account)
        cfg.google.account = ""
        save()
        st.rerun()
    st.caption("Personal Google accounts only for now — Google's Notebook API doesn't support "
               "work or school accounts yet.")

    st.markdown("<h2>Zotero</h2>", unsafe_allow_html=True)
    with st.form("zotero"):
        use_local = st.checkbox(
            "Read from Zotero desktop when it's running", value=cfg.zotero.use_local_api,
            help="Zotero 7: Settings → Advanced → allow other applications on this computer to "
                 "communicate with Zotero.")
        z1, z2 = st.columns(2)
        api_key = z1.text_input("API key — needed to bring things back into Zotero",
                                cfg.zotero.api_key, type="password")
        lib_id = z2.text_input("Library ID (your numeric user ID)", cfg.zotero.library_id)
        z3, z4 = st.columns(2)
        lib_type = z3.selectbox("Library type", ["user", "group"],
                                index=0 if cfg.zotero.library_type == "user" else 1)
        storage = z4.text_input("Zotero storage folder (optional fallback)",
                                cfg.zotero.local_storage_path or detect_storage_path())
        if st.form_submit_button("Save and test", type="primary"):
            cfg.zotero.use_local_api, cfg.zotero.api_key, cfg.zotero.library_id = use_local, api_key, lib_id
            cfg.zotero.library_type, cfg.zotero.local_storage_path = lib_type, storage
            save()
            ss.zotero_refresh = ss.get("zotero_refresh", 0) + 1
            ok, msg = ZoteroLibrary(cfg.zotero).test_connection()
            (st.success if ok else st.error)(msg)

    st.markdown("<h2>What gets sent</h2>", unsafe_allow_html=True)
    with st.form("sync"):
        tiers = list(TIER_LIMITS)
        tier = st.selectbox("Your Gemini Notebook plan", tiers, index=tiers.index(cfg.sync.plan_tier),
                            format_func=lambda t: f"{t.title()} — up to {TIER_LIMITS[t][1]} sources per notebook",
                            help="Big collections are split across notebooks to fit this limit.")
        bib = st.checkbox("Add a bibliography source to each notebook", cfg.sync.include_bibliography,
                          help="Lists every item with author, year, DOI and Zotero key, so Gemini cites accurately.")
        ann = st.checkbox("Add my highlights & notes", cfg.sync.include_annotations)
        cite = st.checkbox("Include items without a PDF, as a web page or citation card",
                           cfg.sync.cite_items_without_pdf)
        if st.form_submit_button("Save", type="primary"):
            cfg.sync.plan_tier, cfg.sync.include_bibliography = tier, bib
            cfg.sync.include_annotations, cfg.sync.cite_items_without_pdf = ann, cite
            save()
            st.success("Saved.")

    st.markdown("<h2>Experimental: notes and full text</h2>", unsafe_allow_html=True)
    st.markdown("<p class='cb-muted' style='max-width:70ch'>Google's Notebook API can't read notes "
                "or source text yet. This optional add-on uses an unofficial library with its own "
                "browser login, which expires every few weeks. It only ever reads.</p>",
                unsafe_allow_html=True)
    enabled = st.toggle("Use the experimental add-on", cfg.experimental.enabled)
    if enabled != cfg.experimental.enabled:
        cfg.experimental.enabled = enabled
        save()
        st.rerun()
    if cfg.experimental.enabled:
        ok, msg = ExperimentalReader.available(cfg.experimental.storage_path)
        (st.success if ok else st.warning)(msg)
        if ok and st.button("Check the experimental login"):
            good, m = ExperimentalReader(cfg.experimental.storage_path).check()
            (st.success if good else st.error)(m)

    st.markdown("<h2>Download original files</h2>", unsafe_allow_html=True)
    st.markdown("<p class='cb-muted'>Saves the web pages and files behind a notebook's web sources "
                "to a folder on this computer.</p>", unsafe_allow_html=True)
    if st.button("Load my notebooks"):
        try:
            ss.notebook_list = writer().list_notebooks()
        except Exception as e:
            st.error(friendly(e))
    nbs = ss.get("notebook_list") or []
    if nbs:
        d1, d2 = st.columns(2)
        nb = d1.selectbox("Notebook", nbs, format_func=lambda n: n.display_name)
        out = d2.text_input("Save to", str(Path.home() / "CiteBridge Downloads"))
        if st.button("Download original files", type="primary"):
            with st.spinner("Downloading…"):
                rep = reverse.download_originals(nb.name, nb.display_name, writer(), out)
            st.success(f"{rep.imported} saved, {rep.skipped} skipped (uploaded files or YouTube).")
            for e in rep.errors:
                st.error(e)


# ══════════════════ HISTORY ══════════════════

def view_history():
    st.markdown("<h1>History</h1>", unsafe_allow_html=True)
    logs = state.recent_logs(40)
    if not logs:
        st.markdown("<p class='cb-muted'>Nothing yet. Every send and import will be listed here.</p>",
                    unsafe_allow_html=True)
    st.markdown("".join(ui.log_row(*row) for row in logs), unsafe_allow_html=True)


# ══════════════════ ROUTE ══════════════════

if not ss.get("adopted"):
    try:
        adopted = engine().adopt_legacy()
        if adopted:
            st.success(f"Linked your existing notebooks from CiteBridge v1: {', '.join(adopted)}")
    except Exception as e:
        logging.warning(f"Legacy adoption skipped: {e}")
    ss.adopted = True

{"Your notebooks": view_notebooks, "Add a collection": view_add,
 "Settings": view_settings, "History": view_history}[view]()

st.markdown(ui.footer(__version__), unsafe_allow_html=True)
