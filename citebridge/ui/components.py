"""
HTML building blocks for the CiteBridge UI.

Pure functions returning HTML strings, so they're testable without Streamlit. Every
string that comes from Zotero, Google or the user goes through ``esc`` first.
"""

from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..state import ANNOTATIONS, BIBLIOGRAPHY, CARD, FILE, PDF, URL


def esc(s) -> str:
    return html.escape(str(s if s is not None else ""), quote=True)


def ago(iso: Optional[str], now: Optional[datetime] = None) -> str:
    """'just now', '12 min ago', '3 h ago', '2 days ago' (or 'never')."""
    if not iso or iso == "Never":
        return "never"
    try:
        t = datetime.fromisoformat(iso)
    except ValueError:
        return iso
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    secs = ((now or datetime.now(timezone.utc)) - t).total_seconds()
    if secs < 60:
        return "just now"
    if secs < 3600:
        return f"{int(secs // 60)} min ago"
    if secs < 86400:
        return f"{int(secs // 3600)} h ago"
    days = int(secs // 86400)
    return "yesterday" if days == 1 else f"{days} days ago"


# ── collections ──

def collection_paths(collections: Iterable) -> Dict[str, Tuple[str, str]]:
    """key → (parent path, name). Sub-collections keep their parents so that, e.g., the
    four "Railroads" collections in one library can be told apart."""
    by_key = {c.key: c for c in collections}
    out: Dict[str, Tuple[str, str]] = {}
    for c in by_key.values():
        chain, seen, p = [], {c.key}, c.parent_key
        while p and p in by_key and p not in seen:
            seen.add(p)
            chain.append(by_key[p].name)
            p = by_key[p].parent_key
        out[c.key] = (" › ".join(reversed(chain)), c.name)
    return out


def full_path(paths: Dict[str, Tuple[str, str]], key: str, fallback: str = "") -> str:
    parent, name = paths.get(key, ("", fallback or key))
    return f"{parent} › {name}" if parent else name


# ── badges, meters, steps ──

def badge(text: str, kind: str = "quiet") -> str:
    return f'<span class="cb-b {kind}">{esc(text)}</span>'


def notebook_badges(row: dict) -> str:
    bits = []
    if row["ready"]:
        bits.append(badge(f"{row['ready']} ready", "ok"))
    if row["processing"]:
        bits.append(badge(f"{row['processing']} processing", "wait"))
    if row["failed"]:
        bits.append(badge(f"{row['failed']} failed", "bad"))
    if row["orphans"]:
        bits.append(badge(f"{row['orphans']} to clean up", "wait"))
    return f'<div class="cb-badges">{"".join(bits) or badge("Empty")}</div>'


def meter(in_notebook: int, outdated: int, cap: int, label: str = "Space used", added: int = 0) -> str:
    """Bar of the notebook's source slots: CiteBridge's current sources (navy), sources
    you added in Gemini Notebook (blue), outdated ones waiting to be deleted (gold)."""
    cap = max(cap, 1)
    cur = max(in_notebook - outdated - added, 0)
    pct = lambda n: f"{min(100.0, 100.0 * n / cap):.1f}%"  # noqa: E731
    hints = ([f"{added} added by you"] if added else []) + ([f"{outdated} outdated"] if outdated else [])
    hint = "".join(f" · {h}" for h in hints)
    return (f'<div class="cb-meter"><div class="row"><span>{esc(label)}{esc(hint)}</span>'
            f'<b>{in_notebook} / {cap} sources</b></div>'
            f'<div class="bar" role="img" aria-label="{in_notebook} of {cap} sources used">'
            f'<span class="cur" style="width:{pct(cur)}"></span>'
            f'<span class="you" style="width:{pct(added)}"></span>'
            f'<span class="old" style="width:{pct(outdated)}"></span></div></div>')


def steps(items: Sequence[Tuple[str, str, str]]) -> str:
    """items: (state, title, detail) with state in done | warn | todo. Detail may hold
    trusted HTML (callers escape anything that came from outside)."""
    cells = []
    for i, (state, title, detail) in enumerate(items, 1):
        mark = "✓" if state == "done" else ("!" if state == "warn" else str(i))
        cells.append(f'<div class="cb-step {state}"><span class="n">{mark}</span><div>'
                     f'<div class="t">{esc(title)}</div><div class="d">{detail}</div></div></div>')
    return f'<div class="cb-steps">{"".join(cells)}</div>'


# ── plan preview ──

_GROUPS = [  # (kinds, what, why)
    ((PDF, FILE), "PDF{s} uploaded", "the full text from your Zotero attachment"),
    ((URL,), "web page{s}", "Gemini reads the public link directly"),
    ((CARD,), "citation card{s}", "no PDF in Zotero, so the reference, abstract and your notes go in"),
    ((BIBLIOGRAPHY,), "bibliography", "every item with author, year, DOI and Zotero key"),
    ((ANNOTATIONS,), "highlights & notes digest", "your Zotero highlights and child notes"),
]
_REASONS = {"changed": "updated", "missing": "re-adding — deleted in Gemini Notebook",
            "retry": "retrying", "fallback": "replacing a page Google couldn't read"}


def plan_html(plan, paths: Optional[Dict[str, Tuple[str, str]]] = None, open_first: bool = False) -> str:
    title = full_path(paths or {}, plan.collection_key, plan.collection_name)
    nbs = []
    for t in plan.notebooks:
        state = "new notebook" if t.existing is None else ("renamed" if t.rename else "existing notebook")
        nbs.append(f"{esc(t.display_name)} <span class='cb-muted'>({state})</span>")
    out = [f'<div class="cb-plan"><h3>{esc(title)}</h3>',
           f'<p class="cb-muted" style="margin:0 0 .5rem">Into {", ".join(nbs) or "its notebook"}'
           f'{" · " + str(plan.unchanged) + " already up to date" if plan.unchanged else ""}</p>']
    first = True
    for kinds, what, why in _GROUPS:
        acts = [a for a in plan.actions if a.source_kind in kinds]
        if not acts:
            continue
        n = len(acts)
        label = what.replace("{s}", "" if n == 1 else "s")
        if kinds in ((BIBLIOGRAPHY,), (ANNOTATIONS,)):
            label = label[0].upper() + label[1:]
        items = "".join(
            f"<li>{esc(a.display_name)}"
            + (f'<span class="r">{esc(_REASONS[a.reason])}</span>' if a.reason in _REASONS else "")
            + "</li>" for a in acts)
        opened = " open" if (open_first and first) else ""
        out.append(f'<details class="cb-group"{opened}><summary><span class="k">{n}</span>'
                   f'<span class="what">{esc(label)}</span><span class="why">— {esc(why)}</span></summary>'
                   f"<ul>{items}</ul></details>")
        first = False
    if plan.skips:
        items = "".join(f"<li>{esc(s.title)} <span class='cb-muted'>— {esc(s.reason)}</span></li>"
                        for s in plan.skips)
        out.append(f'<details class="cb-group"><summary><span class="k">{len(plan.skips)}</span>'
                   f'<span class="what">skipped</span><span class="why">— won\'t be sent</span></summary>'
                   f"<ul>{items}</ul></details>")
    if plan.orphans:
        out.append(f'<div class="cb-group"><span class="cb-b wait">{len(plan.orphans)} outdated</span> '
                   f'<span class="cb-muted">removed or replaced in Zotero — delete them in Gemini '
                   f'Notebook afterwards (listed on the notebook\'s card).</span></div>')
    out.append("</div>")
    return "".join(out)


# ── live progress ──

STATUS_LABELS = {"queued": "Queued", "sending": "Sending…", "processing": "Processing…",
                 "ready": "Ready", "card": "Sent as citation card", "failed": "Failed",
                 "skipped": "Skipped", "error": "Error"}


def progress_html(rows: List[Tuple[str, str]]) -> str:
    items = "".join(f'<div class="it"><span class="nm">{esc(n)}</span>'
                    f'<span class="st {esc(s)}">{esc(STATUS_LABELS.get(s, s))}</span></div>'
                    for n, s in rows)
    return f'<div class="cb-prog" role="status" aria-live="polite">{items}</div>'


# ── misc ──

def log_row(ts: str, action: str, status: str, details: str) -> str:
    kind = {"success": "ok", "partial": "wait"}.get(status, "bad")
    label = {"sync": "Sent to Gemini Notebook", "import_sources": "Brought sources back",
             "pull_notes": "Pulled notes"}.get(action, action.replace("_", " ").capitalize())
    return (f'<div class="cb-log"><span class="when">{esc(ts.replace("T", " ")[:16])}</span>'
            f'<div><span class="what">{esc(label)}</span> {badge(status, kind)}'
            f'<div class="cb-muted">{esc(details or "")}</div></div></div>')


def footer(version: str) -> str:
    return (f'<div class="cb-foot"><span>CiteBridge {esc(version)}</span>'
            f'<span>A VossAI Labs tool by Rob Voss, Ph.D.</span>'
            f'<a href="https://vossaiconsulting.com/pages/citebridge-privacy.html" target="_blank" '
            f'rel="noopener">Privacy</a>'
            f'<a href="https://vossaiconsulting.com/pages/citebridge-terms.html" target="_blank" '
            f'rel="noopener">Terms</a>'
            f'<span>Not affiliated with Zotero or Google.</span></div>')
