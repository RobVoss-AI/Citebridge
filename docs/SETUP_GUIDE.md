# CiteBridge v2 — Setup Guide

Connect your Zotero library to **Gemini Notebook** (formerly NotebookLM). Setup takes about
10 minutes, once. The fast path comes first; the full walkthrough and troubleshooting follow.

---

## ⚠️ Read this first

1. **Use a personal Google account.** Gemini Notebook's API doesn't support work or school
   (Google Workspace) accounts yet.
2. **Open Gemini Notebook once** at [notebook.google.com](https://notebook.google.com) with that
   account before your first sync, so your account exists there.
3. **You need Python 3.10 or newer.** Check with `python3 --version`.
4. **CiteBridge is in early access.** Until Google finishes reviewing the app, only approved testers
   can sign in. [Request access](https://meetings-na2.hubspot.com/rob-voss) and you'll be added and sent
   the CiteBridge download, which includes the Google sign-in file (`oauth_client.json`).

---

## Fast path

```bash
cd ~/Downloads/CiteBridge                # the CiteBridge download you were sent
chmod +x setup.sh && ./setup.sh          # Windows: double-click setup.bat
source .venv/bin/activate                # Windows: .venv\Scripts\activate
streamlit run app.py
```

In the CiteBridge tab that opens in your browser:
1. Click **Sign in with Google** and approve access to your notebooks.
2. Open **Zotero 7 desktop** (CiteBridge reads your library from it).
3. Go to **Add a collection**, tick a collection, click **Preview**, then **Send to Gemini Notebook**.

---

## Detailed walkthrough

### 1. Install

In the CiteBridge folder, run `setup.sh` (macOS/Linux) or `setup.bat` (Windows). It creates a private
Python environment, installs CiteBridge, and puts the Google sign-in file in place
(`~/.citebridge/oauth_client.json`). When it asks about the **experimental add-on**, answer **N**
unless you want notes pulled back into Zotero (see step 8).

Prefer to clone from GitHub? That works too, but the sign-in file isn't in the repository: copy the
`oauth_client.json` you were sent into the folder before running setup.

Manual install, if you prefer:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p ~/.citebridge && cp oauth_client.json ~/.citebridge/
```

### 2. Let CiteBridge read Zotero

Open **Zotero 7** → **Settings → Advanced** → tick **Allow other applications on this computer to
communicate with Zotero**. Keep Zotero open while you sync. No API key is needed to *send* to
Gemini Notebook.

> No Zotero desktop on this computer? Add a Zotero API key in **Settings** instead (step 7) and
> CiteBridge reads through zotero.org.

### 3. Start the app and sign in

```bash
source .venv/bin/activate
streamlit run app.py
```

CiteBridge opens at <http://localhost:8501>. It only listens on your own computer. On the welcome
page, click **Sign in with Google**. A browser tab asks you to let CiteBridge see and manage your
Gemini Notebook notebooks. **Tick that box:** Google lets you untick it, and CiteBridge can't work
without it. Your sign-in is stored only on this computer (`~/.citebridge/accounts/`).

> During early access Google may show an **“unverified app”** screen (choose **Advanced → Go to
> CiteBridge**) and ask you to sign in again about once a week.

Until everything is connected, a checklist at the top of the app shows what's left: Google, Zotero,
and your first notebook. Each step says how to fix it.

### 4. Check what gets sent

Open **Settings → What gets sent**:
- **Your Gemini Notebook plan** (Free, Plus, Pro, Ultra) sets how many sources fit in one notebook
  (50 on Free). Collections that don't fit are split into *Name (1/2)*, *Name (2/2)*… automatically.
- **Add a bibliography source to each notebook**: lists every item with author, year, DOI and
  Zotero key, so Gemini cites your sources correctly. Recommended.
- **Add my highlights & notes**: your PDF annotations and Zotero notes, gathered into one source.
- **Include items without a PDF**: sent as a web page (blog posts, videos, news) or as a citation
  card (everything else).

All are on by default. Click **Save** after changing anything.

### 5. Send your first collection

Go to **Add a collection**. Search by name; each collection shows its full path (e.g.
*Oklahoma › Railroads*) so same-named collections are easy to tell apart. **Hide empty** and
**Not yet sent** narrow the list; collections already sent carry an **In Gemini Notebook** badge.

Tick one or more collections and click **Preview**. Nothing is sent yet: the preview groups what
will be created (PDFs, web pages, citation cards, bibliography, highlights) and says why each item
is included. Click **Send to Gemini Notebook** to go ahead, or **Cancel**.

While it sends, each source shows its progress: *Sending → Processing → Ready*. Sources appear in
your notebook named **Author (Year) — Title**. When it's done you'll see a summary and an
**Open in Gemini Notebook ↗** button.

### 6. Your notebooks

**Your notebooks** is the home screen once you've sent something. Each collection has a card with:
- a **space meter**: how many of your plan's sources the notebook uses, including sources you added
  yourself in Gemini Notebook and outdated copies still taking up room;
- badges for sources that are ready, still processing, or failed;
- **Open in Gemini Notebook ↗**;
- **Sync changes**: previews and sends only what's new or changed in Zotero since last time;
- **Bring back new sources** (step 7);
- **Needs your attention**, when something failed or an outdated copy is waiting to be deleted
  (see *Cleanup* below).

**Check processing status** (top right) asks Google for the latest state of anything still
processing and refreshes the counts.

**History** lists every send and import.

### 7. Bring research back into Zotero

Writing into Zotero needs a Zotero API key. Go to
[zotero.org/settings/keys](https://www.zotero.org/settings/keys) → **Create new private key** → allow
library access **and write access**. In CiteBridge, open **Settings → Zotero**, paste the key and your
numeric **Library ID** (shown on that same Zotero page as “Your userID for use in API calls”), and
click **Save and test**.

Then on a notebook's card, click **Bring back new sources**. Web pages, videos and Discover results
you added in Gemini Notebook become Zotero items, with their original links, in a collection called
**From Gemini Notebook: <notebook name>**.

> **Group libraries:** in **Settings → Zotero**, set **Library type** to *group* and use the group's
> ID as the Library ID. Group libraries are read through zotero.org, so the API key is required.

### 8. (Optional) Experimental: pull notes back

Gemini Notebook's official API can't read notes or source text yet. The experimental add-on can,
using an unofficial library with its own browser login that **expires every few weeks**. It only
ever reads from Gemini Notebook.

```bash
pip install -r requirements-experimental.txt
playwright install chromium
notebooklm login
```

Then in **Settings → Experimental: notes and full text**, turn on **Use the experimental add-on**.
A **Pull notes** button appears on each notebook card. Each note attaches to the Zotero item it cites
by author and year; notes that cite several sources (or none) are saved together as one note on the
collection, never guessed.

### Other settings

- **Google account**: switch between signed-in accounts, **Add another account**, or **Sign out**.
- **Download original files**: saves the web pages and files behind a notebook's web sources to a
  folder on your computer.

---

## Cleanup: why sources pile up

Gemini Notebook's API can't delete yet. When you replace a PDF or remove an item from a collection,
the old source stays in the notebook and uses one of its source slots. These outdated copies are
listed under **Needs your attention** on the notebook's card. Delete them in Gemini Notebook, then
click **Deleted it**, or just sync again; CiteBridge notices they're gone.

---

## Troubleshooting

| You see | Do this |
|---|---|
| “CiteBridge's Google sign-in file is missing” | Copy `oauth_client.json` from your CiteBridge download to `~/.citebridge/`. |
| “Access blocked” or “access_denied” from Google | Your account isn't an approved tester yet. [Request access](https://meetings-na2.hubspot.com/rob-voss), using the Google account you'll sign in with. |
| “Google didn't give CiteBridge access to your notebooks” | Sign in again and tick the box that lets CiteBridge see and manage your Gemini Notebook notebooks. |
| “Google Workspace (work/school) accounts aren't supported” | Sign out (Settings → Google account) and sign in with a personal Gmail account. |
| “This Google account hasn't used Gemini Notebook yet” | Open [notebook.google.com](https://notebook.google.com) once with that account, then retry. |
| “Your Google sign-in has expired” | Click **Sign in with Google** again. (About weekly during early access.) |
| “Can't read your Zotero library” | Open Zotero 7 and enable the setting in step 2, or add an API key in Settings. |
| The checklist says “Reading from zotero.org” | It works, but it is slower and may miss PDFs stored only on your computer. Enable the setting in step 2. |
| A source failed: *behind a paywall* or *could not be reached* | Web pages that fail are automatically replaced by a citation card. |
| A source failed: *reached its source limit* | The notebook is full. Delete outdated copies (see Cleanup), or set your real plan in **Settings → What gets sent**. |
| A YouTube source failed with an internal error | The video has no transcript; Gemini Notebook can't use it. |
| **Bring back new sources** asks for an API key | Add your Zotero API key and Library ID in **Settings → Zotero** (step 7). |
| “Experimental login expired” | Run `notebooklm login` again (only affects the experimental add-on). |

---

*Built by [Voss AI Consulting](https://www.vossaiconsulting.com). Want it set up for you?
[Book a call](https://meetings-na2.hubspot.com/rob-voss).*
