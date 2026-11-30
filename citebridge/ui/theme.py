"""VAIC navy-and-gold theme for CiteBridge (tokens from the VAIC design system)."""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=Manrope:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --navy-deep:#0d2137; --navy:#1a3a5c; --blue:#2c5282; --blue-mid:#3a7bc8; --blue-light:#e6edf5;
  --gold-dark:#6b4f10; --gold-muted:#8a7430; --gold:#d4a84b; --gold-warm:#e8d5a0; --gold-cream:#f0ead6;
  --cream:#f8f5ed; --white:#ffffff; --mono-bg:rgba(26,58,92,0.06);
  --border:#e0dbd0; --border-heavy:#d6cdb5;
  --text:#3d3d3a; --muted:#6b6b65;
  --ok:#1a7a4f; --ok-bg:rgba(26,122,79,0.1); --bad:#b83030; --bad-bg:rgba(184,48,48,0.1);
  --wait:#6b4f10; --wait-bg:rgba(212,168,75,0.14); --info:#2c5282; --info-bg:rgba(26,58,92,0.08);
  --serif:'DM Serif Display', Georgia, serif; --sans:'Manrope', 'Helvetica Neue', sans-serif;
  --mono:'IBM Plex Mono', ui-monospace, monospace;
  --ease: cubic-bezier(0.22, 1, 0.36, 1);
}

/* ── Streamlit chrome ── */
html, body, .stApp, [data-testid="stMarkdownContainer"], button, input, textarea, select, label {
  font-family: var(--sans) !important; }
.stApp { background: var(--cream); color: var(--text); }
header[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu, footer { display: none !important; }
[data-testid="stMainBlockContainer"] { padding-top: 1.25rem; padding-bottom: 3rem; max-width: 1180px; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {
  font-size: 15px; line-height: 1.65; }
h1, h2, h3, .cb-serif { font-family: var(--serif) !important; font-weight: 400 !important;
  color: var(--navy) !important; letter-spacing: 0 !important; }
h1 { font-size: 34px !important; line-height: 1.15 !important; }
h2 { font-size: 24px !important; }
h3 { font-size: 19px !important; }
a { color: var(--blue); }
:focus-visible { outline: 2px solid var(--gold) !important; outline-offset: 2px; }

/* buttons: navy primary, outline secondary, gold for the one featured action */
[data-testid^="stBaseButton"], [data-testid^="stBaseLinkButton"] {
  border-radius: 8px !important; font-weight: 600 !important; font-size: 13.5px !important;
  padding: 0.45rem 1.1rem !important; transition: transform .12s var(--ease), opacity .15s; }
[data-testid^="stBaseButton"]:active, [data-testid^="stBaseLinkButton"]:active { transform: translateY(1px); }
[data-testid="stBaseButton-primary"] { background: var(--navy) !important; border-color: var(--navy) !important;
  color: var(--cream) !important; }
[data-testid="stBaseButton-primary"]:hover { background: var(--blue) !important; border-color: var(--blue) !important; }
[data-testid="stBaseButton-secondary"], [data-testid="stBaseLinkButton-secondary"] {
  background: transparent !important; border: 1px solid var(--border-heavy) !important; color: var(--navy) !important; }
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stBaseLinkButton-secondary"]:hover {
  border-color: var(--navy) !important; }
[class*="st-key-gold"] [data-testid^="stBaseButton"] { background: var(--gold) !important;
  border-color: var(--gold) !important; color: var(--navy-deep) !important; font-size: 15px !important;
  padding: 0.7rem 1.6rem !important; }
[class*="st-key-gold"] [data-testid^="stBaseButton"]:hover { background: #dcb560 !important; }
[data-testid="stBaseButton-tertiary"] { color: var(--blue) !important; padding-left: 0 !important; }

/* inputs */
[data-baseweb="input"], [data-baseweb="input"] input, [data-baseweb="base-input"], [data-baseweb="select"] > div, textarea {
  background: var(--white) !important; border-color: var(--border-heavy) !important; border-radius: 8px !important; }

/* navigation: the segmented control becomes an underlined nav */
[class*="st-key-nav"], [class*="st-key-nav"] [data-testid="stButtonGroup"] { width: 100% !important; }
[class*="st-key-nav"] [role="radiogroup"] { gap: 1.9rem; border-bottom: 1px solid var(--border-heavy);
  width: 100%; flex-wrap: wrap; margin-bottom: .6rem; }
[class*="st-key-nav"] [data-testid="stButtonGroup"] button {
  background: transparent !important; border: none !important; border-radius: 0 !important;
  color: var(--gold-muted) !important; font-weight: 600 !important; font-size: 14px !important;
  padding: 0.35rem 0 0.6rem !important; margin-bottom: -1px; border-bottom: 2px solid transparent !important;
  box-shadow: none !important; }
[class*="st-key-nav"] [data-testid="stButtonGroup"] button:hover { color: var(--navy) !important; }
[class*="st-key-nav"] [data-testid="stButtonGroup"] button[kind$="Active"],
[class*="st-key-nav"] [data-testid="stButtonGroup"] button[aria-checked="true"] {
  color: var(--navy) !important; border-bottom-color: var(--gold) !important; }

@media (max-width: 640px) {
  [class*="st-key-nav"] [role="radiogroup"] { gap: .95rem; }
  [class*="st-key-nav"] [data-testid="stButtonGroup"] button { font-size: 13px !important; }
}
/* cards: white on cream, warm hairline, no shadow */
[class*="st-key-card"] { background: var(--white); border: 1px solid var(--border);
  border-radius: 12px; padding: 1.35rem 1.5rem 1.1rem; }
[class*="st-key-panel"] { background: var(--white); border: 1px solid var(--border);
  border-radius: 12px; padding: 1rem 1.1rem; }
[data-testid="stExpander"] details { border: 1px solid var(--border) !important; border-radius: 8px !important;
  background: var(--cream); }
[data-testid="stExpander"] summary { font-weight: 600; color: var(--navy); }

/* collection list */
[class*="st-key-picker"] { background: var(--white); border: 1px solid var(--border); border-radius: 12px;
  padding: 0.4rem 1rem; }
[class*="st-key-picker"] [data-testid="stElementContainer"], [class*="st-key-picker"] [data-testid="stCheckbox"] {
  width: 100% !important; }
[class*="st-key-picker"] [data-testid="stCheckbox"] { padding: 0.42rem 0; border-bottom: 1px solid #efe9dc; }
[class*="st-key-picker"] [data-testid="stElementContainer"]:last-child [data-testid="stCheckbox"] { border-bottom: none; }
[class*="st-key-picker"] [data-testid="stCheckbox"] p { font-size: 14.5px; }

/* ── CiteBridge pieces ── */
.cb-tag { font-size: 11.5px; font-weight: 600; letter-spacing: .09em; text-transform: uppercase;
  color: var(--gold-muted); margin: 0 0 .35rem; }
.cb-lede { font-size: 16.5px; line-height: 1.65; color: var(--text); max-width: 56ch; margin: .4rem 0 1.4rem; }
.cb-muted { color: var(--muted); font-size: 13.5px; }
.cb-mono { font-family: var(--mono); font-size: 12.5px; color: var(--blue); background: var(--mono-bg);
  padding: 1px 6px; border-radius: 5px; }

.cb-brand { display:flex; align-items:baseline; gap:.6rem; margin-top: 10px; }
.cb-brand .word { font-family: var(--serif); font-size: 30px; color: var(--navy); line-height: 1; }
.cb-brand .word b { color: var(--gold-muted); font-weight: 400; }
.cb-brand .sub { font-size: 13px; color: var(--gold-muted); font-weight: 600; }
.cb-who { text-align: right; font-size: 13px; color: var(--muted); margin-top: 14px; }
.cb-who b { color: var(--navy); font-weight: 600; }

.cb-badges { display:flex; flex-wrap:wrap; gap:6px; margin:.2rem 0 .6rem; }
.cb-b { display:inline-flex; align-items:center; gap:5px; font-size:12px; font-weight:600;
  padding:3px 10px; border-radius:8px; }
.cb-b.ok { color:var(--ok); background:var(--ok-bg); } .cb-b.bad { color:var(--bad); background:var(--bad-bg); }
.cb-b.wait { color:var(--wait); background:var(--wait-bg); } .cb-b.info { color:var(--info); background:var(--info-bg); }
.cb-b.quiet { color:var(--muted); background:var(--mono-bg); }

.cb-meter { margin:.55rem 0 .2rem; }
.cb-meter .row { display:flex; justify-content:space-between; font-size:13px; color:var(--muted); margin-bottom:5px; }
.cb-meter .row b { color:var(--navy); font-family: var(--mono); font-weight:500; font-size: 12.5px; }
.cb-meter .bar { height:6px; background:var(--gold-cream); border-radius:6px; overflow:hidden; display:flex; }
.cb-meter .bar span { display:block; height:100%; }
.cb-meter .bar .cur { background:var(--navy); } .cb-meter .bar .you { background:var(--blue-mid); }
.cb-meter .bar .old { background:var(--gold); }

/* setup strip */
.cb-steps { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); border:1px solid var(--border);
  border-radius:12px; background:var(--white); margin: .2rem 0 1.4rem; }
.cb-step { padding:.95rem 1.1rem; display:flex; gap:.75rem; align-items:flex-start; }
.cb-step + .cb-step { border-left:1px solid var(--border); }
.cb-step .n { flex:none; width:26px; height:26px; border-radius:50%; display:grid; place-items:center;
  font-family:var(--mono); font-size:12px; font-weight:500; border:1px solid var(--border-heavy); color:var(--gold-muted); }
.cb-step.done .n { background:var(--navy); border-color:var(--navy); color:var(--cream); }
.cb-step.warn .n { background:var(--wait-bg); border-color:var(--gold); color:var(--gold-dark); }
.cb-step .t { font-weight:700; color:var(--navy); font-size:14px; }
.cb-step .d { font-size:13px; color:var(--muted); line-height:1.5; margin-top:2px; }
@media (max-width: 760px) { .cb-steps { grid-template-columns: 1fr; }
  .cb-step + .cb-step { border-left:none; border-top:1px solid var(--border); } }

/* plan preview */
.cb-plan h3 { margin: 0 0 .15rem; }
.cb-group { border-top: 1px solid #efe9dc; padding: .65rem 0 .55rem; }
.cb-group summary { cursor:pointer; list-style:none; display:flex; align-items:baseline; gap:.6rem; }
.cb-group summary::-webkit-details-marker { display:none; }
.cb-group summary .k { font-family: var(--mono); font-size: 12px; color: var(--navy); background: var(--mono-bg);
  border-radius: 5px; padding: 1px 7px; min-width: 2.2em; text-align: center; }
.cb-group summary .what { font-weight: 700; color: var(--navy); font-size: 14.5px; }
.cb-group summary .why { color: var(--muted); font-size: 13px; }
.cb-group summary::after { content: "Show"; margin-left: auto; font-size: 12px; color: var(--blue); font-weight: 600; }
.cb-group[open] summary::after { content: "Hide"; }
.cb-group ul { margin: .45rem 0 .1rem 0; padding-left: 2.9rem; }
.cb-group li { font-size: 13.5px; line-height: 1.55; color: var(--text); }
.cb-group li .r { font-size: 11.5px; font-weight: 600; color: var(--gold-dark); background: var(--wait-bg);
  border-radius: 6px; padding: 0 6px; margin-left: 6px; }

/* live progress */
.cb-prog { display:grid; gap: 2px; margin-top: .3rem; }
.cb-prog .it { display:grid; grid-template-columns: 1fr auto; gap: 1rem; align-items:center;
  padding: .42rem .2rem; border-bottom: 1px solid #efe9dc; font-size: 13.5px; }
.cb-prog .it .nm { color: var(--text); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.cb-prog .it .st { font-size: 12px; font-weight: 600; border-radius: 8px; padding: 2px 10px; }
.cb-prog .queued { color: var(--muted); background: var(--mono-bg); }
.cb-prog .sending, .cb-prog .processing { color: var(--wait); background: var(--wait-bg); animation: cbpulse 1.4s var(--ease) infinite; }
.cb-prog .ready { color: var(--ok); background: var(--ok-bg); }
.cb-prog .card { color: var(--info); background: var(--info-bg); }
.cb-prog .failed, .cb-prog .error { color: var(--bad); background: var(--bad-bg); }
.cb-prog .skipped { color: var(--muted); background: var(--mono-bg); }
@keyframes cbpulse { 50% { opacity: .55; } }
@media (prefers-reduced-motion: reduce) { .cb-prog .sending, .cb-prog .processing { animation: none; } }

/* history */
.cb-log { display:grid; grid-template-columns: 9.5rem 1fr; gap: .2rem 1.2rem; padding: .7rem 0;
  border-bottom: 1px solid #efe9dc; font-size: 13.5px; }
.cb-log .when { color: var(--muted); font-family: var(--mono); font-size: 12px; padding-top: 2px; }
.cb-log .what { color: var(--navy); font-weight: 700; }

/* splash */
h1.cb-hero-title { font-family: var(--serif); color: var(--navy); font-size: clamp(36px, 4vw, 54px) !important;
  line-height: 1.06 !important; margin: .3rem 0 1.1rem !important; max-width: 15ch; padding: 0 !important; }
.cb-hero-title em { font-style: italic; color: var(--gold-muted); }
.cb-flow { margin: 2.2rem 0 0; display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 0;
  border-top: 1px solid var(--border-heavy); }
.cb-flow div { padding: 1.1rem 1.4rem 0 0; }
.cb-flow div + div { padding-left: 1.4rem; border-left: 1px solid var(--border); }
.cb-flow .num { font-family: var(--mono); color: var(--gold-muted); font-size: 12px; }
.cb-flow .h { font-family: var(--serif); color: var(--navy); font-size: 19px; margin: .15rem 0 .25rem; }
.cb-flow p { font-size: 13.5px !important; color: var(--muted); line-height: 1.55 !important; margin: 0; }
@media (max-width: 760px) { .cb-flow { grid-template-columns: 1fr; }
  .cb-flow div + div { padding-left: 0; border-left: none; border-top: 1px solid var(--border); } }
.cb-fine { font-size: 12.5px; color: var(--muted); margin-top: .6rem; }
.cb-foot { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--border-heavy);
  font-size: 12.5px; color: var(--muted); display:flex; flex-wrap:wrap; gap: .4rem 1.2rem; }
.cb-foot a { color: var(--gold-muted); text-decoration: none; font-weight: 600; }
.cb-foot a:hover { color: var(--navy); }
</style>
"""
