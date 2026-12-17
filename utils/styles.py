"""
All custom CSS of the web interface lives here, so app.py stays readable.

Design notes
------------
* One memorable element: the hero shows a sentence with its answer highlighted
  like a marker pen, next to the question made from it. The same yellow
  highlighter is reused for correct answers.
* Everything else is quiet: white cards with thin borders, one navy ink colour,
  one cobalt accent. The left edge of every question card encodes difficulty.
* Fonts: Source Serif 4 for reading text, IBM Plex Sans for the interface. If
  the fonts cannot be downloaded (offline), system fonts are used instead.
"""

INK = "#14213D"
PAPER = "#F6F7FB"
COBALT = "#2B4ACB"
MARKER = "#FFE066"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600;8..60,700&display=swap');

:root {{
  --ink: {INK}; --paper: {PAPER}; --cobalt: {COBALT}; --marker: {MARKER};
  --line: #D8DDEA; --muted: #5B6783; --card: #FFFFFF;
  --easy: #2E9E6B; --medium: #D69A12; --hard: #C8423B;
  --serif: 'Source Serif 4', Georgia, 'Times New Roman', serif;
  --sans: 'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif;
}}
html, body, [class*="css"], .stMarkdown, .stTextArea textarea, .stSelectbox, .stRadio, button {{
  font-family: var(--sans);
}}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1180px; }}

/* ---------- hero ---------- */
.hero {{
  background: var(--ink); color: #F4F6FC; border-radius: 14px;
  padding: 28px 34px 26px; margin-bottom: 18px;
}}
.hero h1 {{
  font-family: var(--serif); font-weight: 700; font-size: 2.05rem; line-height: 1.15;
  letter-spacing: -0.01em; margin: 0 0 8px 0; color: #FFFFFF; padding: 0;
}}
.hero p.lead {{ font-size: 1.0rem; line-height: 1.55; max-width: 640px; margin: 0 0 20px 0; color: #C9D2EA; }}
.demo {{ display: grid; grid-template-columns: 92px 1fr; row-gap: 8px; column-gap: 12px;
  font-family: var(--serif); font-size: 1.08rem; align-items: baseline; }}
.demo .tag {{ font-family: var(--sans); font-size: 0.78rem; color: #93A0C4; }}
.demo .src, .demo .qst {{ color: #FFFFFF; }}
.demo mark {{ background: var(--marker); color: var(--ink); padding: 1px 5px; border-radius: 3px; }}
@media (max-width: 640px) {{
  .hero {{ padding: 20px 18px; }} .hero h1 {{ font-size: 1.5rem; }}
  .demo {{ grid-template-columns: 1fr; }}
}}

/* ---------- stat tiles ---------- */
.stat {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px 16px; }}
.stat .v {{ font-family: var(--serif); font-size: 1.65rem; font-weight: 600; color: var(--ink); line-height: 1.1; }}
.stat .l {{ font-size: 0.8rem; color: var(--muted); margin-top: 2px; }}

/* ---------- generic card / notes ---------- */
.card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 16px 20px; margin: 8px 0 14px; }}
.why {{ border-left: 3px solid var(--cobalt); background: #EEF2FD; border-radius: 0 8px 8px 0;
  padding: 10px 14px; font-size: 0.92rem; color: var(--ink); margin: 4px 0 14px; }}
.why b {{ color: var(--cobalt); }}
.muted {{ color: var(--muted); font-size: 0.88rem; }}
.empty {{ border: 1.5px dashed #B4BDD6; border-radius: 12px; padding: 26px 24px; text-align: left; background: #FBFCFF; }}
.empty h3 {{ font-family: var(--serif); margin: 0 0 6px 0; padding: 0; font-size: 1.25rem; }}

/* ---------- question card ---------- */
.q-card {{ background: var(--card); border: 1px solid var(--line); border-left: 5px solid var(--medium);
  border-radius: 10px; padding: 14px 20px 14px 18px; margin: 0 0 12px; }}
.q-card.easy {{ border-left-color: var(--easy); }}
.q-card.medium {{ border-left-color: var(--medium); }}
.q-card.hard {{ border-left-color: var(--hard); }}
.q-meta {{ font-size: 0.8rem; color: var(--muted); margin-bottom: 6px; display: flex; flex-wrap: wrap; gap: 4px 14px; }}
.q-meta b {{ color: var(--ink); font-weight: 600; }}
.q-meta .d-easy {{ color: var(--easy); font-weight: 600; }}
.q-meta .d-medium {{ color: #A87608; font-weight: 600; }}
.q-meta .d-hard {{ color: var(--hard); font-weight: 600; }}
.q-text {{ font-family: var(--serif); font-size: 1.12rem; line-height: 1.5; color: var(--ink); max-width: 78ch; }}
.q-text .blank {{ border-bottom: 2px solid var(--ink); display: inline-block; min-width: 70px; }}
.q-opts {{ list-style: none; margin: 10px 0 0; padding: 0; max-width: 78ch; }}
.q-opts li {{ padding: 5px 10px; border-radius: 6px; margin-bottom: 3px; font-size: 0.97rem; }}
.q-opts li.correct {{ background: var(--marker); font-weight: 600; }}
.q-opts li .k {{ display: inline-block; width: 1.5em; font-weight: 600; color: var(--cobalt); }}
.q-ans {{ margin-top: 10px; padding-top: 9px; border-top: 1px dashed var(--line); font-size: 0.96rem; max-width: 78ch; }}
.q-ans mark {{ background: var(--marker); padding: 1px 5px; border-radius: 3px; font-weight: 600; color: var(--ink); }}
.q-ans .why-text {{ color: var(--muted); font-size: 0.86rem; margin-top: 6px; line-height: 1.5; }}

/* ---------- entity highlight ---------- */
.ents {{ font-family: var(--serif); font-size: 1.02rem; line-height: 2.0; max-height: 360px; overflow-y: auto; }}
.ent {{ padding: 2px 6px; border-radius: 4px; margin: 0 1px; white-space: nowrap; }}
.ent small {{ font-family: var(--sans); font-size: 0.65rem; font-weight: 600; margin-left: 5px; opacity: 0.75; }}

/* ---------- pipeline chips (How it works) ---------- */
.flow {{ display: flex; flex-wrap: wrap; gap: 8px 6px; margin: 8px 0 4px; }}
.flow span {{ background: var(--card); border: 1px solid var(--line); border-radius: 999px; padding: 5px 13px; font-size: 0.86rem; }}
.flow span.sep {{ border: none; background: none; padding: 5px 0; color: var(--muted); }}

/* ---------- paper preview ---------- */
.paper {{ background: #FFFFFF; border: 1px solid var(--line); border-radius: 4px; padding: 34px 44px;
  font-family: var(--serif); color: #111; box-shadow: 0 1px 0 var(--line); max-width: 860px; }}
.paper h2 {{ text-align: center; margin: 0 0 2px; padding: 0; font-size: 1.5rem; font-family: var(--serif); }}
.paper .inst {{ text-align: center; margin-bottom: 8px; }}
.paper .metagrid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 3px 20px; border-top: 1.5px solid #111;
  border-bottom: 1px solid #111; padding: 8px 0; margin: 8px 0 14px; font-size: 0.95rem; }}
.paper h4 {{ margin: 18px 0 2px; font-size: 1.05rem; font-family: var(--serif); display: flex; justify-content: space-between; }}
.paper .note {{ font-style: italic; font-size: 0.88rem; color: #444; margin-bottom: 8px; }}
.paper .pq {{ display: flex; justify-content: space-between; gap: 18px; margin: 9px 0 2px; line-height: 1.5; }}
.paper .pq .m {{ font-weight: 700; white-space: nowrap; }}
.paper ol.opts {{ list-style: none; margin: 2px 0 6px 26px; padding: 0; font-size: 0.97rem; }}
@media (max-width: 640px) {{ .paper {{ padding: 20px 16px; }} .paper .metagrid {{ grid-template-columns: 1fr; }} }}

/* ---------- streamlit widgets ---------- */
div.stButton > button, div.stDownloadButton > button {{ width: 100%; border-radius: 8px; font-weight: 600; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{ font-family: var(--serif); }}
</style>
"""
