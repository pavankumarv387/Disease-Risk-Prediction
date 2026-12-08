"""Visual theme for the Disease Risk Prediction app.

Drop-in replacement for the CSS string in app.py. All class names are unchanged.
Works in both Streamlit light and dark mode (neutral colours are translucent greys).
"""

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
  --brand: #0F766E;          /* deep teal: primary actions, accents */
  --brand-dark: #115E59;
  --blue: #2563EB;           /* diabetes */
  --rose: #E11D48;           /* heart */
  --line: rgba(128,128,128,.24);
  --soft: rgba(128,128,128,.07);
  --soft-2: rgba(128,128,128,.12);
  --r-lg: 20px; --r-md: 14px; --r-sm: 10px;
}

/* ---------- base ---------- */
.stApp, .stApp button, .stApp input, .stApp textarea, .stApp select {
  font-family: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
h1, h2, h3, h4 {font-family: 'Plus Jakarta Sans', system-ui, sans-serif; letter-spacing: -0.01em;}
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1080px; padding-top: 1.4rem; padding-bottom: 3.5rem;}
:focus-visible {outline: 3px solid rgba(15,118,110,.55) !important; outline-offset: 2px;}

/* ---------- brand bar ---------- */
.brand {display: flex; align-items: center; gap: .8rem; margin-bottom: 1.1rem;}
.logo {display: inline-grid; place-items: center; width: 2.6rem; height: 2.6rem; border-radius: 12px; font-size: 1.25rem;
  background: var(--brand);}
.brand b {display: block; font-size: 1.1rem; font-weight: 800; line-height: 1.15;}
.brand small {opacity: .65; font-weight: 500; font-size: .85rem;}
.brand .bt {margin-left: auto; padding: .3rem .8rem; border-radius: 99px; font-size: .76rem; font-weight: 600;
  color: var(--brand); border: 1px solid rgba(15,118,110,.4); background: rgba(15,118,110,.08);}
@media (max-width: 560px) {.brand .bt {display: none;}}

/* ---------- hero (the one bold element) ---------- */
.hero {position: relative; overflow: hidden; border-radius: var(--r-lg); padding: 2.4rem 2.2rem 1.9rem; color: #fff;
  background: #0B2A2A;
  background-image: linear-gradient(135deg, #0B2A2A 0%, #0F3D3A 60%, #115E59 100%);}
.hero::before {content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: linear-gradient(rgba(255,255,255,.05) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.05) 1px, transparent 1px);
  background-size: 28px 28px;
  -webkit-mask-image: linear-gradient(110deg, transparent 25%, #000 100%); mask-image: linear-gradient(110deg, transparent 25%, #000 100%);}
.hero > * {position: relative; z-index: 1;}
.tag {display: inline-flex; align-items: center; gap: .45rem; padding: .3rem .8rem; border-radius: 99px; font-size: .78rem; font-weight: 600;
  background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.22); margin-bottom: 1rem;}
.tag i {width: 8px; height: 8px; border-radius: 50%; background: #5EEAD4; display: inline-block;}
.hero h1 {color: #fff !important; font-size: clamp(1.9rem, 4.2vw, 2.6rem); font-weight: 800; letter-spacing: -0.025em;
  margin: 0 0 .6rem; padding: 0; line-height: 1.12; max-width: 30rem;}
.hero p {color: #fff !important; margin: 0; opacity: .85; max-width: 34rem; line-height: 1.6; font-size: 1.02rem;}
.ecg {width: 100%; max-width: 460px; height: 44px; margin-top: 1.4rem; display: block;}
.ecg path {fill: none; stroke: #5EEAD4; stroke-width: 2.4; stroke-linecap: round; stroke-linejoin: round;
  stroke-dasharray: 900; stroke-dashoffset: 900; animation: draw 2.4s ease-out forwards;}
@keyframes draw {to {stroke-dashoffset: 0;}}
@media (prefers-reduced-motion: reduce) {.ecg path {animation: none; stroke-dashoffset: 0;}}

.chips {display: flex; gap: .5rem; flex-wrap: wrap; margin: 1rem 0 .2rem;}
.chip {padding: .38rem .9rem; border-radius: 99px; font-weight: 600; font-size: .82rem; border: 1px solid var(--line); background: var(--soft);}
.c1 {color: var(--blue); border-color: rgba(37,99,235,.35); background: rgba(37,99,235,.08);}
.c2 {color: var(--rose); border-color: rgba(225,29,72,.35); background: rgba(225,29,72,.08);}
.c3 {opacity: .8;}

/* ---------- quotes ---------- */
.quote {margin: 1rem 0 .4rem; padding: .8rem 1.1rem; border-radius: var(--r-md); border-left: 4px solid var(--brand);
  background: var(--soft); line-height: 1.5; font-size: 1rem;}
.quote small {display: block; opacity: .65; margin-top: .25rem; font-size: .84rem; font-weight: 600;}

/* ---------- text helpers ---------- */
.help {margin: .2rem 0 .9rem; font-size: .9rem; opacity: .75; line-height: 1.55; max-width: 62rem;}
.sec {display: flex; align-items: center; gap: .55rem; margin: 1.4rem 0 .6rem; font-weight: 700; font-size: 1.02rem;}
.sec::after {content: ""; flex: 1; height: 1px; background: var(--line);}
.notice {margin: .2rem 0 1rem; padding: .85rem 1rem; border-radius: var(--r-md); font-size: .9rem; line-height: 1.55;
  border: 1px solid rgba(37,99,235,.3); background: rgba(37,99,235,.07);}
.notice b {display: block; margin-bottom: .15rem;}
.bmi {display: inline-block; margin: .2rem 0 .5rem; padding: .35rem .85rem; border-radius: 99px; font-weight: 600; font-size: .88rem;
  background: rgba(15,118,110,.1); border: 1px solid rgba(15,118,110,.3);}
.note {margin-top: 1.3rem; font-size: .84rem; opacity: .68; line-height: 1.55;}
.foot {margin-top: 2.6rem; padding-top: 1.1rem; border-top: 1px solid var(--line); text-align: center; font-size: .8rem; opacity: .62; line-height: 1.7;}

/* ---------- tabs (step navigation) ---------- */
.stTabs [data-baseweb="tab-list"] {gap: .2rem; border-bottom: 1px solid var(--line); flex-wrap: wrap;}
.stTabs [data-baseweb="tab"] {font-weight: 600; font-size: .95rem; padding: .7rem 1rem; border-radius: 10px 10px 0 0; height: auto;}
.stTabs [data-baseweb="tab"]:hover {background: var(--soft);}
.stTabs [aria-selected="true"] {color: var(--brand) !important;}
.stTabs [data-baseweb="tab-highlight"] {background-color: var(--brand) !important; height: 3px;}
.stTabs [data-baseweb="tab-border"] {display: none;}
.stTabs [data-baseweb="tab-panel"] {padding: 1.1rem .2rem .4rem;}

/* ---------- form controls ---------- */
div[data-baseweb="input"], div[data-baseweb="select"] > div, div[data-baseweb="base-input"] {border-radius: var(--r-sm) !important;}
div[data-testid="stNumberInput"] input, div[data-baseweb="select"] {min-height: 2.6rem;}
div[data-testid="stWidgetLabel"] p {font-size: .88rem; font-weight: 600;}
div[data-testid="stCheckbox"] label p {font-size: .84rem; opacity: .8; font-weight: 500;}
div[data-testid="stForm"] {border: 1px solid var(--line); border-radius: var(--r-md); padding: 1rem 1.1rem; background: var(--soft);}
div[data-testid="stExpander"] {border: 1px solid var(--line); border-radius: var(--r-md); background: var(--soft); overflow: hidden;}
div[data-testid="stExpander"] summary {font-weight: 600;}

/* ---------- buttons ---------- */
div[data-testid="stButton"], div[data-testid="stDownloadButton"] {width: 100%;}
div[data-testid="stButton"] button, div[data-testid="stDownloadButton"] button {
  width: 100%; border-radius: var(--r-sm); font-weight: 700; padding: .7rem 1rem; font-size: 1rem;
  border: 1px solid var(--line); transition: background .15s ease, border-color .15s ease;}
div[data-testid="stButton"] button:hover, div[data-testid="stDownloadButton"] button:hover {border-color: var(--brand); color: var(--brand);}
div[data-testid="stButton"] button[kind="primary"], div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
  background: var(--brand); color: #fff; border: none; padding: .95rem 1rem; font-size: 1.08rem;}
div[data-testid="stButton"] button[kind="primary"]:hover, div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover {
  background: var(--brand-dark); color: #fff;}

/* ---------- results dashboard ---------- */
.section-title {font-size: 1.3rem; font-weight: 800; margin: 2.4rem 0 .3rem; letter-spacing: -0.015em; display: flex; align-items: center; gap: .6rem;}
.section-title::before {content: ""; width: 5px; height: 1.2rem; border-radius: 4px; background: var(--brand);}
.section-sub {margin: 0 0 1rem; opacity: .7; font-size: .92rem; line-height: 1.55; max-width: 60rem;}

.overall {display: flex; align-items: center; gap: 1rem; padding: 1.3rem 1.4rem; border-radius: var(--r-lg); border-left: 8px solid var(--c);
  background: var(--soft-2); background: color-mix(in srgb, var(--c) 12%, transparent);}
.overall .big {font-size: 2.2rem; line-height: 1;}
.overall h3 {margin: 0; padding: 0; font-size: 1.3rem; font-weight: 800; line-height: 1.25;}
.overall p {margin: .3rem 0 0; opacity: .85; line-height: 1.5;}
.overall small {display: block; margin-top: .5rem; font-weight: 700; opacity: .75;}
.assume {margin-top: .8rem; padding: .7rem 1rem; border-radius: var(--r-md); font-size: .88rem; line-height: 1.55;
  border: 1px dashed rgba(217,119,6,.6); background: rgba(217,119,6,.08);}
.alert {margin-top: .8rem; padding: .7rem 1rem; border-radius: var(--r-md); font-size: .9rem; line-height: 1.5; font-weight: 700;
  border: 1px solid rgba(220,38,38,.5); background: rgba(220,38,38,.1);}
.caution {margin-top: .8rem; padding: .7rem 1rem; border-radius: var(--r-md); font-size: .88rem; line-height: 1.5;
  border: 1px dashed rgba(37,99,235,.55); background: rgba(37,99,235,.08);}
.urgent {margin-top: 1rem; padding: 1rem 1.2rem; border-radius: var(--r-md); border: 1px solid rgba(220,38,38,.45);
  background: rgba(220,38,38,.08); font-size: .92rem; line-height: 1.6;}
.urgent b {display: block; margin-bottom: .2rem;}

.rgrid {display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem;}
.rcard {position: relative; overflow: hidden; padding: 1.6rem 1.3rem 1.3rem; border-radius: var(--r-lg); border: 1px solid var(--line); background: var(--soft);}
.rcard::before {content: ""; position: absolute; left: 0; right: 0; top: 0; height: 5px; background: var(--g1);}
.rcard.d, .food.d, .fcard.d {--g1: #2563EB; --g2: #3B82F6;}
.rcard.h, .food.h, .fcard.h {--g1: #E11D48; --g2: #F43F5E;}
.rhead {display: flex; align-items: center; gap: .7rem; margin-bottom: 1rem;}
.ico {display: inline-grid; place-items: center; width: 2.3rem; height: 2.3rem; border-radius: 10px; font-size: 1.1rem;
  background: var(--g1); filter: saturate(.95);}
.rtitle {font-weight: 800; font-size: 1.05rem; line-height: 1.15;}
.rsub {font-size: .8rem; opacity: .62; margin-top: .15rem;}
.pill {margin-left: auto; padding: .28rem .75rem; border-radius: 99px; font-size: .78rem; font-weight: 700; color: var(--c);
  background: var(--soft-2); background: color-mix(in srgb, var(--c) 14%, transparent);
  border: 1px solid color-mix(in srgb, var(--c) 45%, transparent);}
.ring {position: relative; width: 156px; height: 156px; margin: .2rem auto .7rem;}
.ring::before {content: ""; position: absolute; inset: 0; border-radius: 50%;
  background: conic-gradient(var(--c) calc(var(--p) * 1%), rgba(128,128,128,.22) 0);
  -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 13px), #000 calc(100% - 12px));
  mask: radial-gradient(farthest-side, transparent calc(100% - 13px), #000 calc(100% - 12px));}
.ringtxt {position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center;}
.ringtxt b {font-size: 2.3rem; font-weight: 800; line-height: 1;}
.ringtxt span {font-size: .76rem; font-weight: 600; margin-top: .25rem; opacity: .65;}
.lvl {text-align: center; font-size: 1.35rem; font-weight: 800; color: var(--c); margin-bottom: .2rem;}
.rtext {text-align: center; font-size: .92rem; line-height: 1.5; opacity: .85; font-weight: 500;}
.rangetxt {text-align: center; font-size: .84rem; font-weight: 600; opacity: .8; margin-top: .2rem;}
.rangebar {position: relative; height: 8px; border-radius: 99px; background: rgba(128,128,128,.22); margin: .6rem auto 1.1rem; max-width: 260px;}
.rangebar .seg {position: absolute; top: 0; bottom: 0; border-radius: 99px; background: var(--c); opacity: .65;}
.rangebar .mark {position: absolute; top: -5px; width: 4px; height: 18px; border-radius: 2px; background: #fff; transform: translateX(-50%); box-shadow: 0 0 0 1px rgba(0,0,0,.55);}
.tip {margin-top: 1rem; padding: .75rem .95rem; border-radius: var(--r-sm); font-size: .88rem; line-height: 1.5; background: var(--soft-2);}
.tip b {display: block; font-size: .78rem; opacity: .65; margin-bottom: .15rem;}

.panel {border: 1px solid var(--line); border-radius: var(--r-lg); padding: 1.25rem 1.35rem; background: var(--soft);}
.panel p {margin: 0 0 1rem; line-height: 1.6;}
.barrow {display: grid; grid-template-columns: 10rem 1fr 3.2rem; align-items: center; gap: .7rem; margin: .55rem 0;}
.barl {font-size: .9rem; opacity: .9; font-weight: 500;}
.barv {font-weight: 700; text-align: right; font-size: .92rem;}
.track {height: 10px; border-radius: 99px; background: rgba(128,128,128,.22); overflow: hidden;}
.fill {height: 100%; border-radius: 99px;}
.fgrid {display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem;}
.fcard {border: 1px solid var(--line); border-radius: var(--r-md); padding: 1.1rem 1.2rem; background: var(--soft);}
.fcard h4 {margin: 0 0 .2rem; font-size: 1rem; font-weight: 800;}
.fcard small {display: block; opacity: .62; margin-bottom: .6rem; line-height: 1.45;}
.fcard.static .fill {background: var(--g1);}
@media (max-width: 560px) {.barrow {grid-template-columns: 1fr 3.2rem;} .barl {grid-column: 1 / -1;}}

.sens {width: 100%; border-collapse: collapse; margin-top: .4rem; font-size: .92rem;}
.sens th, .sens td {padding: .6rem .7rem; text-align: left; border-bottom: 1px solid var(--line);}
.sens th {font-size: .78rem; opacity: .65; font-weight: 600;}
.sens tr.you td:first-child::after {content: " (your input)"; opacity: .65; font-weight: 600;}

.habits {display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: .8rem; margin-top: .9rem;}
.habit {padding: .85rem 1rem; border-radius: var(--r-md); background: var(--soft-2); font-size: .9rem; line-height: 1.5;}
.habit b {display: block; margin-bottom: .1rem;}
.focus {display: flex; gap: .8rem; align-items: flex-start; margin: .65rem 0; line-height: 1.55;}
.focus .e {font-size: 1.35rem; line-height: 1.2;}
.focus b {display: block;}

/* ---------- nutrition guide ---------- */
.plate {display: flex; align-items: center; gap: 1.4rem; flex-wrap: wrap; padding: 1.1rem 1.3rem; margin-bottom: 1rem; border-radius: var(--r-md);
  border: 1px solid var(--line); background: var(--soft);}
.disc {flex: none; width: 112px; height: 112px; border-radius: 50%; border: 5px solid rgba(128,128,128,.3);
  background: conic-gradient(#16A34A 0 50%, #F59E0B 0 75%, #2563EB 0 100%);}
.plate ul {list-style: none; margin: 0; padding: 0; flex: 1 1 220px;}
.plate li {display: flex; align-items: center; gap: .6rem; margin: .4rem 0; font-size: .93rem; line-height: 1.4; font-weight: 500;}
.plate li i {flex: none; width: 14px; height: 14px; border-radius: 4px;}
.plate h4 {margin: 0 0 .4rem; font-size: 1rem; font-weight: 800;}
.fhead {display: flex; align-items: center; gap: .7rem; margin: .2rem 0 .7rem; padding: .7rem .9rem; border-radius: var(--r-md);
  background: var(--soft); border: 1px solid var(--line); border-left: 5px solid var(--g1);}

/* ---------- model performance ---------- */
.mgrid {display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: .8rem; margin: .4rem 0 1rem;}
.mtile {padding: 1rem; border-radius: var(--r-md); border: 1px solid var(--line); background: var(--soft); text-align: center;}
.mtile b {display: block; font-size: 1.6rem; font-weight: 800; line-height: 1.15; color: var(--brand);}
.mtile span {font-size: .8rem; opacity: .7; font-weight: 600;}
.cm {border-collapse: collapse; margin: .4rem 0 1rem; font-size: .92rem; max-width: 100%; display: block; overflow-x: auto;}
.cm th, .cm td {padding: .6rem 1rem; border: 1px solid var(--line); text-align: center;}
.cm th {font-size: .8rem; opacity: .75; font-weight: 600;}
.cm td b {font-size: 1.15rem;}
</style>
"""
