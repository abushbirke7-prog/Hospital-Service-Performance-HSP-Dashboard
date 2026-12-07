import re
import os
from itertools import cycle
from pathlib import Path

import numpy as np
from IPython.display import display
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, html, dcc, dash_table, Input, Output, State, ctx, no_update

try:
    from scipy import stats

    def t_crit(n): return stats.t.ppf(0.975, n - 1)
except ImportError:
    def t_crit(n): return 1.96



# =====================================================================
# DATA: load -> clean -> log   (assignment item 3: explain every change)
# =====================================================================
try:
    BASE = Path(__file__).resolve().parent
except NameError:
    BASE = Path.cwd()

REQUIRED = ["Visit_Date", "Department", "Patient_Gender", "Visit_Type", "Age", "Wait_Time_Min",
            "Consultation_Time_Min", "Service_Cost_ETB", "Patient_Satisfaction"]
ALIASES = {
    "Visit_ID": ["visitid", "id", "patientid", "visitno"],
    "Visit_Date": ["visitdate", "date", "dateofvisit"],
    "Department": ["department", "dept"],
    "Patient_Gender": ["patientgender", "gender", "sex"],
    "Visit_Type": ["visittype", "typeofvisit"],
    "Age": ["age", "patientage", "ageyears"],
    "Wait_Time_Min": ["waittimemin", "waitingtimemin", "waitingtime", "waittime", "waitingtimeminutes"],
    "Consultation_Time_Min": ["consultationtimemin", "consultationtime", "consulttimemin", "consultationtimeminutes"],
    "Service_Cost_ETB": ["servicecostetb", "servicecost", "cost", "costetb"],
    "Patient_Satisfaction": ["patientsatisfaction", "satisfaction", "satisfactionscore", "satisfactionrating"],
}
KEY2CANON = {k: canon for canon, keys in ALIASES.items() for k in keys + [re.sub(r"[^a-z0-9]", "", canon.lower())]}
NUM_COLS = ["Age", "Wait_Time_Min", "Consultation_Time_Min", "Service_Cost_ETB", "Patient_Satisfaction"]


def load_and_clean():
    log = []
    candidates = [BASE / "data_set.xlsx", BASE / "data set.xlsx"] + sorted(BASE.glob("hospital*.xlsx"))
    xlsx = next((p for p in candidates if p.exists()), None)
    csv = BASE / "hospital_data_clean.csv"
    if xlsx is not None:
        try:
            raw = pd.read_excel(xlsx, sheet_name="Group 1Hospital")
        except ValueError:
            raw = pd.read_excel(xlsx)
        src = xlsx.name
    elif csv.exists():
        raw, src = pd.read_csv(csv), csv.name
    else:
        raise FileNotFoundError(f"Put data_set.xlsx in this folder: {BASE}")
    d = raw.copy()
    log.append(f"Loaded {len(d)} rows and {d.shape[1]} columns from {src}.")

    # 1. standard column names
    d.columns = [KEY2CANON.get(re.sub(r"[^a-z0-9]", "", str(c).lower()), str(c)) for c in d.columns]
    missing_cols = [c for c in REQUIRED if c not in d.columns]
    if missing_cols:
        raise ValueError(f"Columns not found: {missing_cols}. Columns in the file: {list(raw.columns)}")
    if "Visit_ID" not in d.columns:
        d.insert(0, "Visit_ID", [f"V{i:03d}" for i in range(1, len(d) + 1)])
        log.append("No visit ID column: created Visit_ID (V001, V002, ...).")
    d = d[["Visit_ID"] + REQUIRED]

    # 2. text columns: trim spaces, unify spelling
    for c in ["Visit_ID", "Department", "Patient_Gender", "Visit_Type"]:
        d[c] = d[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    low = d["Department"].str.lower()
    best = d.groupby(low)["Department"].agg(lambda s: s.value_counts().index[0])
    changed = int((d["Department"] != low.map(best)).sum())
    d["Department"] = low.map(best)
    gmap = {"m": "Male", "male": "Male", "f": "Female", "female": "Female"}
    d["Patient_Gender"] = d["Patient_Gender"].str.lower().map(gmap).fillna(d["Patient_Gender"])
    tmap = {"new": "New", "follow-up": "Follow-up", "follow up": "Follow-up", "followup": "Follow-up"}
    d["Visit_Type"] = d["Visit_Type"].str.lower().map(tmap).fillna(d["Visit_Type"])
    log.append(f"Text cleaning: spaces trimmed; {changed} department spellings unified; gender and visit type "
               f"written in one standard form.")

    # 3. data types
    d["Visit_Date"] = pd.to_datetime(d["Visit_Date"], errors="coerce")
    for c in NUM_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    # 4. missing values
    key = ["Visit_Date", "Department", "Patient_Gender", "Visit_Type"] + NUM_COLS
    n_missing_cells = int(d[key].isna().sum().sum())
    before = len(d)
    d = d.dropna(subset=key)
    log.append(f"Missing values: {n_missing_cells} found; {before - len(d)} rows removed."
               if n_missing_cells else "Missing values: none found.")

    # 5. duplicates
    before = len(d)
    d = d.drop_duplicates(subset=[c for c in d.columns if c != "Visit_ID"]).drop_duplicates(subset="Visit_ID")
    log.append(f"Duplicate records: {before - len(d)} removed." if before - len(d) else "Duplicate records: none found.")

    # 6. impossible values (removed) vs unusual values (kept)
    bad = (d["Patient_Satisfaction"].lt(1) | d["Patient_Satisfaction"].gt(5) | d["Age"].lt(0) |
           d[["Wait_Time_Min", "Consultation_Time_Min", "Service_Cost_ETB"]].lt(0).any(axis=1))
    log.append(f"Impossible values (rating outside 1-5, negative age/time/cost): {int(bad.sum())} rows removed."
               if bad.any() else "Impossible values (rating outside 1-5, negative age/time/cost): none found.")
    d = d[~bad]
    flags = []
    for c in ["Age", "Wait_Time_Min", "Consultation_Time_Min", "Service_Cost_ETB"]:
        q1, q3 = d[c].quantile([0.25, 0.75])
        n_out = int(((d[c] < q1 - 1.5 * (q3 - q1)) | (d[c] > q3 + 1.5 * (q3 - q1))).sum())
        if n_out:
            flags.append(f"{n_out} in {c}")
    log.append("Unusual values (IQR rule): " + (", ".join(flags) + ". Kept, because they are plausible and the "
                                                "observations must not be changed without a reason.")
               if flags else "Unusual values (IQR rule): none flagged.")

    d["Patient_Satisfaction"] = d["Patient_Satisfaction"].round().astype(int)
    for c in ["Age", "Wait_Time_Min", "Consultation_Time_Min"]:
        if (d[c] % 1 == 0).all():
            d[c] = d[c].astype(int)
    d = d.sort_values("Visit_Date").reset_index(drop=True)
    d["Visit_ID"] = d["Visit_ID"].astype(str)
    for c in ["Department", "Patient_Gender", "Visit_Type"]:
        d[c] = d[c].astype(str)
    log.append(f"Cleaned dataset: {len(d)} rows, {d['Visit_Date'].min():%d %b %Y} to {d['Visit_Date'].max():%d %b %Y}.")

    if src.endswith(".xlsx"):                      # deliverable: the cleaned dataset
        try:
            d.to_csv(csv, index=False)
            log.append("Saved the cleaned data as hospital_data_clean.csv (submit this file with the report).")
        except OSError:
            log.append("Could not save hospital_data_clean.csv (folder not writable).")
    return d, log, src


df, CLEAN_LOG, SOURCE = load_and_clean()
df["Month"] = df["Visit_Date"].dt.strftime("%Y-%m")
df["Sat_jitter"] = df["Patient_Satisfaction"] + np.random.RandomState(0).uniform(-0.15, 0.15, len(df))
TOTAL = len(df)
DEPTS, TYPES, GENDERS = (sorted(df[c].unique()) for c in ["Department", "Visit_Type", "Patient_Gender"])
D_MIN, D_MAX = df["Visit_Date"].min(), df["Visit_Date"].max()
PERIOD = f"{D_MIN:%b %Y} - {D_MAX:%b %Y}" if D_MIN.strftime("%Y%m") != D_MAX.strftime("%Y%m") else f"{D_MIN:%b %Y}"
LAST_MONTH_PARTIAL = D_MAX.day < D_MAX.days_in_month


# ---------------- INTEGRATED EXPLORATORY DATA ANALYSIS ----------------
# The original notebook's strongest data-quality checks and descriptive
# statistics are retained here before the interactive Dash dashboard.

print("DATASET OVERVIEW")
print(f"Source: {SOURCE} | Clean records: {len(df):,} | Variables: {df.shape[1]}")
display(df.head())

print("\\nDATA TYPES")
display(df.dtypes.rename("Data type").to_frame())

print("\\nMISSING VALUES AFTER CLEANING")
display(df.isna().sum().rename("Missing values").to_frame())

print("\\nNUMERICAL DESCRIPTIVE STATISTICS")
display(df[NUM_COLS].agg(["count", "mean", "median", "min", "max", "std"]).T.round(2))

print("\\nCATEGORICAL FREQUENCY TABLES")
for col in ["Department", "Visit_Type", "Patient_Gender"]:
    freq = df[col].value_counts(dropna=False).rename("Count").to_frame()
    freq["Percentage (%)"] = (freq["Count"] / len(df) * 100).round(2)
    print(f"\\n{col}")
    display(freq)

print("\\nDATA QUALITY / LOGICAL CHECKS")
quality_checks = pd.DataFrame({
    "Check": [
        "Duplicate rows",
        "Duplicate Visit_ID",
        "Male records in Maternity",
        "Patients aged 18+ in Pediatrics",
        "Satisfaction outside 1–5",
        "Negative age / wait / consultation / cost"
    ],
    "Count": [
        int(df.duplicated().sum()),
        int(df["Visit_ID"].duplicated().sum()),
        int(((df["Department"].str.lower() == "maternity") & (df["Patient_Gender"] == "Male")).sum()),
        int(((df["Department"].str.lower() == "pediatrics") & (df["Age"] >= 18)).sum()),
        int((~df["Patient_Satisfaction"].between(1, 5)).sum()),
        int((df[["Age", "Wait_Time_Min", "Consultation_Time_Min", "Service_Cost_ETB"]] < 0).any(axis=1).sum())
    ]
})
display(quality_checks)

print("\\nCLEANING LOG")
for item in CLEAN_LOG:
    print("•", item)

# ---------------- THEME: WHO COVID-19 dashboard look ----------------
# Light page, white cards, navy banner. Okabe-Ito colour-blind-safe palette:
# department colours are used ONLY for departments; everything else is neutral (consistent meaning).
BG, PANEL, TEXT, MUTED, GRIDC = "#f3f5f8", "#ffffff", "#1f2937", "#4b5563", "#e5e7eb"
NAVY, LINK, SKY = "#001333", "#00418F", "#009ADE"
NEUTRAL, TARGET = "#6b7280", "#111827"
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#999999"]
DEPT_COLORS = dict(zip(DEPTS, cycle(PALETTE)))
FONT = '"Noto Sans", "Segoe UI", Arial, sans-serif'

NUMERIC = {"Age (years)": "Age", "Waiting time (min)": "Wait_Time_Min", "Consultation time (min)": "Consultation_Time_Min",
           "Service cost (ETB)": "Service_Cost_ETB", "Satisfaction (1-5)": "Patient_Satisfaction"}
CATEGORICAL = {"Department": "Department", "Visit type": "Visit_Type", "Gender": "Patient_Gender"}
TABLE_LABELS = {"Visit_ID": "Visit ID", "Visit_Date": "Date", "Department": "Department", "Patient_Gender": "Gender",
                "Visit_Type": "Visit type", "Age": "Age (years)", "Wait_Time_Min": "Waiting (min)",
                "Consultation_Time_Min": "Consultation (min)", "Service_Cost_ETB": "Cost (ETB)",
                "Patient_Satisfaction": "Satisfaction (1-5)"}


def mean_ci(s):
    n = len(s)
    return (s.mean(), 0.0) if n < 2 else (s.mean(), t_crit(n) * s.std(ddof=1) / n ** 0.5)


def group_ci(d, col):
    return pd.DataFrame([(k, *mean_ci(g[col])) for k, g in d.groupby("Department")],
                        columns=["Department", "mean", "ci"])


def html_table(frame):
    th = {"textAlign": "left", "padding": "6px 8px", "borderBottom": f"2px solid {NAVY}", "color": NAVY}
    td = {"padding": "6px 8px", "borderBottom": f"1px solid {GRIDC}"}
    return html.Table([html.Thead(html.Tr([html.Th(c, style=th) for c in frame.columns])),
                       html.Tbody([html.Tr([html.Td(v, style=td) for v in r]) for r in frame.astype(str).values])],
                      style={"width": "100%", "borderCollapse": "collapse", "fontSize": "13px", "color": TEXT})


# Variable dictionary (assignment item 2, Chapter 1 data types)
DICTIONARY = html_table(pd.DataFrame([
    ["Visit_ID", "Identifier", "Categorical", "Nominal"], ["Visit_Date", "Date of visit", "Date", "Interval (time)"],
    ["Department", "Hospital department", "Categorical", "Nominal"], ["Patient_Gender", "Male / Female", "Categorical", "Nominal"],
    ["Visit_Type", "New / Follow-up", "Categorical", "Nominal"], ["Age", "Patient age (years)", "Numerical", "Discrete"],
    ["Wait_Time_Min", "Waiting time (minutes)", "Numerical", "Discrete"],
    ["Consultation_Time_Min", "Consultation time (minutes)", "Numerical", "Discrete"],
    ["Service_Cost_ETB", "Service cost (ETB)", "Numerical", "Continuous"],
    ["Patient_Satisfaction", "Rating 1 (lowest) to 5", "Categorical (rating)", "Ordinal"]],
    columns=["Variable", "Meaning", "Type", "Scale (Ch. 1)"]))


def summary_tables(d):
    f = lambda x: "-" if pd.isna(x) else f"{x:.2f}"
    st = pd.DataFrame([[k, f(d[c].mean()), f(d[c].median()), f(d[c].min()), f(d[c].max()), f(d[c].std())]
                       for k, c in NUMERIC.items()], columns=["Variable", "Mean", "Median", "Min", "Max", "Std. dev."])
    rows, notes = [], []
    for label, c in CATEGORICAL.items():
        vc = d[c].value_counts()
        rows += [[label, cat, n, f"{n / len(d) * 100:.1f}%"] for cat, n in vc.items()]
        notes.append(f"{label}: most visits are {vc.index[0]} ({vc.iloc[0] / len(d) * 100:.0f}%).")
    fq = pd.DataFrame(rows, columns=["Variable", "Category", "Visits", "Share"])
    return (html.Div([html.H4("Descriptive statistics", style={"marginTop": "0", "color": NAVY}), html_table(st)]),
            html.Div([html.H4("Frequency tables", style={"marginTop": "0", "color": NAVY}), html_table(fq),
                      html.P(" ".join(notes), style={"color": MUTED, "fontSize": "13px"})]))


# =====================================================================
# LAYOUT
# =====================================================================
CARD = {"background": PANEL, "borderRadius": "4px", "padding": "14px", "color": TEXT, "border": f"1px solid {GRIDC}"}
PAGE_W = {"width": "100%", "maxWidth": "none", "margin": "0 auto", "boxSizing": "border-box"}


def grid(cols): return {"display": "grid", "gridTemplateColumns": cols, "gap": "14px", "marginBottom": "14px"}


def kpi(title, cid, accent):
    """Big counter (like the case counters on the COVID-19 dashboard)."""
    return html.Div([html.Div(title, style={"fontSize": "13px", "color": MUTED}),
                     html.Div(id=cid, style={"fontSize": "42px", "fontWeight": "700", "color": NAVY, "lineHeight": "1.15"})],
                    style={**CARD, "borderLeft": f"5px solid {accent}", "flex": "1", "display": "flex",
                           "flexDirection": "column", "justifyContent": "center"})


def graph(gid, h=None):
    return html.Div(dcc.Graph(id=gid, config={"displayModeBar": False}, style={"height": h} if h else {}), style=CARD)


def section(t, sub, sid=None):
    return html.Div([html.H2(t, style={"margin": "26px 0 0 0", "color": NAVY, "fontSize": "22px"}),
                     html.P(sub, style={"color": MUTED, "margin": "2px 0 10px 0"})],
                    id=sid, style={"scrollMarginTop": "76px"})


def fbox(label, ctrl):
    return html.Div([html.Label(label, style={"fontWeight": "600", "fontSize": "12px", "color": MUTED}), ctrl],
                    style={"flex": "1", "minWidth": "180px"})


def nav_link(text, target, active=False):
    icons = {"Overview": "⌂", "Dashboard": "▦", "Findings": "✦", "Dataset": "▤", "About": "ⓘ"}
    return html.A([html.Span(icons.get(text, "•"), style={"marginRight": "7px"}),
                   html.Span(text)], href="/" + target, id="nav-" + target,
                  className="tab active" if active else "tab", style={
        "color": LINK, "fontWeight": "700", "fontSize": "14px", "textDecoration": "none",
        "padding": "14px 13px", "marginLeft": "5px", "display": "inline-block",
        "borderRadius": "9px", "borderBottom": "3px solid transparent"})


def brand():
    return html.Div("+", style={"width":"54px","height":"54px","borderRadius":"50%","border":f"3px solid {SKY}",
        "color":SKY,"fontSize":"42px","fontWeight":"700","display":"flex","alignItems":"center","justifyContent":"center",
        "lineHeight":"1","boxShadow":f"inset 0 0 0 3px #fff, inset 0 0 0 5px {SKY}"})


app = Dash(__name__)
app.title = "Hospital Service Performance Dashboard"
app.index_string = """<!DOCTYPE html>
<html>
<head>
{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans:wght@400;600;700&display=swap" rel="stylesheet">
<style>
body { margin: 0; background: #f3f5f8; font-family: "Noto Sans", "Segoe UI", Arial, sans-serif; }
.drawer-link {display:block;padding:12px 10px;margin:5px 0;border-radius:8px;text-decoration:none;color:#123b70;font-weight:700}
.drawer-link:hover {background:#e8f2ff}
#global-search-toolbar {max-width:calc(100vw - 90px)}
@media print {
  @page { size: A4 landscape; margin: 12mm; }
  body { background:#fff!important; color:#111!important; filter:none!important; }
  #menu-toggle, #global-search-toolbar, #global-drawer, #global-settings,
  #global-clock, button, input, select, textarea, .no-print { display:none!important; }
  body * { visibility:hidden!important; }
  #page-overview, #page-dashboard, #page-findings, #page-dataset, #page-about,
  #page-overview *, #page-dashboard *, #page-findings *, #page-dataset *, #page-about * {
    visibility:visible!important;
  }
  #page-overview, #page-dashboard, #page-findings, #page-dataset, #page-about {
    position:absolute!important; left:0!important; top:0!important; width:100%!important;
    display:none!important; background:#fff!important; color:#111!important;
  }
  body.print-overview #page-overview,
  body.print-dashboard #page-dashboard,
  body.print-findings #page-findings,
  body.print-dataset #page-dataset,
  body.print-about #page-about { display:block!important; }
  .js-plotly-plot { break-inside:avoid; }
  table { break-inside:auto; }
  tr { break-inside:avoid; }
}
body.dark-mode {background:#111827!important;color:#f3f4f6!important}
body.dark-mode #global-settings, body.dark-mode #global-drawer {background:#1f2937!important;color:#f9fafb!important}
body.dark-mode .drawer-link {color:#dbeafe}
a.tab:hover { color: #009ADE !important; background: #eef8fd; }
a.tab:focus-visible { outline: 3px solid #009ADE; outline-offset: 2px; }
a.tab:focus-visible, button:focus-visible { outline: 3px solid #009ADE; outline-offset: 2px; }
a.tab.active { color: #001333 !important; background: #e6f4fb; border-bottom: 3px solid #009ADE !important; }
a.navcard { transition: box-shadow .15s, transform .15s; }
a.navcard:hover, a.navcard:focus-visible { box-shadow: 0 4px 14px rgba(0,19,51,.15); transform: translateY(-2px); outline: 3px solid #009ADE; }
.dash-table-container .dash-spreadsheet-container .dash-spreadsheet-inner td { font-family: inherit; }
</style>
</head>
<body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body>
</html>"""

TABLE_COLS = [c for c in df.columns if c in TABLE_LABELS]

app.layout = html.Div(style={"fontFamily": FONT, "color": TEXT, "background": BG, "minHeight": "100vh"}, children=[
    # Minimal brand header: logo + project title only.
    html.Div(html.Div([brand(), html.H2("Hospital Service Performance Dashboard", style={"margin":"0 0 0 14px","fontSize":"21px","color":"#ffffff","fontWeight":"800"}),
        html.Div([html.Div(id="global-clock",style={"fontWeight":"700","fontSize":"13px","color":"#ffffff","textAlign":"right","whiteSpace":"nowrap"}),
                  html.Button("↻ Refresh",id="global-refresh",n_clicks=0,title="Recalculate dashboard KPIs, charts, findings and tables using the current filters",
                    style={"marginLeft":"12px","padding":"9px 13px","border":"1px solid #8bd3e6","borderRadius":"8px","background":"#ffffff","color":"#064b70","fontWeight":"700","cursor":"pointer"}),
                  html.Small(id="global-refresh-status", children="", style={"marginLeft":"8px","color":"#ffffff","fontSize":"11px","whiteSpace":"nowrap"})],
                 style={"marginLeft":"auto","display":"flex","alignItems":"center","gap":"8px"})],
        style={**PAGE_W,"display":"flex","alignItems":"center","padding":"12px 28px","minHeight":"78px","gap":"12px"}),
        style={"background":"#064b70","borderBottom":"4px solid #56b4e9","boxShadow":"0 2px 8px rgba(0,0,0,.12)"}),

    # Page routing: each navigation item displays one independent page.
    dcc.Location(id="url", refresh=False),

    # Global navigation drawer + utility toolbar (available without login)
    dcc.Store(id="global-preferences", storage_type="local",
              data={"theme":"light","brightness":100,"font":14,"contrast":False,"motion":False,
                    "language":"en","timezone":"Africa/Addis_Ababa","favorites":[],"recent":[]}),
    dcc.Store(id="global-refresh-token", data=0),
    dcc.Store(id="global-favorite-pages", storage_type="local", data=[]),
    dcc.Store(id="global-recent-pages", storage_type="local", data=[]),
    dcc.Interval(id="global-clock-tick", interval=1000, n_intervals=0),
    html.Div(id="global-translation-sentinel", style={"display":"none"}),
    html.Button("☰", id="menu-toggle", n_clicks=0, title="Open or close navigation",
        style={"position":"fixed","left":"14px","top":"92px","zIndex":"1800","fontSize":"23px","border":"1px solid #c7d6e8","borderRadius":"8px","padding":"7px 12px","background":"#06458f","color":"white","cursor":"pointer","boxShadow":"0 2px 8px rgba(0,0,0,.16)"}),
    html.Div([
        dcc.Input(id="global-search", type="search", placeholder="Search pages, charts, reports, settings, data…",
                  debounce=True, style={"width":"min(330px, 48vw)","padding":"10px 12px",
                  "border":"1px solid #b9cce5","borderRadius":"9px","boxSizing":"border-box"}),
        html.Button("Search", id="global-search-button", n_clicks=0,
                    style={"padding":"10px 14px","border":0,"borderRadius":"9px",
                    "background":"#06458f","color":"white","fontWeight":"700","cursor":"pointer"})
    ], id="global-search-toolbar",
       style={"position":"fixed","left":"72px","top":"92px","zIndex":"1790",
              "display":"flex","gap":"7px","alignItems":"center",
              "padding":"5px","background":"rgba(255,255,255,.96)",
              "borderRadius":"12px","boxShadow":"0 2px 10px rgba(0,0,0,.12)"}),
    html.Div(id="global-search-results", style={"display":"none"}),
    html.Div([
        html.Div([html.Div("Hospital Navigation",style={"fontWeight":"800","fontSize":"18px","marginBottom":"14px"}),
            html.Div("MAIN PAGES",style={"fontSize":"10px","fontWeight":"800","letterSpacing":"1.2px","color":"#718096","margin":"8px 0"}),
            html.A("⌂  Overview",href="/overview",id="nav-overview",className="drawer-link"),
            html.A("▦  Dashboard",href="/dashboard",id="nav-dashboard",className="drawer-link"),
            html.Div("ANALYSIS",style={"fontSize":"10px","fontWeight":"800","letterSpacing":"1.2px","color":"#718096","margin":"14px 0 6px"}),
            html.A("✦  Findings",href="/findings",id="nav-findings",className="drawer-link"),
            html.A("▤  Dataset",href="/dataset",id="nav-dataset",className="drawer-link"),
            html.Div("INFORMATION",style={"fontSize":"10px","fontWeight":"800","letterSpacing":"1.2px","color":"#718096","margin":"14px 0 6px"}),
            html.A("ⓘ  About",href="/about",id="nav-about",className="drawer-link"),
            html.Hr(),
            html.Div("Dashboard actions",style={"fontWeight":"800","margin":"10px 0"}),
            html.Button("Reset dashboard filters",id="menu-reset-filters",n_clicks=0,style={"width":"100%","marginTop":"7px","padding":"9px","border":0,"borderRadius":"7px","background":"#fff1e8","cursor":"pointer"}),
            html.Button("Generate documented report",id="global-generate-report",n_clicks=0,style={"width":"100%","marginTop":"7px","padding":"9px","border":0,"borderRadius":"7px","background":"#e7f7ef","cursor":"pointer"}),
            dcc.Download(id="global-report-download"),
            html.Button("Print dashboard",id="global-print",n_clicks=0,style={"width":"100%","marginTop":"7px","padding":"9px","border":"1px solid #b8cce5","borderRadius":"7px","background":"#ffffff","cursor":"pointer"}),
            html.Button("Download PDF report",id="global-pdf-report",n_clicks=0,style={"width":"100%","marginTop":"7px","padding":"9px","border":0,"borderRadius":"7px","background":"#e7f7ef","cursor":"pointer"}),
            dcc.Download(id="global-pdf-download"),
            html.Div(id="global-pdf-status",style={"fontSize":"12px","color":"#456","marginTop":"5px"}),
            html.Div(id="global-action-status",style={"fontSize":"12px","color":"#456","marginTop":"6px"}),
            html.Button("ETB ⇄ USD Calculator",id="menu-currency-toggle",n_clicks=0,style={"width":"100%","marginTop":"7px","padding":"9px","border":"1px solid #b8cce5","borderRadius":"7px","background":"white","cursor":"pointer"}),
            html.Div([
                html.H4("Flexible ETB ⇄ USD Converter", style={"margin":"4px 0 10px","color":"#06458f"}),
                html.Label("Ethiopian Birr (ETB)", style={"display":"block","fontWeight":"700"}),
                dcc.Input(id="hsp-currency-v2-etb",type="number",value=0,min=0,step="any",
                          placeholder="Enter any amount in ETB",
                          style={"width":"100%","padding":"9px","boxSizing":"border-box","marginTop":"4px"}),
                html.Div("⇅",style={"textAlign":"center","fontSize":"22px","fontWeight":"800","color":"#06458f","padding":"3px"}),
                html.Label("US Dollar (USD)", style={"display":"block","fontWeight":"700"}),
                dcc.Input(id="hsp-currency-v2-usd",type="number",value=0,min=0,step="any",
                          placeholder="Enter any amount in USD",
                          style={"width":"100%","padding":"9px","boxSizing":"border-box","marginTop":"4px"}),
                html.Label("Exchange rate (how many ETB for 1 USD)",style={"display":"block","marginTop":"12px","fontWeight":"700"}),
                dcc.Input(id="hsp-currency-v2-rate",type="number",value=None,min=0.0000001,step="any",
                          placeholder="Enter rate, e.g. 160",
                          style={"width":"100%","padding":"9px","boxSizing":"border-box","marginTop":"4px"}),
                html.Div(id="hsp-currency-v2-reference",style={"marginTop":"9px","padding":"10px","background":"#f3f7fc","borderRadius":"7px","fontWeight":"700"}),
                dcc.Store(id="hsp-currency-v2-last-edited",data="etb"),
                html.Button("Get live exchange rate",id="hsp-currency-v2-fetch-rate",n_clicks=0,style={"width":"100%","marginTop":"8px","padding":"9px","border":"1px solid #8bb8d8","borderRadius":"7px","background":"#e8f2ff","cursor":"pointer"}),
                html.Div(id="hsp-currency-v2-status",style={"fontSize":"12px","marginTop":"6px","color":"#456"}),
                html.Div("Type in either amount box. The other amount updates automatically.",style={"fontSize":"12px","color":"#526579","marginTop":"9px"})
            ],id="menu-currency-panel",style={"display":"none","padding":"8px 0"}),
            html.Button("⚙ Settings",id="global-settings-toggle",n_clicks=0,style={"width":"100%","marginTop":"10px","padding":"10px","background":"#06458f","color":"white","border":0,"borderRadius":"7px","cursor":"pointer"}),
            html.Hr(),
            html.Div("Favorites",style={"fontWeight":"700","margin":"8px 0"}),
            html.Button("☆ Add current page to favorites",id="global-favorite-toggle",n_clicks=0,
                        style={"padding":"8px","borderRadius":"7px","border":"1px solid #b8cce5","background":"white"}),
            html.Div(id="global-favorites",children="No favorites yet"),
            html.Div("Recently viewed",style={"fontWeight":"700","margin":"12px 0 8px"}),
            html.Div(id="global-recent",children="Overview")
        ],style={"padding":"20px"})
    ],id="global-drawer",style={"position":"fixed","zIndex":"1600","top":"84px","left":"0","bottom":"0",
       "width":"270px","background":"#fff","boxShadow":"5px 0 18px rgba(0,0,0,.18)","overflowY":"auto",
       "transform":"translateX(-110%)","transition":"transform .2s"}),
    html.Div([
        html.Div([html.H3("Dashboard Settings",style={"marginTop":"0","color":"#06458f"}),
            html.Label("Language"),
            dcc.Dropdown(id="global-language",value="en",clearable=False,persistence=True,persistence_type="local",options=[
                {"label":"English","value":"en"},{"label":"አማርኛ","value":"am"},
                {"label":"العربية","value":"ar"},{"label":"ትግርኛ","value":"ti"},
                {"label":"Afaan Oromoo","value":"om"}]),
            html.Div("Selected language: English", id="global-language-current",
                     style={"fontSize":"12px","color":"#526579","marginTop":"5px"}),
            html.Label("Theme",style={"display":"block","marginTop":"12px"}),
            dcc.RadioItems(id="global-theme",value="light",options=[
                {"label":" Light","value":"light"},{"label":" Dark","value":"dark"}],inline=True),
            html.Label("Brightness",style={"display":"block","marginTop":"12px"}),
            dcc.Slider(id="global-brightness",min=50,max=130,step=5,value=100,
                       marks={50:"50%",100:"100%",130:"130%"}),
            html.Label("Font size",style={"display":"block","marginTop":"12px"}),
            dcc.Slider(id="global-font",min=12,max=22,step=1,value=14,marks={12:"12",16:"16",22:"22"}),
            dcc.Checklist(id="global-accessibility",value=[],options=[
                {"label":" High contrast","value":"contrast"},
                {"label":" Reduced motion","value":"motion"}],
                style={"marginTop":"12px"}),
            html.Label("Time zone",style={"display":"block","marginTop":"12px"}),
            dcc.Dropdown(id="global-timezone",value="Africa/Addis_Ababa",clearable=False,options=[
                {"label":"Ethiopia — Addis Ababa","value":"Africa/Addis_Ababa"},
                {"label":"UTC","value":"UTC"},{"label":"East Africa — Nairobi","value":"Africa/Nairobi"},
                {"label":"Europe — London","value":"Europe/London"},{"label":"US — New York","value":"America/New_York"}]),
            html.Label("Calendar / date",style={"display":"block","marginTop":"12px"}),
            dcc.DatePickerSingle(id="global-calendar",date=D_MAX,min_date_allowed=D_MIN,max_date_allowed=D_MAX),
            html.Button("Reset personal preferences",id="global-reset-preferences",n_clicks=0,
                style={"width":"100%","marginTop":"16px","padding":"10px","background":"#06458f","color":"white","border":0,"borderRadius":"7px"}),
            html.Button("Close settings",id="global-settings-close",n_clicks=0,
                style={"width":"100%","marginTop":"8px","padding":"9px"})
        ],style={"padding":"20px"})
    ],id="global-settings",style={"display":"none","position":"fixed","zIndex":"1700","right":"12px","top":"84px",
       "width":"min(390px, calc(100vw - 24px))","maxHeight":"85vh","overflowY":"auto","background":"white",
       "borderRadius":"12px","boxShadow":"0 8px 32px rgba(0,0,0,.25)"}),


    html.Div(style={**PAGE_W, "padding": "16px clamp(12px, 2.5vw, 40px) 30px", "boxSizing":"border-box"}, children=[
        html.Div(id="page-overview", children=[
            html.Div([html.Div("WELCOME", style={"fontSize": "12px", "fontWeight": "700", "letterSpacing": "2px", "color": SKY}),
                      html.H1("Hospital Service Performance Overview", style={"fontSize": "32px", "color": NAVY, "margin": "8px 0"}),
                      html.P("A quick summary of patient visits, waiting time, service cost and patient satisfaction. "
                             "Use the menu above to move between the pages.",
                             style={"color": MUTED, "fontSize": "15px", "margin": "0"})],
                     style={**CARD, "padding": "30px", "border": "0", "borderTop": f"5px solid {SKY}", "marginBottom": "14px"}),
            html.Div([
                html.Div([html.Div(f"{TOTAL}", style={"fontSize": "34px", "fontWeight": "700", "color": NAVY}),
                          html.Div("Total patient visits", style={"color": MUTED, "fontSize": "12px"})],
                         style={**CARD, "flex": "1", "minWidth": "170px", "borderLeft": f"5px solid {SKY}"}),
                html.Div([html.Div(f"{len(DEPTS)}", style={"fontSize": "34px", "fontWeight": "700", "color": NAVY}),
                          html.Div("Departments", style={"color": MUTED, "fontSize": "12px"})],
                         style={**CARD, "flex": "1", "minWidth": "170px", "borderLeft": "5px solid #0072B2"}),
                html.Div([html.Div(f"{df['Wait_Time_Min'].mean():.1f}", style={"fontSize": "34px", "fontWeight": "700", "color": NAVY}),
                          html.Div("Average waiting time (min)", style={"color": MUTED, "fontSize": "12px"})],
                         style={**CARD, "flex": "1", "minWidth": "170px", "borderLeft": "5px solid #E69F00"}),
                html.Div([html.Div(f"{df['Patient_Satisfaction'].mean():.2f}", style={"fontSize": "34px", "fontWeight": "700", "color": NAVY}),
                          html.Div("Average satisfaction (1-5)", style={"color": MUTED, "fontSize": "12px"})],
                         style={**CARD, "flex": "1", "minWidth": "170px", "borderLeft": "5px solid #009E73"}),
                html.Div([html.Div(PERIOD, style={"fontSize": "22px", "fontWeight": "700", "color": NAVY, "lineHeight": "1.7"}),
                          html.Div("Observation period", style={"color": MUTED, "fontSize": "12px"})],
                         style={**CARD, "flex": "1", "minWidth": "170px", "borderLeft": f"5px solid {NEUTRAL}"}),
            ], style={"display": "flex", "gap": "14px", "flexWrap": "wrap", "marginBottom": "14px"}),
            html.H2("Explore the dashboard", style={"fontSize": "21px", "color": NAVY, "margin": "22px 0 10px 0"}),
            html.Div([
                html.A([html.Div("▦", style={"fontSize": "26px", "color": SKY}), html.H3("Dashboard", style={"color": NAVY, "margin": "6px 0"}),
                        html.P("KPIs, interactive filters and all charts.", style={"color": MUTED, "margin": "0", "fontSize": "13px"})],
                       href="/dashboard", className="navcard", style={**CARD, "textDecoration": "none", "display": "block"}),
                html.A([html.Div("✦", style={"fontSize": "26px", "color": SKY}), html.H3("Findings", style={"color": NAVY, "margin": "6px 0"}),
                        html.P("Key findings and one recommendation.", style={"color": MUTED, "margin": "0", "fontSize": "13px"})],
                       href="/findings", className="navcard", style={**CARD, "textDecoration": "none", "display": "block"}),
                html.A([html.Div("▤", style={"fontSize": "26px", "color": SKY}), html.H3("Dataset", style={"color": NAVY, "margin": "6px 0"}),
                        html.P("Records, cleaning log, statistics and frequency tables.", style={"color": MUTED, "margin": "0", "fontSize": "13px"})],
                       href="/dataset", className="navcard", style={**CARD, "textDecoration": "none", "display": "block"}),
                html.A([html.Div("ⓘ", style={"fontSize": "26px", "color": SKY}), html.H3("About", style={"color": NAVY, "margin": "6px 0"}),
                        html.P("Purpose, questions, method and how to use it.", style={"color": MUTED, "margin": "0", "fontSize": "13px"})],
                       href="/about", className="navcard", style={**CARD, "textDecoration": "none", "display": "block"}),
            ], style=grid("1fr 1fr 1fr 1fr")),
            html.Div([html.H3("Accessible colours", style={"color": NAVY, "marginTop": "0"}),
                      html.P("The charts use colour-blind-safe palettes (Okabe-Ito for departments, an orange-to-purple scale for "
                             "satisfaction, Viridis for the heatmap). Important charts also use labels, position and symbols, "
                             "so colour is never the only way to read them.",
                             style={"color": TEXT, "fontSize": "13px", "margin": "0", "lineHeight": "1.6"})],
                     style={**CARD, "marginTop": "4px"}),
        ]),
        html.Div(id="page-dashboard", children=[
        # filters
        html.Div([
            fbox("Department", dcc.Dropdown(id="f_dept", multi=True, value=DEPTS, options=[{"label": x, "value": x} for x in DEPTS])),
            fbox("Visit type", dcc.Dropdown(id="f_type", multi=True, value=TYPES, options=[{"label": x, "value": x} for x in TYPES])),
            fbox("Gender", dcc.Dropdown(id="f_gender", multi=True, value=GENDERS, options=[{"label": x, "value": x} for x in GENDERS])),
            fbox("Date range", html.Div(dcc.DatePickerRange(
                id="f_date", min_date_allowed=D_MIN, max_date_allowed=D_MAX, start_date=D_MIN, end_date=D_MAX,
                display_format="DD MMM YYYY"))),
            fbox("Parameter: waiting-time target (minutes)", dcc.Slider(
                id="p_wait", min=15, max=60, step=5, value=30, marks={15: "15", 30: "30", 45: "45", 60: "60"})),
            html.Button("Reset filters", id="btn_reset", n_clicks=0,
                        style={"alignSelf": "center", "padding": "9px 16px", "background": NAVY, "color": "#fff",
                               "border": "0", "borderRadius": "4px", "fontWeight": "600", "cursor": "pointer"}),
        ], style={**CARD, "display": "flex", "gap": "14px", "flexWrap": "wrap"}),
        html.P(id="filter_note", style={"color": MUTED, "fontSize": "13px", "margin": "6px 4px 12px 4px"}),

        html.Div(id="sec-summary", style={"scrollMarginTop": "76px"}),
        # Main COVID-style block: counters | main visual | ranked list
        html.Div([
            html.Div([kpi("Total visits", "k_visits", SKY), kpi("Average waiting time (min)", "k_wait", "#0072B2"),
                      kpi("Visits over the waiting target", "k_long", "#E69F00"), kpi("Average satisfaction (1-5)", "k_sat", "#009E73"),
                      kpi("Average service cost (ETB)", "k_cost", NEUTRAL)],
                     style={"display": "flex", "flexDirection": "column", "gap": "10px"}),
            graph("g_bubble", "590px"), graph("g_visits", "590px"),
        ], style=grid("230px 1fr 0.7fr")),
        html.Div([graph("g_trend"), graph("g_satdist"), graph("g_type")], style=grid("1.3fr 1fr 0.8fr")),

        section("Compare departments - with uncertainty", "Error bars show the 95% confidence interval of the average.", "sec-uncertainty"),
        html.Div([graph("g_wait"), graph("g_satdept"), graph("g_icon")], style=grid("1fr 1fr 1fr")),

        html.Div([
            html.H2("Further Analysis: Relationships and Distributions",
                    style={"fontSize": "21px", "color": NAVY, "margin": "24px 0 12px 0"}),
            html.Div([graph("g_scatter"), graph("g_corr"), graph("g_box"), graph("g_hist"),
                      graph("g_satstack"),
                      graph("g_heat")],
                     style=grid("1fr 1fr")),
        ]),

        ]),
        html.Div(id="page-findings", children=[
            html.Div([html.Div("INSIGHTS & ACTION PLAN", style={"fontSize": "12px", "fontWeight": "700", "letterSpacing": "2px", "color": SKY}),
                      html.H1("Key Findings & Recommendations", style={"fontSize": "30px", "color": NAVY, "margin": "8px 0"}),
                      html.P("Evidence from the selected hospital visits, translated into practical service improvements. Set filters on the Dashboard page to update these findings.",
                             style={"color": MUTED, "fontSize": "14px"})],
                     style={**CARD, "padding": "28px", "border": "0", "borderTop": f"5px solid {SKY}", "marginBottom": "16px"}),
            html.Div(id="findings", style={**CARD, "marginBottom": "14px", "borderLeft": f"5px solid {SKY}"}),
        ]),
        html.Div(id="page-dataset", children=[
            html.Div([html.Div("DATA CENTER", style={"fontSize": "12px", "fontWeight": "700", "letterSpacing": "2px", "color": SKY}),
                      html.H1("Hospital Visit Dataset", style={"fontSize": "30px", "color": NAVY, "margin": "8px 0"}),
                      html.P("Explore the records, data quality, variable definitions and statistical summaries.",
                             style={"color": MUTED, "fontSize": "14px"})],
                     style={**CARD, "padding": "28px", "border": "0", "borderTop": f"5px solid {SKY}", "marginBottom": "16px"}),

        section("Dataset", "The records behind every chart. The table follows the filters; click a column name to sort, "
                           "or type in the row under the names to search.", "sec-data"),
        html.Div([
            html.Div([html.Div(id="tbl_count", style={"fontWeight": "600", "color": NAVY}),
                      html.Div([
                          html.Button("Reset dataset filters", id="btn_reset_table", n_clicks=0,
                                      style={"padding": "8px 14px", "background": "#64748b", "color": "#fff",
                                             "border": "0", "borderRadius": "4px", "fontWeight": "600",
                                             "cursor": "pointer", "marginRight": "8px"}),
                          html.Button("Download filtered data (CSV)", id="btn_download", n_clicks=0,
                                      style={"padding": "8px 14px", "background": SKY, "color": "#fff", "border": "0",
                                             "borderRadius": "4px", "fontWeight": "600", "cursor": "pointer"}),
                      ]),
                      dcc.Download(id="dl_data")],
                     style={"display": "flex", "justifyContent": "space-between", "alignItems": "center", "marginBottom": "10px"}),
            dash_table.DataTable(
                id="tbl_data",
                # Keep the original per-column filter row and enable correct
                # text, numeric, and date filtering for every dataset variable.
                columns=[
                    {
                        "name": TABLE_LABELS[c],
                        "id": c,
                        "type": (
                            "datetime" if c == "Visit_Date"
                            else "numeric" if c in NUM_COLS
                            else "text"
                        ),
                        "filter_options": {"case": "insensitive"},
                    }
                    for c in TABLE_COLS
                ],
                data=[],
                page_size=12,
                sort_action="native",
                filter_action="native",
                filter_options={"case": "insensitive", "placeholder_text": "Filter this column..."},
                style_table={"overflowX": "auto"},
                style_header={"backgroundColor": NAVY, "color": "#fff", "fontWeight": "700", "border": "0"},
                style_filter={
                    "backgroundColor": "#eef5fb",
                    "color": NAVY,
                    "fontSize": "12px",
                    "padding": "8px",
                },
                style_cell={"fontFamily": FONT, "fontSize": "13px", "padding": "7px 10px", "textAlign": "left",
                            "border": "0", "borderBottom": f"1px solid {GRIDC}"},
                style_data_conditional=[{"if": {"row_index": "odd"}, "backgroundColor": "#f3f5f8"}]),
        ], style={**CARD, "marginBottom": "14px"}),
        html.Div([html.H4("Data cleaning log", style={"marginTop": "0", "color": NAVY}),
                  html.Ul([html.Li(x) for x in CLEAN_LOG], style={"color": TEXT, "fontSize": "13px", "lineHeight": "1.6"})],
                 style={**CARD, "marginBottom": "14px"}),
        html.Div([html.Div([html.H4("Variable dictionary", style={"marginTop": "0", "color": NAVY}), DICTIONARY], style=CARD),
                  html.Div(id="tbl_stats", style=CARD)], style=grid("1fr 1fr")),
        html.Div(id="tbl_freq", style={**CARD, "marginBottom": "14px"}),
        ]),
        html.Div(id="page-about", children=[
            html.Div([html.Div("PROJECT OVERVIEW", style={"fontSize": "12px", "fontWeight": "700", "letterSpacing": "2px", "color": SKY}),
                      html.H1("About This Dashboard", style={"fontSize": "32px", "color": NAVY, "margin": "8px 0"}),
                      html.P("A data-driven view of hospital service performance, patient flow and patient experience.",
                             style={"color": MUTED, "fontSize": "15px"})],
                     style={**CARD, "padding": "30px", "border": "0", "borderTop": f"5px solid {SKY}", "marginBottom": "18px"}),
            html.Div([
                html.Div([html.H3("Project purpose", style={"color": NAVY}),
                          html.P("This project analyzes hospital visit records to understand how patients use hospital departments and how waiting time, consultation time, service cost and satisfaction vary. The dashboard helps users identify service strengths and areas that may need improvement.")], style=CARD),
                html.Div([html.H3("Main questions", style={"color": NAVY}),
                          html.Ul([html.Li("How many patient visits were recorded, and which departments received the most visits?"),
                                   html.Li("Which departments have longer average waiting times?"),
                                   html.Li("How does patient satisfaction differ across departments?"),
                                   html.Li("How are service cost and consultation time distributed?"),
                                   html.Li("Does waiting time appear to be related to satisfaction?")],
                                  style={"lineHeight": "1.9", "color": TEXT})], style=CARD),
            ], style=grid("1fr 1fr")),
            html.Div([
                html.Div([html.H3("Dataset profile", style={"color": NAVY}),
                          html.Div([html.Div([html.Div(str(TOTAL), style={"fontSize": "30px", "fontWeight": "700", "color": NAVY}), html.Div("Patient visits", style={"color": MUTED, "fontSize": "12px"})], style={**CARD, "flex": "1"}),
                                    html.Div([html.Div("5", style={"fontSize": "30px", "fontWeight": "700", "color": NAVY}), html.Div("Departments", style={"color": MUTED, "fontSize": "12px"})], style={**CARD, "flex": "1"}),
                                    html.Div([html.Div("10", style={"fontSize": "30px", "fontWeight": "700", "color": NAVY}), html.Div("Main variables", style={"color": MUTED, "fontSize": "12px"})], style={**CARD, "flex": "1"})],
                                   style={"display": "flex", "gap": "12px", "flexWrap": "wrap"}),
                          html.P(f"Source file: {SOURCE}. Observation period: {PERIOD}. Each row represents one hospital visit.", style={"color": MUTED, "fontSize": "13px"})], style=CARD),
                html.Div([html.H3("Analysis and data preparation", style={"color": NAVY}),
                          html.Ol([html.Li("Load the supplied hospital visit dataset."),
                                   html.Li("Standardize column names and category labels."),
                                   html.Li("Convert dates and numeric fields to suitable data types."),
                                   html.Li("Check missing values, duplicates and impossible values."),
                                   html.Li("Keep plausible unusual observations and document cleaning decisions."),
                                   html.Li("Calculate descriptive statistics, frequency tables and dashboard indicators.")],
                                  style={"lineHeight": "1.9", "color": TEXT})], style=CARD),
            ], style=grid("1fr 1fr")),
            html.Div([
                html.H3("Understanding the dashboard indicators", style={"color": NAVY}),
                html_table(pd.DataFrame([
                    ["Total visits", "Number of visit records remaining after the selected filters."],
                    ["Average waiting time", "Mean time patients waited before consultation, in minutes."],
                    ["Visits over target", "Percentage of visits whose waiting time is above the selected target."],
                    ["Average satisfaction", "Mean patient rating on a scale from 1 (lowest) to 5 (highest)."],
                    ["Average service cost", "Mean recorded service cost in Ethiopian Birr (ETB)."],
                ], columns=["Indicator", "What it means"]))
            ], style={**CARD, "marginBottom": "14px"}),
            html.Div([
                html.H3("How to use the dashboard", style={"color": NAVY}),
                html.Ol([html.Li("Open Dashboard to view the KPIs and charts."),
                         html.Li("Use department, visit type, gender and date filters to focus the analysis."),
                         html.Li("Change the waiting-time target to compare visits against a different threshold."),
                         html.Li("Open Findings to read the evidence-based observations and recommendations."),
                         html.Li("Open Dataset to inspect records, sort or search the table, and download filtered data."),
                         html.Li("Use Reset filters to restore the original selection.")],
                        style={"lineHeight": "2", "color": TEXT}),
                html.P("Important limitations: the dataset contains a limited number of visit records. Satisfaction is an ordinal rating, and a relationship between two variables does not prove that one causes the other.",
                       style={"color": MUTED, "fontSize": "13px", "borderTop": f"1px solid {GRIDC}", "paddingTop": "12px"})
            ], style={**CARD, "marginBottom": "14px"}),
        ]),
    ]),
])


# ---------------- WORKING DASHBOARD REFRESH ----------------
# The Refresh button is also an Input to the main update() callback below.
# That callback recalculates every KPI, finding, Plotly figure, summary table,
# and data-table record using the currently selected filters. This callback
# provides visible confirmation so the user can see that the click was handled.
@app.callback(
    Output("global-refresh-status", "children"),
    Input("global-refresh", "n_clicks"),
    prevent_initial_call=True,
)
def confirm_dashboard_refresh(n_clicks):
    stamp = pd.Timestamp.now(tz="Africa/Addis_Ababa").strftime("%H:%M:%S")
    return f"Updated at {stamp}"


# ---------------- GLOBAL UTILITIES ----------------
@app.callback(Output("global-drawer","style"), Input("menu-toggle","n_clicks"),
              Input("url","pathname"), State("global-drawer","style"), prevent_initial_call=True)
def toggle_global_drawer(n, pathname, style):
    # A route change closes the drawer. Only the hamburger opens/toggles it.
    if ctx.triggered_id == "url":
        opened = False
    else:
        opened = not bool(style and style.get("transform") == "translateX(0)")
    return {"position":"fixed","zIndex":"1600","top":"84px","left":"0","bottom":"0","width":"270px",
            "maxWidth":"min(300px, 85vw)", "background":"#fff","boxShadow":"5px 0 18px rgba(0,0,0,.18)","overflowY":"auto",
            "transform":"translateX(0)" if opened else "translateX(-110%)","transition":"transform .2s"}

@app.callback(Output("menu-currency-panel","style"),Input("menu-currency-toggle","n_clicks"),State("menu-currency-panel","style"),prevent_initial_call=True)
def toggle_menu_currency(clicks, style):
    visible=not bool(style and style.get("display")=="block")
    return {"display":"block" if visible else "none","padding":"8px 0"}

@app.callback(Output("global-settings","style"),Input("global-settings-toggle","n_clicks"),
              Input("global-settings-close","n_clicks"),State("global-settings","style"))
def toggle_global_settings(open_n, close_n, style):
    if ctx.triggered_id == "global-settings-close":
        show=False
    else:
        show=not bool(style and style.get("display")=="block")
    return {"display":"block" if show else "none","position":"fixed","zIndex":"1700","right":"12px","top":"84px",
            "width":"min(390px, calc(100vw - 24px))","maxHeight":"85vh","overflowY":"auto","background":"white",
            "borderRadius":"12px","boxShadow":"0 8px 32px rgba(0,0,0,.25)"}

@app.callback(
    Output("hsp-currency-v2-etb", "value"),
    Output("hsp-currency-v2-usd", "value"),
    Output("hsp-currency-v2-reference", "children"),
    Output("hsp-currency-v2-last-edited", "data"),
    Input("hsp-currency-v2-etb", "value"),
    Input("hsp-currency-v2-usd", "value"),
    Input("hsp-currency-v2-rate", "value"),
    Input("hsp-currency-v2-last-edited", "data"),
)
def update_two_way_currency(etb_amount, usd_amount, rate, last_edited):
    """Update the opposite currency whenever either amount or the rate changes."""
    import math

    trigger = ctx.triggered_id
    try:
        usd_to_etb = float(rate)
        if not math.isfinite(usd_to_etb) or usd_to_etb <= 0:
            raise ValueError
    except (TypeError, ValueError):
        return no_update, no_update, "Enter a valid exchange rate (ETB for 1 USD).", no_update

    reverse_rate = 1.0 / usd_to_etb
    reference = html.Div([
        html.Div(f"1 USD = {usd_to_etb:,.6f} ETB"),
        html.Div(f"1 ETB = {reverse_rate:,.8f} USD", style={"marginTop":"4px"}),
    ])

    if trigger == "hsp-currency-v2-usd":
        try:
            value = float(usd_amount or 0)
            if not math.isfinite(value) or value < 0:
                raise ValueError
            return round(value * usd_to_etb, 2), no_update, reference, "usd"
        except (TypeError, ValueError):
            return no_update, no_update, reference, no_update

    if trigger == "hsp-currency-v2-rate":
        trigger = "hsp-currency-v2-usd" if last_edited == "usd" else "hsp-currency-v2-etb"

    if trigger == "hsp-currency-v2-last-edited":
        return no_update, no_update, reference, no_update

    try:
        value = float(etb_amount or 0)
        if not math.isfinite(value) or value < 0:
            raise ValueError
        return no_update, round(value / usd_to_etb, 2), reference, "etb"
    except (TypeError, ValueError):
        return no_update, no_update, reference, no_update


@app.callback(
    Output("hsp-currency-v2-rate", "value"),
    Output("hsp-currency-v2-status", "children"),
    Input("hsp-currency-v2-fetch-rate", "n_clicks"),
    prevent_initial_call=True,
)
def fetch_live_currency_rate(n_clicks):
    """Fetch the single reference rate: 1 USD in ETB."""
    from_currency, to_currency = "USD", "ETB"
    try:
        import json as _json
        from urllib.request import Request, urlopen
        req = Request(f"https://open.er-api.com/v6/latest/{from_currency}",
                      headers={"User-Agent": "HSP-Dashboard/1.0"})
        with urlopen(req, timeout=10) as response:
            payload = _json.loads(response.read().decode("utf-8"))
        rate = float(payload.get("rates", {}).get(to_currency))
        if payload.get("result") != "success" or rate <= 0:
            raise ValueError("The exchange service did not return a valid rate.")
        stamp = payload.get("time_last_update_utc", "latest available update")
        return rate, f"Rate updated: 1 USD = {rate:,.6f} ETB. The reverse rate is calculated automatically. ({stamp})"
    except Exception as exc:
        return no_update, f"Live rate unavailable ({exc}). Enter the value for 1 USD = ___ ETB manually."

app.clientside_callback("""
function(n, pathname) {
  if (!n) return '';
  const body = document.body;
  ['overview','dashboard','findings','dataset','about'].forEach(
    page => body.classList.remove('print-' + page)
  );
  const page = (pathname || '/overview').replace('/', '') || 'overview';
  body.classList.add('print-' + (['overview','dashboard','findings','dataset','about'].includes(page) ? page : 'overview'));
  window.print();
  return '';
}
""", Output("global-translation-sentinel","title"),
    Input("global-print","n_clicks"), State("url","pathname"), prevent_initial_call=True)


@app.callback(Output("global-pdf-download","data"), Output("global-pdf-status","children"),
              Input("global-pdf-report","n_clicks"),
              State("f_dept","value"),State("f_type","value"),State("f_gender","value"),
              State("f_date","start_date"),State("f_date","end_date"),prevent_initial_call=True)
def generate_pdf_report(n, depts, types, genders, start, end):
    data = filter_df(depts, types, genders, start, end)
    if data.empty:
        return no_update, "No records match the current filters; PDF was not generated."
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import mm
        import io
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=landscape(A4), rightMargin=14*mm, leftMargin=14*mm, topMargin=14*mm, bottomMargin=14*mm)
        styles = getSampleStyleSheet()
        story = [Paragraph("Hospital Service Performance Dashboard", styles["Title"]),
                 Paragraph("Documented Hospital Performance Report", styles["Heading2"]),
                 Paragraph(f"Reporting period: {start or 'All dates'} to {end or 'All dates'}", styles["BodyText"]),
                 Paragraph(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}", styles["BodyText"]), Spacer(1, 8)]
        metrics = [["Metric", "Value"], ["Total visits", f"{len(data):,}"],
                   ["Average waiting time", f"{data['Wait_Time_Min'].mean():.2f} min"],
                   ["Average consultation time", f"{data['Consultation_Time_Min'].mean():.2f} min"],
                   ["Average satisfaction", f"{data['Patient_Satisfaction'].mean():.2f} / 5"],
                   ["Average service cost", f"{data['Service_Cost_ETB'].mean():,.2f} ETB"]]
        story += [Table(metrics, colWidths=[65*mm, 65*mm]), Spacer(1, 10), Paragraph("Department performance", styles["Heading2"])]
        grouped = data.groupby("Department").agg(Visits=("Department","size"), Average_Wait_Min=("Wait_Time_Min","mean"),
            Average_Satisfaction=("Patient_Satisfaction","mean"), Average_Cost_ETB=("Service_Cost_ETB","mean")).round(2).reset_index()
        rows = [list(grouped.columns)] + grouped.astype(str).values.tolist()
        tbl = Table(rows, repeatRows=1)
        tbl.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#064b70")),("TEXTCOLOR",(0,0),(-1,0),colors.white),
            ("GRID",(0,0),(-1,-1),0.4,colors.HexColor("#b8c8d8")),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#eef5f8")]),
            ("PADDING",(0,0),(-1,-1),6)]))
        story += [tbl, Spacer(1, 10), Paragraph("Interpretation and limitations", styles["Heading2"]),
            Paragraph("This report describes records included by the current dashboard filters. Results depend on source-data completeness and measurement definitions; they are not an independently audited clinical or financial report.", styles["BodyText"])]
        doc.build(story)
        buffer.seek(0)
        return dcc.send_bytes(buffer.getvalue(), "hospital_service_performance_report.pdf"), f"PDF report generated for {len(data):,} visit records."
    except Exception as exc:
        return no_update, f"PDF generation failed: {exc}. Use Generate documented report and print-to-PDF as an alternative."


@app.callback(
    Output("global-language-current", "children"),
    Input("global-language", "value"),
)
def show_selected_language(language):
    names = {"en": "English", "am": "አማርኛ", "ar": "العربية",
             "ti": "ትግርኛ", "om": "Afaan Oromoo"}
    return f"Selected language: {names.get(language, 'English')}"


@app.callback(Output("global-preferences","data"),
              Input("global-theme","value"),Input("global-brightness","value"),Input("global-font","value"),
              Input("global-language","value"),Input("global-timezone","value"),Input("global-accessibility","value"),
              Input("global-reset-preferences","n_clicks"),State("global-preferences","data"),
              prevent_initial_call=True)
def save_global_preferences(theme, brightness, font_size, language, timezone, accessibility, reset_n, current):
    if ctx.triggered_id == "global-reset-preferences":
        return {"theme":"light","brightness":100,"font":14,"language":"en","timezone":"Africa/Addis_Ababa",
                "contrast":False,"motion":False,"favorites":[],"recent":[]}
    current=dict(current or {})
    current.update({"theme":theme,"brightness":brightness,"font":font_size,"language":language,
                    "timezone":timezone,"contrast":"contrast" in (accessibility or []),
                    "motion":"motion" in (accessibility or [])})
    return current

app.clientside_callback("""
function(prefs, pathname, tick) {
  prefs = prefs || {};
  const b=document.body;
  b.classList.toggle('dark-mode',prefs.theme==='dark');
  b.style.filter='brightness('+(Number(prefs.brightness||100)/100)+')';
  b.style.fontSize=(prefs.font||14)+'px';
  b.style.transitionDuration=prefs.motion?'0s':'0.2s';
  b.style.outline=prefs.contrast?'2px solid currentColor':'none';
  const z=prefs.timezone||'Africa/Addis_Ababa';
  try { document.getElementById('global-clock').textContent =
    new Intl.DateTimeFormat(({'en':'en-GB','am':'am-ET','ar':'ar','ti':'ti-ET','om':'om-ET'}[(prefs.language||'en')]||'en-GB'),{timeZone:z,dateStyle:'medium',timeStyle:'medium'}).format(new Date()); } catch(e) {}
  return '';
}
""",Output("global-clock","children"),Input("global-preferences","data"),Input("url","pathname"),Input("global-clock-tick","n_intervals"))


# Translate visible interface copy, page headings, navigation, chart labels and statements.
# The client-side observer also translates Dash content that is rendered after filtering.
app.clientside_callback("""
function(language, pathname, tick) {
  const lang=language || 'en';
  const dictionaries={
    am: {
      'HOSPITAL SERVICE PERFORMANCE DASHBOARD':'የሆስፒታል አገልግሎት አፈጻጸም ዳሽቦርድ',
      'Hospital Service Performance':'የሆስፒታል አገልግሎት አፈጻጸም',
      'A clear view of patient flow, service efficiency & experience':'የታካሚ ፍሰት፣ የአገልግሎት ብቃት እና ተሞክሮ ግልጽ እይታ',
      'Overview':'አጠቃላይ እይታ','Dashboard':'ዳሽቦርድ','Findings':'ግኝቶች','Dataset':'የውሂብ ስብስብ','About':'ስለ ፕሮግራሙ',
      'Hospital Navigation':'የሆስፒታል አሰሳ','Favorites':'ተወዳጆች','Recently viewed':'በቅርቡ የታዩ',
      '☆ Add current page to favorites':'☆ ይህን ገጽ ወደ ተወዳጆች ጨምር','No favorites yet':'እስካሁን ተወዳጅ የለም','No recently viewed pages':'በቅርቡ የታዩ ገጾች የሉም',
      '↻ Refresh':'↻ አድስ','⚙ Settings':'⚙ ቅንብሮች','Dashboard Settings':'የዳሽቦርድ ቅንብሮች','Close settings':'ቅንብሮችን ዝጋ',
      'Language':'ቋንቋ','Theme':'ገጽታ','Brightness':'ብርሃን','Font size':'የፊደል መጠን','Time zone':'የሰዓት ክልል',
      'ETB per USD exchange rate':'የ1 USD የETB ምንዛሬ ተመን','Amount':'መጠን','Calendar / date':'ቀን / የቀን መቁጠሪያ',
      'Reset personal preferences':'የግል ቅንብሮችን ዳግም አስጀምር','WELCOME':'እንኳን ደህና መጡ',
      'Hospital Service Performance Overview':'የሆስፒታል አገልግሎት አፈጻጸም አጠቃላይ እይታ',
      'Total patient visits':'ጠቅላላ የታካሚ ጉብኝቶች','Departments':'የሥራ ክፍሎች',
      'Average waiting time (min)':'አማካይ የመጠበቂያ ጊዜ (ደቂቃ)','Average satisfaction':'አማካይ እርካታ',
      'Use Dashboard to view the KPIs and charts.':'KPI እና ግራፎችን ለማየት ዳሽቦርድን ይክፈቱ።',
      'Use Reset filters to restore the original selection.':'የመጀመሪያውን ምርጫ ለመመለስ ማጣሪያዎችን ዳግም ያስጀምሩ።',
      'Search hospital records…':'የሆስፒታል መዝገቦችን ፈልግ…','Dashboard actions':'የዳሽቦርድ ተግባራት','Search records':'መዝገቦችን ፈልግ','↻ Refresh dashboard':'↻ ዳሽቦርዱን አድስ','Reset dashboard filters':'የዳሽቦርድ ማጣሪያዎችን ዳግም አስጀምር','Generate documented report':'ሪፖርት ፍጠር','Currency converter':'የምንዛሬ መቀየሪያ'
    ,
      "Explore the dashboard": "ዳሽቦርዱን ይመልከቱ",
      "A quick summary of patient visits, waiting time, service cost and patient satisfaction. Use the menu above to move between the pages.": "የታካሚ ጉብኝቶች፣ የመጠበቂያ ጊዜ፣ የአገልግሎት ወጪ እና የታካሚ እርካታ አጭር ማጠቃለያ። በገጾቹ መካከል ለመንቀሳቀስ ምናሌውን ይጠቀሙ።",
      "Average satisfaction (1-5)": "አማካይ እርካታ (1-5)",
      "Observation period": "የታይታ ጊዜ",
      "Dashboard actions": "የዳሽቦርድ ተግባራት",
      "Print dashboard": "ዳሽቦርዱን አትም",
      "Download PDF report": "የPDF ሪፖርት አውርድ",
      "Get live exchange rate": "የቀጥታ ምንዛሬ ተመን አግኝ",
      "ETB per USD (exchange rate)": "በአንድ USD የETB ምንዛሬ ተመን",
      "Amount": "መጠን",
      "Currency converter": "የምንዛሬ መቀየሪያ",
      "Total visits": "ጠቅላላ ጉብኝቶች",
      "Visits by department": "በክፍል የታካሚ ጉብኝቶች",
      "Visits per month": "በወር የታካሚ ጉብኝቶች",
      "Satisfaction ratings": "የእርካታ ደረጃዎች",
      "Visit type": "የጉብኝት አይነት",
      "Average waiting time (min)": "አማካይ የመጠበቂያ ጊዜ (ደቂቃ)",
      "Average consultation time": "አማካይ የምክክር ጊዜ",
      "Patient satisfaction": "የታካሚ እርካታ",
      "Key findings": "ዋና ግኝቶች",
      "Recommendation": "ምክረ ሀሳብ",
      "Data quality": "የውሂብ ጥራት",
      "No data for the selected filters": "ለተመረጡት ማጣሪያዎች ውሂብ የለም",
      "Search records": "መዝገቦችን ፈልግ",
      "Reset dashboard filters": "የዳሽቦርድ ማጣሪያዎችን ዳግም አስጀምር",
      "Generate documented report": "የተመዘገበ ሪፖርት ፍጠር",
      "Refresh dashboard": "ዳሽቦርዱን አድስ",
      "Favorites": "ተወዳጆች",
      "Recently viewed": "በቅርቡ የታዩ",
      "About": "ስለ ፕሮግራሙ",
      "Dataset": "የውሂብ ስብስብ",
      "Findings": "ግኝቶች",
          "Hospital Service Performance Dashboard": "የሆስፒታል አገልግሎት አፈጻጸም ዳሽቦርድ",
},
    ar: {
      'HOSPITAL SERVICE PERFORMANCE DASHBOARD':'لوحة أداء خدمات المستشفى','Hospital Service Performance':'أداء خدمات المستشفى',
      'A clear view of patient flow, service efficiency & experience':'عرض واضح لتدفق المرضى وكفاءة الخدمة وتجربتهم',
      'Overview':'نظرة عامة','Dashboard':'لوحة المعلومات','Findings':'النتائج','Dataset':'مجموعة البيانات','About':'حول',
      'Hospital Navigation':'التنقل في المستشفى','Favorites':'المفضلة','Recently viewed':'شوهدت مؤخراً',
      '☆ Add current page to favorites':'☆ أضف الصفحة الحالية إلى المفضلة','No favorites yet':'لا توجد مفضلة بعد','No recently viewed pages':'لا توجد صفحات شوهدت مؤخراً',
      '↻ Refresh':'↻ تحديث','⚙ Settings':'⚙ الإعدادات','Dashboard Settings':'إعدادات لوحة المعلومات','Close settings':'إغلاق الإعدادات',
      'Language':'اللغة','Theme':'المظهر','Brightness':'السطوع','Font size':'حجم الخط','Time zone':'المنطقة الزمنية',
      'ETB per USD exchange rate':'سعر صرف ETB لكل USD','Amount':'المبلغ','Calendar / date':'التقويم / التاريخ',
      'Reset personal preferences':'إعادة ضبط التفضيلات الشخصية','WELCOME':'مرحباً',
      'Hospital Service Performance Overview':'نظرة عامة على أداء خدمات المستشفى','Total patient visits':'إجمالي زيارات المرضى',
      'Departments':'الأقسام','Average waiting time (min)':'متوسط وقت الانتظار (دقيقة)','Average satisfaction':'متوسط الرضا',
      'Search hospital records…':'ابحث في سجلات المستشفى…','Dashboard actions':'إجراءات لوحة المعلومات','Search records':'بحث السجلات','↻ Refresh dashboard':'↻ تحديث لوحة المعلومات','Reset dashboard filters':'إعادة ضبط عوامل التصفية','Generate documented report':'إنشاء تقرير موثق','Currency converter':'محول العملات',
      'Visits by department':'الزيارات حسب القسم','Visits per month':'الزيارات شهرياً','Satisfaction ratings':'تقييمات الرضا',
      'Visit type':'نوع الزيارة','Average waiting time (min)':'متوسط وقت الانتظار (دقيقة)',
      'How to use the dashboard':'كيفية استخدام لوحة المعلومات','Main questions':'الأسئلة الرئيسية',
      'Understanding the dashboard indicators':'فهم مؤشرات لوحة المعلومات','Dataset profile':'ملف مجموعة البيانات'
    ,
      "Explore the dashboard": "استكشف لوحة المعلومات",
      "A quick summary of patient visits, waiting time, service cost and patient satisfaction. Use the menu above to move between the pages.": "ملخص سريع لزيارات المرضى ووقت الانتظار وتكلفة الخدمة ورضا المرضى. استخدم القائمة للتنقل بين الصفحات.",
      "Average satisfaction (1-5)": "متوسط الرضا (1-5)",
      "Observation period": "فترة الملاحظة",
      "Dashboard actions": "إجراءات لوحة المعلومات",
      "Print dashboard": "طباعة لوحة المعلومات",
      "Download PDF report": "تنزيل تقرير PDF",
      "Get live exchange rate": "جلب سعر الصرف المباشر",
      "ETB per USD (exchange rate)": "سعر صرف ETB لكل USD",
      "Amount": "المبلغ",
      "Total visits": "إجمالي الزيارات",
      "Visits by department": "الزيارات حسب القسم",
      "Visits per month": "الزيارات شهرياً",
      "Satisfaction ratings": "تقييمات الرضا",
      "Visit type": "نوع الزيارة",
      "Average consultation time": "متوسط وقت الاستشارة",
      "Patient satisfaction": "رضا المرضى",
      "Key findings": "النتائج الرئيسية",
      "Recommendation": "التوصية",
      "Data quality": "جودة البيانات",
      "No data for the selected filters": "لا توجد بيانات للفلاتر المحددة",
      "Search records": "بحث السجلات",
      "Reset dashboard filters": "إعادة ضبط عوامل التصفية",
      "Generate documented report": "إنشاء تقرير موثق",
      "Refresh dashboard": "تحديث لوحة المعلومات",
      "Favorites": "المفضلة",
      "Recently viewed": "شوهدت مؤخراً",
      "About": "حول",
      "Dataset": "مجموعة البيانات",
      "Findings": "النتائج",
          "Hospital Service Performance Dashboard": "لوحة أداء خدمات المستشفى",
},
    ti: {
      'HOSPITAL SERVICE PERFORMANCE DASHBOARD':'ዳሽቦርድ ኣፈጻጽማ ኣገልግሎት ሆስፒታል','Hospital Service Performance':'ኣፈጻጽማ ኣገልግሎት ሆስፒታል',
      'Overview':'ሓፈሻዊ ርእይቶ','Dashboard':'ዳሽቦርድ','Findings':'ውጽኢታት','Dataset':'ስብስብ ዳታ','About':'ብዛዕባ',
      'Hospital Navigation':'ኣሰሳ ሆስፒታል','Favorites':'ፍቱዋት','Recently viewed':'ቀረባ ግዜ ዝተራእዩ',
      '↻ Refresh':'↻ ኣሐድስ','⚙ Settings':'⚙ ቅጥዕታት','Dashboard Settings':'ቅጥዕታት ዳሽቦርድ','Close settings':'ቅጥዕታት ዕጸው',
      'Language':'ቋንቋ','Theme':'ቅርጺ','Brightness':'ብርሃን','Font size':'ዓቐን ፊደል','Time zone':'ክልል ሰዓት',
      'Amount':'መጠን','Calendar / date':'ዓውደ ኣዋርሕ / ዕለት','WELCOME':'እንቋዕ ብደሓን መጻእኩም',
      'Total patient visits':'ጠቕላላ ምብጻሕ ሕሙማት','Departments':'ክፍልታት','Average waiting time (min)':'ማእከላይ ግዜ ምጽባይ (ደቒቕ)',
      'Search hospital records…':'መዛግብቲ ሆስፒታል ድለዩ…','Dashboard actions':'ተግባራት ዳሽቦርድ','Search records':'መዛግብቲ ድለዩ','↻ Refresh dashboard':'↻ ዳሽቦርድ ኣሐድስ','Reset dashboard filters':'መጻረዪታት ዳሽቦርድ ዳግም ኣቐምጥ','Generate documented report':'ሪፖርት ፍጠር','Currency converter':'መቐየሪ ባጤራ'
    ,
      "Explore the dashboard": "ነቲ ዳሽቦርድ ርአዩ",
      "A quick summary of patient visits, waiting time, service cost and patient satisfaction. Use the menu above to move between the pages.": "ሓጺር ጽማቕ ምብጻሕ ሕሙማት፣ ግዜ ምጽባይ፣ ወጻኢ ኣገልግሎትን ዕግበት ሕሙማትን። ኣብ መንጎ ገጻት ንምንቅስቓስ ሜኑ ተጠቐሙ።",
      "Average satisfaction (1-5)": "ማእከላይ ዕግበት (1-5)",
      "Observation period": "ናይ ምልከታ ግዜ",
      "Dashboard actions": "ተግባራት ዳሽቦርድ",
      "Print dashboard": "ዳሽቦርድ ኣሕትም",
      "Download PDF report": "PDF ሪፖርት ኣውርድ",
      "Get live exchange rate": "ህሉው ናይ ሸርፊ ዋጋ ርኸብ",
      "ETB per USD (exchange rate)": "ናይ ETB ን USD ሸርፊ ዋጋ",
      "Amount": "መጠን",
      "Total visits": "ጠቕላላ ምብጻሕ",
      "Visits by department": "ምብጻሕ ብክፍሊ",
      "Visits per month": "ምብጻሕ ብወርሒ",
      "Satisfaction ratings": "ደረጃ ዕግበት",
      "Visit type": "ዓይነት ምብጻሕ",
      "Average consultation time": "ማእከላይ ግዜ ምኽሪ",
      "Patient satisfaction": "ዕግበት ሕሙማት",
      "Key findings": "ቀንዲ ውጽኢታት",
      "Recommendation": "ለበዋ",
      "Data quality": "ጽሬት ዳታ",
      "No data for the selected filters": "ንዝተመርጹ መጻረዪታት ዳታ የለን",
      "Search records": "መዛግብቲ ድለዩ",
      "Reset dashboard filters": "መጻረዪታት ዳሽቦርድ ዳግም ኣቐምጥ",
      "Generate documented report": "ዝተመዝገበ ሪፖርት ፍጠር",
      "Refresh dashboard": "ዳሽቦርድ ኣሐድስ",
      "Favorites": "ፍቱዋት",
      "Recently viewed": "ቀረባ ግዜ ዝተራእዩ",
      "About": "ብዛዕባ",
      "Dataset": "ስብስብ ዳታ",
      "Findings": "ውጽኢታት",
          "Hospital Service Performance Dashboard": "ዳሽቦርድ ኣፈጻጽማ ኣገልግሎት ሆስፒታል",
},
    om: {
      'HOSPITAL SERVICE PERFORMANCE DASHBOARD':'Daashboordii Raawwii Tajaajila Hospitaalaa','Hospital Service Performance':'Raawwii Tajaajila Hospitaalaa',
      'A clear view of patient flow, service efficiency & experience':'Yaada ifa taʼe waaʼee sochii dhukkubsattootaa, gahumsa tajaajilaa fi muuxannoo',
      'Overview':'Cuunfaa','Dashboard':'Daashboordii','Findings':'Argannoowwan','Dataset':'Kuusaa daataa','About':'Waaʼee',
      'Hospital Navigation':'Qajeelcha Hospitaalaa','Favorites':'Kan jaallataman','Recently viewed':'Dhiheenya kan ilaalaman',
      '↻ Refresh':'↻ Haaromsi','⚙ Settings':'⚙ Qindaaʼinoota','Dashboard Settings':'Qindaaʼinoota Daashboordii','Close settings':'Qindaaʼinoota cufi',
      'Language':'Afaan','Theme':'Bifa','Brightness':'Ifa','Font size':'Hamma qubee','Time zone':'Naannoo saʼaatii',
      'ETB per USD exchange rate':'Gatii jijjiirraa ETB tokkoof USD','Amount':'Hamma','Calendar / date':'Kaalaandarii / guyyaa',
      'Reset personal preferences':'Filannoo dhuunfaa deebisii jalqabi','WELCOME':'BAGA NAGAAN DHUFTAN',
      'Hospital Service Performance Overview':'Cuunfaa Raawwii Tajaajila Hospitaalaa','Total patient visits':'Daawwannaa dhukkubsattootaa waliigalaa',
      'Departments':'Kutaa hojii','Average waiting time (min)':'Yeroo eegumsaa giddugaleessaa (daqiiqaa)','Average satisfaction':'Quufinsa giddugaleessaa',
      'Search hospital records…':'Galmee hospitaalaa barbaadi…','Dashboard actions':'Gochaalee daashboordii','Search records':'Galmee barbaadi','↻ Refresh dashboard':'↻ Daashboordii haaromsi','Reset dashboard filters':'Calaltuu daashboordii deebisi','Generate documented report':'Gabaasa galmaaʼe uumi','Currency converter':'Jijjiirraa maallaqaa','Visits by department':'Daawwannaa kutaa hojii irratti','Visits per month':'Daawwannaa jiʼaan',
      'Satisfaction ratings':'Sadarkaa quufinsaa','Visit type':'Gosa daawwannaa','How to use the dashboard':'Akkaataa daashboordii itti fayyadaman',
      'Main questions':'Gaaffilee ijoo','Dataset profile':'Ibsa kuusaa daataa'
    ,
      "Explore the dashboard": "Daashboordii qoradhu",
      "A quick summary of patient visits, waiting time, service cost and patient satisfaction. Use the menu above to move between the pages.": "Cuunfaa daawwannaa dhukkubsattootaa, yeroo eegumsaa, baasii tajaajilaa fi quufinsa dhukkubsattootaa. Fuulota gidduutti socho’uuf menu fayyadami.",
      "Average satisfaction (1-5)": "Quufinsa giddugaleessaa (1-5)",
      "Observation period": "Yeroo hordoffii",
      "Dashboard actions": "Gochaalee daashboordii",
      "Print dashboard": "Daashboordii maxxansi",
      "Download PDF report": "Gabaasa PDF buusi",
      "Get live exchange rate": "Gatii jijjiirraa yeroo ammaa argadhu",
      "ETB per USD (exchange rate)": "Gatii jijjiirraa ETB tokkoof USD",
      "Amount": "Hamma",
      "Total visits": "Daawwannaa waliigalaa",
      "Visits by department": "Daawwannaa kutaa hojii irratti",
      "Visits per month": "Daawwannaa ji’aan",
      "Satisfaction ratings": "Sadarkaa quufinsaa",
      "Visit type": "Gosa daawwannaa",
      "Average consultation time": "Yeroo marii giddugaleessaa",
      "Patient satisfaction": "Quufinsa dhukkubsataa",
      "Key findings": "Argannoowwan ijoo",
      "Recommendation": "Yaada furmaataa",
      "Data quality": "Qulqullina daataa",
      "No data for the selected filters": "Daataan filannoo kanaaf hin jiru",
      "Search records": "Galmee barbaadi",
      "Reset dashboard filters": "Calaltuu daashboordii deebisi",
      "Generate documented report": "Gabaasa galmaaʼe uumi",
      "Refresh dashboard": "Daashboordii haaromsi",
      "Favorites": "Kan jaallataman",
      "Recently viewed": "Dhiheenya kan ilaalaman",
      "About": "Waa’ee",
      "Dataset": "Kuusaa daataa",
      "Findings": "Argannoowwan",
          "Hospital Service Performance Dashboard": "Daashboordii Raawwii Tajaajila Hospitaalaa",
}
  };
  const common = {
    am: {
      'Search':'ፈልግ','Search hospital records…':'የሆስፒታል መዝገቦችን ፈልግ…',
      'Convert amount':'መጠን ቀይር','Amount':'መጠን','ETB → USD':'ETB → USD','USD → ETB':'USD → ETB',
      'Overview':'አጠቃላይ እይታ','Dashboard':'ዳሽቦርድ','Findings':'ግኝቶች','Dataset':'የውሂብ ስብስብ','About':'ስለ ፕሮግራሙ',
      'Total visits':'ጠቅላላ ጉብኝቶች','Visits by department':'በክፍል የታካሚ ጉብኝቶች',
      'Visits per month':'በወር የታካሚ ጉብኝቶች','Satisfaction ratings':'የእርካታ ደረጃዎች',
      'Visit type':'የጉብኝት አይነት','Average waiting time (minutes)':'አማካይ የመጠበቂያ ጊዜ (ደቂቃ)',
      'Average satisfaction (1-5)':'አማካይ እርካታ (1-5)','Key findings':'ዋና ግኝቶች',
      'Department performance':'የክፍል አፈጻጸም','Reporting period':'የሪፖርት ጊዜ'
    },
    ar: {
      'Search':'بحث','Search hospital records…':'ابحث في سجلات المستشفى…',
      'Convert amount':'تحويل المبلغ','Amount':'المبلغ',
      'Overview':'نظرة عامة','Dashboard':'لوحة المعلومات','Findings':'النتائج','Dataset':'مجموعة البيانات','About':'حول',
      'Total visits':'إجمالي الزيارات','Visits by department':'الزيارات حسب القسم',
      'Visits per month':'الزيارات شهرياً','Satisfaction ratings':'تقييمات الرضا',
      'Visit type':'نوع الزيارة','Average waiting time (minutes)':'متوسط وقت الانتظار (دقيقة)',
      'Average satisfaction (1-5)':'متوسط الرضا (1-5)','Key findings':'النتائج الرئيسية',
      'Department performance':'أداء الأقسام','Reporting period':'فترة التقرير'
    },
    ti: {
      'Search':'ድለዩ','Search hospital records…':'መዛግብቲ ሆስፒታል ድለዩ…',
      'Convert amount':'መጠን ቀይር','Amount':'መጠን',
      'Overview':'ሓፈሻዊ ርእይቶ','Dashboard':'ዳሽቦርድ','Findings':'ውጽኢታት','Dataset':'ስብስብ ዳታ','About':'ብዛዕባ',
      'Total visits':'ጠቕላላ ምብጻሕ','Visits by department':'ምብጻሕ ብክፍሊ',
      'Visits per month':'ምብጻሕ ብወርሒ','Satisfaction ratings':'ደረጃ ዕግበት',
      'Visit type':'ዓይነት ምብጻሕ','Average waiting time (minutes)':'ማእከላይ ግዜ ምጽባይ (ደቂቓ)',
      'Average satisfaction (1-5)':'ማእከላይ ዕግበት (1-5)','Key findings':'ቀንዲ ውጽኢታት',
      'Department performance':'ኣፈጻጽማ ክፍሊ','Reporting period':'ግዜ ሪፖርት'
    },
    om: {
      'Search':'Barbaadi','Search hospital records…':'Galmee hospitaalaa barbaadi…',
      'Convert amount':'Hamma jijjiiri','Amount':'Hamma',
      'Overview':'Cuunfaa','Dashboard':'Daashboordii','Findings':'Argannoowwan','Dataset':'Kuusaa daataa','About':'Waa’ee',
      'Total visits':'Daawwannaa waliigalaa','Visits by department':'Daawwannaa kutaa hojii irratti',
      'Visits per month':'Daawwannaa ji’aan','Satisfaction ratings':'Sadarkaa quufinsaa',
      'Visit type':'Gosa daawwannaa','Average waiting time (minutes)':'Yeroo eegumsaa giddugaleessaa (daqiiqaa)',
      'Average satisfaction (1-5)':'Quufinsa giddugaleessaa (1-5)','Key findings':'Argannoowwan ijoo',
      'Department performance':'Raawwii kutaa hojii','Reporting period':'Yeroo gabaasaa'
    }
  };
  const extraCommon = {
    am: {
      'Selected language: ':'የተመረጠው ቋንቋ፦ ',
      'English':'እንግሊዝኛ','Amharic':'አማርኛ','Arabic':'አረብኛ','Tigrinya':'ትግርኛ','Afaan Oromoo':'ኦሮምኛ',
      'Close':'ዝጋ','Apply':'ተግብር','Clear':'አጽዳ','Reset':'ዳግም አስጀምር',
      'Print':'አትም','Download':'አውርድ','Export':'ወደ ውጭ ላክ','Refresh':'አድስ',
      'Department':'ክፍል','Gender':'ጾታ','Date range':'የቀን ክልል','All':'ሁሉም',
      'No data.':'ውሂብ የለም።','No data':'ውሂብ የለም','Search':'ፈልግ',
      'ETB → USD':'ETB → USD','USD → ETB':'USD → ETB','Convert amount':'መጠን ቀይር'
    },
    ar: {
      'Selected language: ':'اللغة المختارة: ','English':'الإنجليزية','Amharic':'الأمهرية','Arabic':'العربية','Tigrinya':'التغرينية','Afaan Oromoo':'الأورومو',
      'Close':'إغلاق','Apply':'تطبيق','Clear':'مسح','Reset':'إعادة ضبط',
      'Print':'طباعة','Download':'تنزيل','Export':'تصدير','Refresh':'تحديث',
      'Department':'القسم','Gender':'الجنس','Date range':'النطاق الزمني','All':'الكل',
      'No data.':'لا توجد بيانات.','No data':'لا توجد بيانات','Search':'بحث',
      'Convert amount':'تحويل المبلغ'
    },
    ti: {
      'Selected language: ':'ዝተመርጸ ቋንቋ፦ ','English':'እንግሊዝኛ','Amharic':'ኣምሓርኛ','Arabic':'ዓረብኛ','Tigrinya':'ትግርኛ','Afaan Oromoo':'ኦሮምኛ',
      'Close':'ዕጸው','Apply':'ተግብር','Clear':'ኣጽርይ','Reset':'ዳግማይ ኣቐምጥ',
      'Print':'ኣሕትም','Download':'ኣውርድ','Export':'ለኣኽ','Refresh':'ኣሐድስ',
      'Department':'ክፍሊ','Gender':'ጾታ','Date range':'ክልል ዕለት','All':'ኩሉ',
      'No data.':'ዳታ የለን።','No data':'ዳታ የለን','Search':'ድለዩ',
      'Convert amount':'መጠን ቀይር'
    },
    om: {
      'Selected language: ':'Afaan filatame: ','English':'Ingiliffa','Amharic':'Amaariffa','Arabic':'Arabiffa','Tigrinya':'Tigriffa','Afaan Oromoo':'Afaan Oromoo',
      'Close':'Cufi','Apply':'Fayyadami','Clear':'Haqi','Reset':'Deebisi',
      'Print':'Maxxansi','Download':'Buusi','Export':'Ergi','Refresh':'Haaromsi',
      'Department':'Kutaa hojii','Gender':'Saala','Date range':'Daangaa guyyaa','All':'Hunda',
      'No data.':'Daataan hin jiru.','No data':'Daataan hin jiru','Search':'Barbaadi',
      'Convert amount':'Hamma jijjiiri'
    }
  };
  Object.assign(dictionaries[lang] || {}, common[lang] || {}, extraCommon[lang] || {});
  const dict=dictionaries[lang] || {};
  // Keep the original English text once. Always translate from that source,
  // never from the last translated value. This prevents mixed/stacked language.
  // Text nodes do not have dataset; WeakMap safely preserves their original English.
  if(!window.__hospitalOriginalText) window.__hospitalOriginalText = new WeakMap();
  const originalText = window.__hospitalOriginalText;
  const translateRoot=()=>{
    const walker=document.createTreeWalker(document.body,NodeFilter.SHOW_TEXT);
    let node;
    while((node=walker.nextNode())) {
      if(!node.parentElement) continue;
      if(node.parentElement.closest('script,style,noscript')) continue;
      if(!originalText.has(node)) originalText.set(node, node.nodeValue);
      const raw=originalText.get(node);
      const original=raw.trim();
      if(!original) continue;

      let translated=dict[original];
      if(!translated) {
        const keys=Object.keys(dict).sort((a,b)=>b.length-a.length);
        for(const key of keys) {
          if(original===key || original.startsWith(key+' ') || original.startsWith(key+':')) {
            translated=dict[key]+original.slice(key.length);
            break;
          }
        }
      }
      const leading=raw.match(/^\\s*/)[0];
      const trailing=raw.match(/\\s*$/)[0];
      const next=(lang==='en' || !translated) ? raw : leading+translated+trailing;
      if(node.nodeValue!==next) node.nodeValue=next;
    }

    // Translate control hints and accessibility labels as well as visible text.
    const attributes=['placeholder','title','aria-label'];
    document.querySelectorAll('input,button,select,textarea,[title],[aria-label]').forEach(el=>{
      attributes.forEach(attr=>{
        const value=el.getAttribute(attr);
        if(value===null) return;
        const key='original'+attr;
        if(el.dataset[key]===undefined) el.dataset[key]=value;
        const original=el.dataset[key];
        el.setAttribute(attr,lang==='en' ? original : (dict[original] || original));
      });
    });

    document.documentElement.lang=lang;
    document.documentElement.dir=(lang==='ar')?'rtl':'ltr';
    document.body.style.textAlign=(lang==='ar')?'right':'';
    document.body.classList.toggle('language-arabic',lang==='ar');
  };
  // Always use the newest selected language, even after the observer is created.
  window.__hospitalTranslateRoot = translateRoot;
  if(!window.__hospitalTranslationObserver) {
    window.__hospitalTranslationObserver=new MutationObserver(()=>{
      if(window.__hospitalTranslateRoot) window.__hospitalTranslateRoot();
    });
    window.__hospitalTranslationObserver.observe(document.body,{
      childList:true, subtree:true, characterData:true
    });
  }
  translateRoot();
  return '';
}
""", Output("global-translation-sentinel","children"),
Input("global-language","value"), Input("url","pathname"), Input("global-clock-tick","n_intervals"))



@app.callback(Output("global-recent-pages","data"),Input("url","pathname"),State("global-recent-pages","data"))
def track_recent_pages(pathname, recent):
    page=(pathname or "/overview").strip("/") or "overview"
    recent=[x for x in (recent or []) if x != page]
    return ([page]+recent)[:5]

@app.callback(Output("global-favorite-pages","data"),Input("global-favorite-toggle","n_clicks"),
              State("url","pathname"),State("global-favorite-pages","data"),prevent_initial_call=True)
def update_favorite_pages(clicks, pathname, favorites):
    page=(pathname or "/overview").strip("/") or "overview"
    favorites=list(favorites or [])
    if page in favorites: favorites.remove(page)
    else: favorites.append(page)
    return favorites

@app.callback(Output("global-favorites","children"),Output("global-recent","children"),
              Input("global-favorite-pages","data"),Input("global-recent-pages","data"))
def render_page_shortcuts(favorites,recent):
    names={"overview":"⌂ Overview","dashboard":"▦ Dashboard","findings":"✦ Findings",
           "dataset":"▤ Dataset","about":"ⓘ About"}
    fav_links=[html.A(names.get(x,x),href="/"+x,style={"display":"block","padding":"4px 0","color":"#0755a5"}) for x in (favorites or [])]
    recent_links=[html.A(names.get(x,x),href="/"+x,style={"display":"block","padding":"4px 0","color":"#0755a5"}) for x in (recent or [])]
    return (fav_links or ["No favorites yet"]),(recent_links or ["No recently viewed pages"])


# =====================================================================
# Each navigation route displays only its own page.
PAGES = ("overview", "dashboard", "findings", "dataset", "about")


@app.callback(
    [Output(f"page-{p}", "style") for p in PAGES] +
    [Output(f"nav-{p}", "style") for p in PAGES],
    Input("url", "pathname"))
def show_page(pathname):
    """Show exactly one page and highlight its matching navigation link."""
    visible = {"display": "block"}
    hidden = {"display": "none"}
    base_link = {
        "display": "block", "padding": "10px 12px", "margin": "4px 0",
        "borderRadius": "8px", "textDecoration": "none",
        "color": "#16436b", "fontWeight": "600"
    }
    active_link = {**base_link, "background": "#e5f2ff",
                   "color": "#06458f", "borderLeft": "4px solid #009ADE"}
    route = (pathname or "/overview").strip("/").split("/")[0]
    if route not in PAGES:
        route = "overview"
    return (
        [visible if route == p else hidden for p in PAGES] +
        [active_link if route == p else base_link for p in PAGES]
    )


# CALLBACKS
# =====================================================================
FIGS = [("g_bubble", "Departments: waiting time vs satisfaction"),
        ("g_visits", "Visits by department"), ("g_trend", "Visits per month"),
        ("g_satdist", "Satisfaction ratings"), ("g_type", "Visit type"),
        ("g_wait", "Average waiting time (min)"), ("g_satdept", "Average satisfaction (1-5)"),
        ("g_icon", "Dissatisfied patients"), ("g_scatter", "Waiting time vs satisfaction"),
        ("g_corr", "Correlation of numeric variables"), ("g_box", "Waiting time by department"),
        ("g_hist", "Waiting time distribution"), ("g_heat", "Average satisfaction by department and month"),
        ("g_satstack", "Satisfaction ratings by department (% of visits)")]
KPI_IDS = ["k_visits", "k_wait", "k_long", "k_sat", "k_cost"]
OUT_IDS = ([(k, "children") for k in KPI_IDS] + [("filter_note", "children"), ("findings", "children")]
           + [(i, "figure") for i, _ in FIGS] + [("tbl_stats", "children"), ("tbl_freq", "children"),
                                                 ("tbl_count", "children"), ("tbl_data", "data")])


def style_fig(fig, title, legend=False):
    fig.update_layout(template="simple_white", paper_bgcolor=PANEL, plot_bgcolor=PANEL,
                      font=dict(size=13, color=TEXT, family=FONT),
                      title=dict(text=title, font=dict(size=14, color=NAVY)), margin=dict(l=45, r=20, t=55, b=80 if legend else 45),
                      showlegend=legend, legend=dict(orientation="h", y=-0.25, title_text=""))
    fig.update_xaxes(gridcolor=GRIDC, zeroline=False, tickangle=45)
    fig.update_yaxes(gridcolor=GRIDC, zeroline=False)
    return fig


def empty_fig(title):
    fig = go.Figure()
    fig.add_annotation(text="No data for the selected filters", showarrow=False, font=dict(size=14, color=MUTED))
    fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
    return style_fig(fig, title)


def filter_df(depts, types, genders, start, end):
    mask = (df["Department"].isin(depts or []) & df["Visit_Type"].isin(types or []) & df["Patient_Gender"].isin(genders or [])
            & (df["Visit_Date"] >= pd.to_datetime(start)) & (df["Visit_Date"] <= pd.to_datetime(end)))
    return df.loc[mask].copy()


def table_records(d):
    t = d[TABLE_COLS].copy()
    t["Visit_Date"] = t["Visit_Date"].dt.strftime("%Y-%m-%d")
    return t.to_dict("records")


@app.callback(Output("f_dept", "value"), Output("f_type", "value"), Output("f_gender", "value"),
              Output("f_date", "start_date"), Output("f_date", "end_date"),
              Input("g_visits", "clickData"), Input("btn_reset", "n_clicks"), Input("global-reset-preferences", "n_clicks"), Input("menu-reset-filters", "n_clicks"), prevent_initial_call=True)
def actions(click, reset, reset_preferences, menu_reset):
    if ctx.triggered_id in ("btn_reset", "global-reset-preferences", "menu-reset-filters"):
        return DEPTS, TYPES, GENDERS, D_MIN, D_MAX
    if click and click.get("points"):
        return [click["points"][0]["y"]], no_update, no_update, no_update, no_update
    return no_update, no_update, no_update, no_update, no_update


@app.callback(
    Output("tbl_data", "filter_query"),
    Input("btn_reset_table", "n_clicks"),
    Input("global-reset-preferences", "n_clicks"),
    Input("global-search-button", "n_clicks"),
    State("global-search", "value"),
    Input("menu-reset-filters", "n_clicks"),
    prevent_initial_call=True,
)
def reset_dataset_filters(n_clicks, reset_preferences, search_clicks, search_query, menu_reset_clicks):
    # Search spans all visible record fields; either reset clears the query.
    if ctx.triggered_id in ("btn_reset_table", "global-reset-preferences", "menu-reset-filters"):
        return ""
    q=(search_query or "").strip().replace("'", "\\'")
    if not q:
        return ""
    return " || ".join([f"{{{col}}} contains '{q}'" for col in TABLE_COLS])


@app.callback(Output("dl_data", "data"),
              Input("btn_download", "n_clicks"),
              State("f_dept", "value"), State("f_type", "value"), State("f_gender", "value"),
              State("f_date", "start_date"), State("f_date", "end_date"), prevent_initial_call=True)
def download(n, depts, types, genders, start, end):
    d = filter_df(depts, types, genders, start, end)[TABLE_COLS]
    return dcc.send_data_frame(d.to_csv, "hospital_filtered_data.csv", index=False)


@app.callback(Output("global-report-download","data"), Output("global-action-status","children"),
              Input("global-generate-report","n_clicks"),
              State("f_dept","value"),State("f_type","value"),State("f_gender","value"),
              State("f_date","start_date"),State("f_date","end_date"),prevent_initial_call=True)
def generate_documented_report(n, depts, types, genders, start, end):
    data=filter_df(depts,types,genders,start,end)
    if data.empty:
        return no_update,"No records match the current filters; report was not generated."
    total=len(data)
    avg_wait=float(data["Wait_Time_Min"].mean())
    avg_cons=float(data["Consultation_Time_Min"].mean())
    avg_sat=float(data["Patient_Satisfaction"].mean())
    avg_cost=float(data["Service_Cost_ETB"].mean())
    by_dept=data.groupby("Department").agg(Visits=("Department","size"),Average_Wait_Min=("Wait_Time_Min","mean"),Average_Satisfaction=("Patient_Satisfaction","mean"),Average_Cost_ETB=("Service_Cost_ETB","mean")).round(2).reset_index()
    table=by_dept.to_html(index=False,border=1)
    html_report=f"""<!doctype html><html><head><meta charset='utf-8'><title>Hospital Service Performance Report</title><style>body{{font-family:Arial,sans-serif;margin:36px;color:#18324f}}h1,h2{{color:#06458f}}table{{border-collapse:collapse;width:100%}}th,td{{padding:8px;text-align:left;border:1px solid #ccd6e0}}th{{background:#eaf2fb}}.metric{{display:inline-block;margin:8px 18px 8px 0;padding:12px;background:#f2f7fc;border-radius:6px}}</style></head><body><h1>Hospital Service Performance Dashboard</h1><h2>Documented Performance Report</h2><p><b>Reporting period:</b> {start or 'All dates'} to {end or 'All dates'}</p><p><b>Generated:</b> {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}</p><p><b>Applied departments:</b> {', '.join(depts or []) or 'All'} | <b>Visit types:</b> {', '.join(types or []) or 'All'} | <b>Gender:</b> {', '.join(genders or []) or 'All'}</p><div class='metric'><b>Total visits</b><br>{total:,}</div><div class='metric'><b>Average wait</b><br>{avg_wait:.2f} min</div><div class='metric'><b>Average consultation</b><br>{avg_cons:.2f} min</div><div class='metric'><b>Average satisfaction</b><br>{avg_sat:.2f}</div><div class='metric'><b>Average service cost</b><br>{avg_cost:,.2f} ETB</div><h2>Department performance</h2>{table}<h2>Interpretation and limitations</h2><p>This report summarizes the records selected by the dashboard filters. Department averages are descriptive summaries and should be interpreted in the context of the available dataset, its completeness, and the measurement definitions.</p><p><b>Data scope:</b> {total} visit records were included. This report is generated from the currently loaded dataset and is not an independently audited clinical or financial report.</p></body></html>"""
    return dcc.send_string(html_report,"hospital_service_performance_report.html"),f"Report generated for {total:,} visit records. Open the downloaded HTML file in a browser or print it to PDF."


def findings(d, target):
    w, s = group_ci(d, "Wait_Time_Min"), group_ci(d, "Patient_Satisfaction")
    ow = d["Wait_Time_Min"].mean()
    items = []
    if len(w) > 1:
        hw, ls, hs = w.loc[w["mean"].idxmax()], s.loc[s["mean"].idxmin()], s.loc[s["mean"].idxmax()]
        items.append(f"Finding 1 - {hw.Department} has the longest average wait ({hw['mean']:.1f} min vs {ow:.1f} min overall).")
        ov = (ls["mean"] + ls["ci"]) >= (hs["mean"] - hs["ci"])
        items.append(f"Finding 2 - {ls.Department} has the lowest average satisfaction ({ls['mean']:.2f}), {hs.Department} the highest "
                     f"({hs['mean']:.2f}). " + ("The 95% intervals overlap, so this gap is not clearly different from chance."
                                                if ov else "The 95% intervals do not overlap."))
    else:
        items += [f"Finding 1 - {w.Department.iloc[0]}: average wait {ow:.1f} min.",
                  f"Finding 2 - average satisfaction {d['Patient_Satisfaction'].mean():.2f} of 5."]
    r = d["Wait_Time_Min"].corr(d["Patient_Satisfaction"])
    r_txt = "not defined (too few visits)" if pd.isna(r) else f"{r:.2f}"
    items.append(f"Finding 3 - waiting time and satisfaction: r = {r_txt} (close to 0 means weak, close to -1 or 1 means strong); "
                 f"{(d['Wait_Time_Min'] > target).mean() * 100:.0f}% of visits exceed the {target}-minute target.")
    per = round(len(d) / max(len(w), 1))
    return html.Div([html.Ul([html.Li(t) for t in items], style={"lineHeight": "1.7"}),
                     html.P(f"Recommendation - review patient flow and service experience in the lowest-rated department, monitor it "
                            f"monthly, and collect more visits (about {per} per department now) before drawing firm conclusions.",
                            style={"fontWeight": "700"}),
                     html.P("Limits - small sample, satisfaction is an ordinal rating, correlation is not causation.",
                            style={"color": MUTED, "marginBottom": "0"})])


@app.callback([Output(i, p) for i, p in OUT_IDS],
              Input("f_dept", "value"), Input("f_type", "value"), Input("f_gender", "value"),
              Input("f_date", "start_date"), Input("f_date", "end_date"), Input("p_wait", "value"),
              Input("global-refresh", "n_clicks"))
def update(depts, types, genders, start, end, target, refresh_clicks):
    d = filter_df(depts, types, genders, start, end)
    if d.empty:
        return (["0", "-", "-", "-", "-", f"Showing 0 of {TOTAL} visits", html.P("No data for these filters.")]
                + [empty_fig(t) for _, t in FIGS] + [html.P("No data."), html.P("No data."), "0 records", []])
    kp = [f"{len(d)}", f"{d['Wait_Time_Min'].mean():.1f}", f"{(d['Wait_Time_Min'] > target).mean() * 100:.0f}%",
          f"{d['Patient_Satisfaction'].mean():.2f}", f"{d['Service_Cost_ETB'].mean():,.0f}"]
    note = f"Showing {len(d)} of {TOTAL} visits."
    F, titles = {}, dict(FIGS)
    cm = dict(color_discrete_map=DEPT_COLORS)

    # MAIN VISUAL (replaces the map): one bubble per department
    g = d.groupby("Department").agg(wait=("Wait_Time_Min", "mean"), sat=("Patient_Satisfaction", "mean"),
                                    visits=("Visit_ID", "count")).reset_index()
    F["g_bubble"] = px.scatter(g, x="wait", y="sat", size="visits", color="Department", text="Department", size_max=60, **cm)
    F["g_bubble"].update_traces(textposition="top center", textfont=dict(color=TEXT))
    F["g_bubble"].add_vline(x=target, line_dash="dash", line_color=TARGET, annotation_text=f"target {target} min")
    F["g_bubble"].update_xaxes(title="Average waiting time (minutes)", range=[max(0, g["wait"].min() - 12), max(g["wait"].max(), target) + 12])
    F["g_bubble"].update_yaxes(title="Average satisfaction (1-5)", range=[1, 5])

    # RANKED LIST (like the country list): comparison -> bar chart
    v = d["Department"].value_counts().sort_values().reset_index(); v.columns = ["Department", "Visits"]
    F["g_visits"] = px.bar(v, x="Visits", y="Department", orientation="h", color="Department", text="Visits", **cm)
    F["g_visits"].update_xaxes(title="Number of visits"); F["g_visits"].update_yaxes(title="")

    t = d.groupby("Month").size().reset_index(name="Visits")           # trend -> line
    F["g_trend"] = px.line(t, x="Month", y="Visits", markers=True, color_discrete_sequence=[NEUTRAL])
    F["g_trend"].update_xaxes(title="Month (last month is partial)" if LAST_MONTH_PARTIAL else "Month")
    F["g_trend"].update_yaxes(title="Visits", rangemode="tozero")
    titles["g_trend"] = "Visits per month (trend)"

    sd = d["Patient_Satisfaction"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0).reset_index()
    sd.columns = ["Rating", "Patients"]                                  # distribution
    F["g_satdist"] = px.bar(sd, x="Rating", y="Patients", text="Patients", color_discrete_sequence=[NEUTRAL])
    F["g_satdist"].update_xaxes(title="Rating (1 = lowest, 5 = highest)", dtick=1); F["g_satdist"].update_yaxes(title="Patients")

    vt = d["Visit_Type"].value_counts().reset_index(); vt.columns = ["Visit_Type", "Visits"]   # composition
    F["g_type"] = px.pie(vt, names="Visit_Type", values="Visits", hole=0.55, color_discrete_sequence=["#374151", "#cbd5e1"])
    F["g_type"].update_traces(textinfo="label+percent")

    w = group_ci(d, "Wait_Time_Min")
    F["g_wait"] = px.bar(w, x="Department", y="mean", error_y="ci", color="Department", text=w["mean"].round(1), **cm)
    F["g_wait"].add_hline(y=target, line_dash="dash", line_color=TARGET, annotation_text=f"target {target} min")
    F["g_wait"].update_yaxes(title="Minutes"); F["g_wait"].update_xaxes(title="", tickangle=45)
    titles["g_wait"] = f"Average waiting time (min), with 95% CI; target = {target}"
    s = group_ci(d, "Patient_Satisfaction")
    F["g_satdept"] = px.bar(s, x="Department", y="mean", error_y="ci", color="Department", text=s["mean"].round(2), **cm)
    F["g_satdept"].update_yaxes(title="Rating (1-5)", range=[0, 5]); F["g_satdept"].update_xaxes(title="", tickangle=45)
    titles["g_satdept"] = "Average satisfaction (1-5), with 95% CI"
    for k in ("g_wait", "g_satdept"):
        F[k].update_traces(error_y_color=TEXT)

    k = int(round((d["Patient_Satisfaction"] <= 2).mean() * 100)); idx = np.arange(100)   # frequency framing
    F["g_icon"] = go.Figure()
    for flag, name, color, sym in [(True, "Rated 1-2 (dissatisfied)", TARGET, "diamond"), (False, "Rated 3-5", "#cbd5e1", "circle")]:
        m = (idx < k) if flag else (idx >= k)
        F["g_icon"].add_trace(go.Scatter(x=idx[m] % 10, y=9 - idx[m] // 10, mode="markers", name=name,
                                         marker=dict(size=16, color=color, symbol=sym)))
    F["g_icon"].update_xaxes(visible=False); F["g_icon"].update_yaxes(visible=False)
    titles["g_icon"] = f"{k} out of 100 patients rated their visit 1 or 2"

    F["g_scatter"] = px.scatter(d, x="Wait_Time_Min", y="Sat_jitter", color="Department", symbol="Department", size="Service_Cost_ETB",
                                size_max=14, opacity=0.65, hover_data={"Sat_jitter": False, "Patient_Satisfaction": True}, **cm)
    F["g_scatter"].update_xaxes(title="Waiting time (minutes)")
    F["g_scatter"].update_yaxes(title="Satisfaction (1-5, jittered)", tickvals=[1, 2, 3, 4, 5])
    titles["g_scatter"] = "Waiting time vs satisfaction (size = cost)"

    names = {"Age": "Age", "Wait_Time_Min": "Wait", "Consultation_Time_Min": "Consult", "Service_Cost_ETB": "Cost", "Patient_Satisfaction": "Satisfaction"}
    F["g_corr"] = px.imshow(d[list(names)].rename(columns=names).corr(), text_auto=".2f", color_continuous_scale="PuOr", zmin=-1, zmax=1)
    F["g_corr"].update_layout(coloraxis_colorbar=dict(title="r"))

    F["g_box"] = px.box(d, x="Department", y="Wait_Time_Min", color="Department", points="all", **cm)
    F["g_box"].update_yaxes(title="Waiting time (minutes)"); F["g_box"].update_xaxes(title="")

    F["g_hist"] = px.histogram(d, x="Wait_Time_Min", nbins=12, color_discrete_sequence=[NEUTRAL])
    F["g_hist"].add_vline(x=target, line_dash="dash", line_color=TARGET, annotation_text=f"target {target} min")
    F["g_hist"].update_xaxes(title="Waiting time (minutes)"); F["g_hist"].update_yaxes(title="Visits")

    hm = d.pivot_table(index="Department", columns="Month", values="Patient_Satisfaction", aggfunc="mean")
    F["g_heat"] = px.imshow(hm, text_auto=".1f", color_continuous_scale="Viridis", zmin=1, zmax=5, aspect="auto")
    F["g_heat"].update_layout(coloraxis_colorbar=dict(title="Avg")); F["g_heat"].update_xaxes(title="Month (YYYY-MM)")

    # COLOUR-BLIND-SAFE CHART: 100% stacked bar of ratings by department.
    # ColorBrewer 5-class PuOr diverging scale (safe for all common colour-vision deficiencies):
    # orange = low, light = middle, purple = high. Segments are also in fixed order (1 -> 5)
    # and carry printed % labels, so the reading never depends on colour alone.
    RATING_COLORS = {1: "#e66101", 2: "#fdb863", 3: "#f7f7f7", 4: "#b2abd2", 5: "#5e3c99"}
    RATING_NAMES = {1: "1 (lowest)", 2: "2", 3: "3", 4: "4", 5: "5 (highest)"}
    ct = pd.crosstab(d["Department"], d["Patient_Satisfaction"]).reindex(columns=[1, 2, 3, 4, 5], fill_value=0)
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    pct = pct.loc[(pct[4] + pct[5]).sort_values().index]            # most satisfied department at the top
    F["g_satstack"] = go.Figure()
    for r in [1, 2, 3, 4, 5]:
        F["g_satstack"].add_trace(go.Bar(
            y=pct.index, x=pct[r], orientation="h", name=RATING_NAMES[r],
            marker=dict(color=RATING_COLORS[r], line=dict(color="#374151", width=0.8)),
            text=[f"{v:.0f}%" if v >= 5 else "" for v in pct[r]], textposition="inside", insidetextanchor="middle",
            textfont=dict(color="#ffffff" if r == 5 else "#111827", size=12),
            customdata=ct.loc[pct.index, r], hovertemplate="%{y}<br>Rating " + str(r) + ": %{x:.1f}% (%{customdata} visits)<extra></extra>"))
    F["g_satstack"].update_layout(barmode="stack")
    F["g_satstack"].update_xaxes(title="Share of visits in the department (%)", range=[0, 100], ticksuffix="%")
    F["g_satstack"].update_yaxes(title="")

    figs = [style_fig(F[i], titles[i], legend=(i in ("g_icon", "g_satstack"))) for i, _ in FIGS]
    return (kp + [note, findings(d, target)] + figs + list(summary_tables(d))
            + [f"{len(d)} of {TOTAL} records", table_records(d)])


# ---------------------------------------------------------------------
# GLOBAL DASHBOARD SEARCH
# Searches page destinations, chart/report/filter/settings topics, dataset
# column names and every value in the loaded dataset. Empty searches show
# useful starting suggestions rather than returning a blank panel.
# ---------------------------------------------------------------------
@app.callback(
    Output("global-search-results", "children"),
    Output("global-search-results", "style"),
    Input("global-search-button", "n_clicks"),
    Input("global-search", "n_submit"),
    State("global-search", "value"),
    prevent_initial_call=True,
)
def global_dashboard_search(search_clicks, enter_count, query):
    from dash import html
    import re

    panel_style = {
        "display": "block", "position": "fixed", "left": "72px", "top": "153px",
        "zIndex": 1789, "width": "min(620px, calc(100vw - 100px))",
        "maxHeight": "65vh", "overflowY": "auto", "padding": "16px",
        "background": "#ffffff", "border": "1px solid #cbd8e8",
        "borderRadius": "12px", "boxShadow": "0 8px 28px rgba(15,45,80,.22)",
        "color": "#142b49"
    }
    link_style = {"display": "block", "padding": "9px 11px", "marginTop": "6px",
                  "borderRadius": "8px", "background": "#f1f6fc", "color": "#06458f",
                  "fontWeight": "700", "textDecoration": "none"}

    # Searchable dashboard guide: each result opens the exact page where users
    # can continue exploring the relevant content.
    guide = [
        ("Overview", "/overview", "home summary KPI total visits departments average waiting time satisfaction",
         "Open the overview and key performance indicators."),
        ("Dashboard and charts", "/dashboard", "dashboard chart graph plotly visualization visits department month trend waiting time histogram scatter box heatmap satisfaction ratings",
         "Explore charts, trends, comparisons and visual analysis."),
        ("Findings and recommendations", "/findings", "findings insight result recommendation report performance key finding analysis decision support",
         "Read generated findings, evidence and recommendations."),
        ("Dataset and patient records", "/dataset", "dataset data table patient record visit id date age gender type department wait consultation cost service satisfaction filter sort download csv excel",
         "Inspect, filter, search and download the underlying visit records."),
        ("About and help", "/about", "about help guide instructions definitions methodology limitations documentation",
         "Find dashboard guidance, definitions and methodology."),
    ]
    topic_guide = [
        ("Waiting time", "/dashboard", "waiting wait time delay minutes queue", "Charts and comparisons for waiting time."),
        ("Patient satisfaction", "/dashboard", "satisfaction rating feedback patient experience", "Satisfaction charts and rating analysis."),
        ("Departments", "/dashboard", "department ward maternity surgery emergency pediatrics outpatient", "Department performance and visit comparisons."),
        ("Service cost and currency", "/overview", "cost service price etb usd currency convert amount", "Open overview for service-cost indicators and currency tools."),
        ("Reports and findings", "/findings", "report export pdf findings insights recommendation", "Open findings and report-related content."),
        ("Filters and records", "/dataset", "filter date gender visit type department records patient", "Open the dataset page to filter and inspect records."),
        ("Language and appearance settings", "/overview", "language amharic arabic tigrinya oromo theme dark light brightness accessibility font", "Open dashboard settings to change language, theme and accessibility."),
    ]

    q = (query or "").strip()
    if not q:
        children = [
            html.Div("Search the whole dashboard", style={"fontSize":"17px","fontWeight":"800","marginBottom":"5px"}),
            html.Div("Try a topic below, or search for a word such as waiting time, satisfaction, department, cost, report, language or a patient/visit value.",
                     style={"fontSize":"13px","color":"#52657c","lineHeight":"1.5","marginBottom":"10px"}),
            html.Div("Suggested destinations", style={"fontWeight":"800","marginTop":"8px"}),
        ]
        for title, href, keywords, desc in guide:
            children.append(html.A([html.Div(title), html.Div(desc, style={"fontWeight":"400","fontSize":"12px","color":"#52657c"})], href=href, style=link_style))
        children.append(html.Div("Popular topics", style={"fontWeight":"800","marginTop":"12px"}))
        for title, href, keywords, desc in topic_guide:
            children.append(html.A(title + "  →", href=href, style={**link_style, "display":"inline-block", "marginRight":"6px"}))
        return children, panel_style

    q_low = q.casefold()
    tokens = [t for t in re.findall(r"[\w-]+", q_low) if len(t) > 1]
    matched = []
    for item in guide + topic_guide:
        title, href, keywords, desc = item
        haystack = (title + " " + keywords + " " + desc).casefold()
        score = (4 if q_low in title.casefold() else 0) + (3 if q_low in haystack else 0)
        score += sum(1 for token in tokens if token in haystack)
        if score:
            matched.append((score, title, href, desc))
    matched.sort(key=lambda x: (-x[0], x[1]))

    children = [
        html.Div([html.Strong("Search results for: "), html.Span(q)], style={"fontSize":"16px","marginBottom":"8px"}),
    ]
    if matched:
        children.append(html.Div("Dashboard destinations and suggested actions", style={"fontWeight":"800","marginTop":"8px"}))
        seen = set()
        for score, title, href, desc in matched:
            if (title, href) in seen:
                continue
            seen.add((title, href))
            children.append(html.A([html.Div(title + "  →"), html.Div(desc, style={"fontWeight":"400","fontSize":"12px","color":"#52657c"})], href=href, style=link_style))

    # Search across every loaded dataset column, not just the columns currently
    # visible in the table. Do not expose a long list of patient details here.
    try:
        text_frame = df.astype("string").fillna("")
        row_mask = text_frame.apply(lambda col: col.str.contains(re.escape(q), case=False, na=False, regex=True)).any(axis=1)
        hit_count = int(row_mask.sum())
        children.append(html.Div(f"Dataset matches: {hit_count} record(s) across all {len(df.columns)} data columns.",
                                 style={"fontWeight":"700","marginTop":"12px"}))
        if hit_count:
            children.append(html.A("Open matching records in Dataset  →", href="/dataset", style=link_style))
            sample_cols = [c for c in ["Visit_ID", "Visit_Date", "Department", "Visit_Type"] if c in df.columns]
            sample = df.loc[row_mask, sample_cols].head(5)
            for _, row in sample.iterrows():
                children.append(html.Div(" · ".join(str(row[c]) for c in sample_cols),
                                         style={"fontSize":"12px","padding":"5px 8px","borderBottom":"1px solid #e5edf5"}))
        else:
            children.append(html.Div("No matching dataset values. Try a dashboard topic above, or use a shorter keyword.",
                                     style={"fontSize":"13px","color":"#52657c","marginTop":"5px"}))
    except Exception as exc:
        children.append(html.Div("Dashboard topic results are available, but dataset search could not complete.",
                                 style={"fontSize":"13px","color":"#9a3412"}))

    if not matched and not any(t in " ".join(str(c).casefold() for c in df.columns) for t in tokens):
        children.append(html.Div("No exact dashboard topic matched. Try one of the suggested destinations below.",
                                 style={"marginTop":"10px","fontSize":"13px","color":"#52657c"}))
        for title, href, keywords, desc in guide:
            children.append(html.A(title + "  →", href=href, style=link_style))

    return children, panel_style


# Currency calculation sanity checks (same logic used by the Dash callback).
assert round(6000 * 162.039366, 2) == 972236.20
assert round(6000 / 162.039366, 2) == 37.03

# Render / Gunicorn entry point. The original Dash application and callbacks are retained.
server = app.server

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT", "10000")))
