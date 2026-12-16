"""Builds docs/DataFlow_AI_Project_Report.docx (needs graphviz and the screenshots)."""
import subprocess
from pathlib import Path
from docx import Document
from docx.shared import Inches

HERE = Path(__file__).parent
doc = Document()
H = lambda t, n=1: doc.add_heading(t, n)
P = doc.add_paragraph


def L(*items):
    for i in items:
        doc.add_paragraph(i, style="List Bullet")


def T(head, rows):
    t = doc.add_table(rows=1, cols=len(head), style="Light Grid Accent 1")
    for c, v in zip(t.rows[0].cells, head):
        c.text = v
    for r in rows:
        for c, v in zip(t.add_row().cells, r):
            c.text = str(v)


def D(name, title, dot):
    out = HERE / f"{name}.png"
    subprocess.run(["dot", "-Tpng", "-Gdpi=150", "-o", str(out)], input=dot.encode(), check=True)
    H(title, 2)
    from PIL import Image
    w, h = Image.open(out).size
    doc.add_picture(str(out), width=Inches(min(6.0, 7.5 * w / h)))


doc.add_heading("DataFlow AI: End-to-End Intelligent Data Analytics Platform", 0)
P("MCA Integrated Software Engineering Project Report")
P("Student name: [fill in]    Register number: [fill in]    Guide: [fill in]    College: [fill in]")

H("1. Abstract")
P("DataFlow AI is a web platform that takes a raw dataset through fourteen stages of the data analytics lifecycle, from business understanding to a downloadable report. All calculations, cleaning, statistical tests and charts are produced by deterministic Python libraries. An optional external AI service explains computed results. The original file is preserved and every change is recorded and reversible.")
H("2. Problem statement")
P("Analysing a raw dataset usually needs several tools and knowledge of Excel formulas, SQL or Python. Work is repeated for each dataset, steps are hard to trace, and results are easy to misread. A single guided platform can reduce this effort while keeping the calculations transparent.")
H("3. Objectives")
L("Accept CSV, XLSX, XLS and JSON datasets and profile them automatically.", "Provide fourteen analytics modules without requiring code.",
  "Preserve original data and keep a traceable, reversible history.", "Report only findings supported by the data.", "Export processed data and PDF/DOCX reports.")
H("4. Scope")
P("In scope: tabular data up to 10 MB, the fourteen modules, dashboards, reports, optional AI explanation and cloud deployment. Out of scope: user accounts and roles, streaming data, big-data processing, predictive model training and live database connectors.")
H("5. Feasibility study")
T(["Aspect", "Assessment"], [("Technical", "Uses mature open-source libraries; a working build passes its automated tests."),
  ("Economic", "Can run on free hosting and database tiers. The AI API is optional and billed by use."),
  ("Operational", "Needs only a browser. Guided buttons replace code."),
  ("Schedule", "Modular design lets each module be demonstrated and extended separately."),
  ("Legal and ethical", "Demo data is synthetic. AI use needs explicit consent. Personal data should not be uploaded.")])

H("6. Software Requirement Specification")
H("6.1 Users and environment", 2)
P("Users: students, researchers, analysts and business users. Client: a current browser. Server: Python 3.12 container. Database: PostgreSQL (hosted) or SQLite (development).")
H("6.2 Functional requirements", 2)
names = [("Business Understanding", "Suggest domain and questions; save problem, objectives, stakeholders and scope."),
 ("Data Acquisition", "Upload, validate, preview and download original files; load samples; several projects."),
 ("Data Understanding", "Show dimensions, column types, missing and unique values, statistics, candidate keys."),
 ("Data Dictionary", "Generate, edit and export column metadata."),
 ("Data Quality Assessment", "Detect issues; give score, counts, severity and suggestions."),
 ("Data Cleaning", "Automatic and manual cleaning with preview, undo and reset."),
 ("Data Transformation", "Formulas, date parts, split, merge, rename, encode, scale, aggregate, join."),
 ("Data Validation", "Built-in and custom type, range, date, mandatory, unique, rule and reference checks."),
 ("Exploratory Data Analysis", "Univariate, bivariate and multivariate statistics and charts."),
 ("KPI Development", "Compute only supported KPIs with formulas; allow custom KPIs."),
 ("Hypothesis Testing", "t-tests, ANOVA, chi-square, Pearson and Spearman with assumptions and effect size."),
 ("Dashboard", "KPI cards, charts, category and date filters."),
 ("Insights and Recommendations", "Observations, insights, implications and recommendations from computed results."),
 ("Final Report", "Generate PDF and DOCX; export CSV and Excel.")]
T(["ID", "Module", "Requirement"], [(f"FR-{i:02d}", a, b) for i, (a, b) in enumerate(names, 1)])
H("6.3 Non-functional requirements", 2)
T(["ID", "Quality", "Requirement"], [("NFR-1", "Security", "File type and size validation; no code execution from user input; secrets only in environment variables."),
 ("NFR-2", "Privacy", "Projects visible only with the workspace key; AI needs consent; data can be deleted."),
 ("NFR-3", "Reliability", "Clear errors; a failed operation changes nothing; AI failure does not affect results."),
 ("NFR-4", "Usability", "Responsive layout, light and dark themes, loading indicators."),
 ("NFR-5", "Performance", "Sample datasets process within a few seconds per module (target)."),
 ("NFR-6", "Maintainability", "Separate data, analytics, reporting, AI and API modules."),
 ("NFR-7", "Portability", "Container based; database chosen by one setting.")])

H("7. Design and diagrams")
D("usecase", "7.1 Use case diagram", 'digraph{rankdir=LR;node[shape=ellipse,fontname=Helvetica];U[shape=box,label="User"];AI[shape=box,label="AI service"];'
  'subgraph cluster{label="DataFlow AI";a[label="Upload dataset"];b[label="Profile and assess"];c[label="Clean and transform"];d[label="Validate"];e[label="Analyse and test"];f[label="View dashboard"];g[label="Download report"];h[label="Request explanation"];i[label="Manage projects"];}'
  'U->{a b c d e f g h i}[arrowhead=none];h->AI[style=dashed]}')
D("dfd0", "7.2 Data flow diagram, level 0", 'digraph{rankdir=LR;node[shape=box,fontname=Helvetica];U[label="User"];S[label="0\\nDataFlow AI",shape=circle];A[label="AI service"];U->S[label="dataset, choices"];S->U[label="results, reports"];S->A[label="summaries (consent)"];A->S[label="explanation"]}')
D("dfd1", "7.3 Data flow diagram, level 1", 'digraph{rankdir=LR;node[fontname=Helvetica,shape=circle];U[shape=box,label="User"];DB[shape=cylinder,label="D1 Projects"];p1[label="1\\nIngest"];p2[label="2\\nPrepare"];p3[label="3\\nAnalyse"];p4[label="4\\nReport"];'
  'U->p1[label="file"];p1->DB[label="original"];DB->p2[label="original + steps"];U->p2[label="operations"];p2->DB[label="step history"];p2->p3[label="current data"];p3->p4[label="results"];p3->U[label="charts, tables"];p4->U[label="PDF, DOCX"]}')
D("er", "7.4 ER diagram (logical)", 'digraph{rankdir=LR;node[shape=record,fontname=Helvetica];W[label="{WORKSPACE|key (PK)}"];P[label="{PROJECT|id (PK)\\lowner (workspace key)\\lname\\lfilename\\lupdated\\lraw\\lstate\\l}"];O[label="{OPERATION|type\\lparams\\ltime\\l}"];H[label="{HISTORY|action\\ltime\\l}"];S[label="{SETTINGS|context\\ldictionary\\lrules\\lkpis\\ltests\\l}"];W->P[label="1:N"];P->O[label="1:N"];P->H[label="1:N"];P->S[label="1:1"]}')
D("arch", "7.5 System architecture", 'digraph{node[shape=box,fontname=Helvetica];B[label="Browser\\nHTML, JavaScript, Plotly"];A[label="FastAPI REST API"];E[label="Analytics engine\\npandas, NumPy, SciPy"];R[label="Reports\\nReportLab, python-docx, Matplotlib"];D[label="PostgreSQL / SQLite",shape=cylinder];X[label="External AI API (optional)"];B->A[label="HTTPS"];A->E;A->R;A->D;A->X[label="summaries"]}')

H("8. Module descriptions")
for i, (a, b) in enumerate(names, 1):
    P(f"Module {i:02d}, {a}: {b}")
H("9. Database design")
P("One physical table, projects. Operations, history and settings are logical entities stored as JSON in the state column, which keeps deployment and deletion simple. The current dataset is not stored: it is rebuilt by replaying operations on the original, giving lineage and undo.")
T(["Column", "Type", "Notes"], [("id", "string(32)", "Primary key"), ("owner", "string(64)", "Indexed workspace key"), ("name", "string(200)", "Project name"),
  ("filename", "string(200)", "Uploaded file name"), ("updated", "string(32)", "UTC timestamp"), ("raw", "binary", "Original file, never modified"), ("state", "text (JSON)", "Operations, settings, history, joined copies")])
H("10. Implementation")
T(["File", "Responsibility"], [("app/data.py", "Loading, type detection, safe expression parser, operations"), ("app/modules.py", "The analytics modules and KPI, test and insight logic"),
  ("app/report.py", "PDF and DOCX generation"), ("app/ai.py", "Optional AI explanation"), ("app/main.py", "API, storage, access checks, downloads"), ("app/static/index.html", "User interface")])

H("11. Testing strategy")
P("Automated API-level tests run every module on both sample datasets, every download and every transformation type. Selected results are compared with independent calculations. Security checks cover invalid files, size limit, cross-workspace access, expression sandboxing and AI consent. The interface was checked in a headless Chromium browser at desktop and phone widths.")
H("11.1 Test cases", 2)
T(["ID", "Test case", "Expected result", "Status"], [(f"TC-{i:02d}", a, b, "Pass") for i, (a, b) in enumerate([
 ("Run modules 1-14 on retail and HR samples", "Each returns results"), ("Download original, CSV, Excel, dictionary, PDF, DOCX", "Non-empty files"),
 ("Auto-clean retail data, then reset", "600 rows after duplicate removal; original unchanged; shape restored"), ("Run each transformation type", "Operation succeeds"),
 ("Join an aggregated dataset on Region", "New column added"), ("Malicious formula strings", "Rejected"), ("ANOVA statistic against SciPy", "Values match"),
 ("Revenue KPIs on retail vs HR data", "Present only for retail"), ("Custom range rule and dashboard filter", "Rule reported; filtered view returned"),
 ("Other workspace, bad files, oversize file", "404 / 400 / 413"), ("AI without consent or key", "400 / 503"), ("AI request with simulated service", "Reply shown; KPIs sent"),
 ("Upload XLSX and JSON", "Accepted")], 1)])
P("Not covered by testing: XLS upload, a live cloud deployment, the Docker build, PostgreSQL, a real AI service, load testing and other browsers.")

H("12. Results and screenshots")
P("The synthetic retail sample (612 rows including 12 planted duplicates) was analysed end to end. Screens are shown below.")
for f, caption in [("home.png", "Home page"), ("dash.png", "Dashboard on raw data (inconsistent region spellings are visible before cleaning)"), ("dark.png", "Data quality after cleaning, dark theme")]:
    if (HERE / f).exists():
        doc.add_picture(str(HERE / f), width=Inches(6))
        P(caption)
H("13. Security and reliability")
L("Uploads are limited by extension, size, rows and columns; XLSX archives are checked for excessive expanded size.", "Formulas use a restricted parser instead of eval.",
  "Exports neutralise spreadsheet formula injection.", "API keys stay on the server.", "Remaining gaps: no login, rate limiting, antivirus scan or application-level encryption.")
H("14. Limitations")
L("Rule-based type detection and suggestions need human review.", "AI is limited to on-demand explanation.", "Data is processed in memory, so large files are unsuitable.",
  "Statistical independence and study design cannot be verified automatically.", "The interface uses plain JavaScript rather than React.")
H("15. Future enhancements")
L("User accounts and sharing.", "AI-drafted dictionary, hypotheses and executive summary with review.", "Background processing for large files.", "Forecasting and predictive models.", "Database and cloud storage connectors.", "React front end and saved dashboard layouts.")
H("16. Conclusion")
P("The project delivers a working path from raw upload to report through fourteen modules, with reproducible calculations and reversible data preparation. Deployment to a public URL and testing with a live AI service are the remaining steps.")
doc.save(HERE / "DataFlow_AI_Project_Report.docx")
