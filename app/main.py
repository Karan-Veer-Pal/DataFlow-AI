import io
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import Column, LargeBinary, String, Text, create_engine, select
from sqlalchemy.orm import Session, declarative_base

from . import ai, data, modules as M, report

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024

url = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'dataflow.db'}")
url = url.replace("postgres://", "postgresql://", 1).replace("postgresql://", "postgresql+psycopg://", 1)
db = create_engine(url, pool_pre_ping=True)
Base = declarative_base()


class Project(Base):
    __tablename__ = "projects"
    id = Column(String(32), primary_key=True)
    owner = Column(String(64), index=True, nullable=False)
    name = Column(String(200), nullable=False)
    filename = Column(String(200), nullable=False)
    updated = Column(String(32), nullable=False)
    raw = Column(LargeBinary, nullable=False)  # original upload, never changed
    state = Column(Text, nullable=False)       # operations, settings, history


Base.metadata.create_all(db)
app = FastAPI(title="DataFlow AI")


@app.exception_handler(ValueError)
def bad_value(_: Request, exc: ValueError):
    return JSONResponse({"detail": str(exc)[:300]}, status_code=400)


def owner(x_workspace: str = Header(default="")):
    """Each browser holds a random private workspace key; projects are visible only with it."""
    if not 16 <= len(x_workspace) <= 64 or not x_workspace.replace("-", "").isalnum():
        raise HTTPException(401, "Missing workspace key.")
    return x_workspace


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def get(s, pid, who):
    p = s.get(Project, pid)
    if not p or p.owner != who:
        raise HTTPException(404, "Project not found.")
    return p


def current(p):
    state = json.loads(p.state)
    raw = data.load(p.filename, p.raw)
    return raw, data.replay(raw, state["ops"], state.get("aux", {})), state


def save(s, p, state, action):
    state["history"] = (state.get("history", []) + [{"time": now(), "action": action}])[-200:]
    p.state, p.updated = json.dumps(state), now()
    s.commit()


def context(s, p, state, df, filters=None):
    """Settings plus information from the user's other datasets."""
    others, refs = {}, {}
    for o in s.scalars(select(Project).where(Project.owner == p.owner, Project.id != p.id)):
        try:
            odf = current(o)[1]
        except ValueError:
            continue
        others[o.name] = list(odf.columns)
        refs[o.name] = {c: set(odf[c].dropna().astype(str)) for c in odf.columns if c in df.columns}
    return {**state.get("settings", {}), "_others": others, "_refs": refs, "_filters": filters or {}}


def create(who, name, filename, raw):
    df = data.load(filename, raw)
    with Session(db) as s:
        if len(list(s.scalars(select(Project.id).where(Project.owner == who)))) >= 20:
            raise ValueError("Limit of 20 projects reached. Delete one first.")
        p = Project(id=uuid.uuid4().hex, owner=who, name=name[:200], filename=filename[-200:], raw=raw, state="", updated=now())
        s.add(p)
        save(s, p, {"ops": [], "aux": {}, "settings": {}, "runs": {}}, f"Uploaded {filename} ({len(df)} rows)")
        return {"id": p.id}


@app.get("/api/config")
def config():
    return {"ai": ai.available(), "modules": [n for n, _ in M.MODULES],
            "samples": sorted(f.name for f in (ROOT / "samples").glob("*.*")), "max_mb": MAX_BYTES // 1048576}


@app.post("/api/upload")
def upload(file: UploadFile = File(...), who: str = Depends(owner)):
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_BYTES // 1048576} MB.")
    name = Path(file.filename or "data.csv").name
    return create(who, Path(name).stem, name, raw)


@app.post("/api/sample/{filename}")
def sample(filename: str, who: str = Depends(owner)):
    path = ROOT / "samples" / Path(filename).name
    if not path.is_file():
        raise HTTPException(404, "Sample not found.")
    return create(who, path.stem, path.name, path.read_bytes())


@app.get("/api/projects")
def projects(who: str = Depends(owner)):
    with Session(db) as s:
        out, activity = [], []
        for p in s.scalars(select(Project).where(Project.owner == who).order_by(Project.updated.desc())):
            history = json.loads(p.state)["history"]
            out.append({"id": p.id, "name": p.name, "file": p.filename, "updated": p.updated})
            activity += [{**h, "project": p.name} for h in history[-5:]]
        return {"projects": out, "activity": sorted(activity, key=lambda a: a["time"], reverse=True)[:10]}


@app.get("/api/projects/{pid}")
def project(pid: str, who: str = Depends(owner)):
    with Session(db) as s:
        p = get(s, pid, who)
        raw, df, state = current(p)
        return {"id": p.id, "name": p.name, "file": p.filename, "size": len(p.raw),
                "raw_shape": list(raw.shape), "shape": list(df.shape),
                "columns": [{"name": c, "type": t} for c, t in data.types(df).items()],
                "filters": {c: sorted(df[c].dropna().astype(str).unique())[:100]
                            for c, t in data.types(df).items() if t == "categorical"},
                "ops": state["ops"], "settings": state["settings"], "history": state["history"][::-1],
                "runs": state.get("runs", {})}


@app.patch("/api/projects/{pid}")
def update(pid: str, body: dict, who: str = Depends(owner)):
    with Session(db) as s:
        p = get(s, pid, who)
        state = json.loads(p.state)
        if body.get("name"):
            p.name = str(body["name"])[:200]
        settings = body.get("settings", {})
        if not isinstance(settings, dict) or len(json.dumps(settings)) > 100_000:
            raise ValueError("Settings are invalid or too large.")
        state["settings"].update({k: v for k, v in settings.items() if k in ("context", "dictionary", "rules", "kpis", "tests")})
        save(s, p, state, "Updated " + (", ".join(settings) or "project name"))
        return {"ok": True}


@app.delete("/api/projects/{pid}")
def delete(pid: str, who: str = Depends(owner)):
    with Session(db) as s:
        s.delete(get(s, pid, who))
        s.commit()
        return {"ok": True}


@app.get("/api/projects/{pid}/module/{n}")
def run_module(pid: str, n: int, filters: str = "", who: str = Depends(owner)):
    if not 1 <= n <= 14:
        raise HTTPException(404, "Unknown module.")
    with Session(db) as s:
        p = get(s, pid, who)
        raw, df, state = current(p)
        name, fn = M.MODULES[n - 1]
        if fn:
            blocks = fn(df, context(s, p, state, df, json.loads(filters) if filters else None))
        elif n == 2:
            blocks = [M.cards([("File", p.filename, ""), ("Size", f"{len(p.raw) / 1024:,.1f} KB", ""),
                               ("Rows", f"{len(raw):,}", "original"), ("Columns", len(raw.columns), "original")]),
                      M.table("Preview of original data", raw, 20)]
        elif n in (6, 7):
            blocks = [M.cards([("Original", f"{raw.shape[0]:,} x {raw.shape[1]}", "rows x columns"),
                               ("Current", f"{df.shape[0]:,} x {df.shape[1]}", "rows x columns"),
                               ("Quality before", M.quality_report(raw)[0], ""), ("Quality now", M.quality_report(df)[0], "")]),
                      M.table("Before (original)", raw, 8), M.table("After (current)", df, 8)]
        else:
            blocks = [M.text("Final report", "Download the complete report as PDF or DOCX using the buttons above. It runs all modules on the current data.")]
        if state["runs"].get(str(n)) is None:
            state["runs"][str(n)] = now()
            save(s, p, state, f"Ran module {n:02d} {name}")
        return {"blocks": blocks}


@app.post("/api/projects/{pid}/preview")
def preview(pid: str, op: dict, who: str = Depends(owner)):
    with Session(db) as s:
        _, df, state = current(get(s, pid, who))
        after = data.apply_op(df, op, state.get("aux", {}))
        return {"blocks": [M.cards([("Rows", f"{len(df):,} → {len(after):,}", ""), ("Columns", f"{df.shape[1]} → {after.shape[1]}", ""),
                                    ("Missing cells", f"{int(df.isna().sum().sum())} → {int(after.isna().sum().sum())}", "")]),
                           M.table("Before", df, 8), M.table("After (not yet saved)", after, 8)]}


@app.post("/api/projects/{pid}/ops")
def add_op(pid: str, op: dict, who: str = Depends(owner)):
    with Session(db) as s:
        p = get(s, pid, who)
        _, df, state = current(p)
        if len(state["ops"]) >= 50:
            raise ValueError("Limit of 50 operations reached.")
        if op.get("type") == "join":
            other = get(s, str(op.get("params", {}).get("name", "")), who)
            state["aux"][other.id] = current(other)[1].to_json(orient="split", date_format="iso", index=False)
            op["params"]["dataset"] = other.id
        data.apply_op(df, op, state["aux"])  # fail before saving
        state["ops"].append({"type": op["type"], "params": op.get("params", {}), "time": now()})
        state["runs"] = {}
        save(s, p, state, f"Applied {op['type']}")
        return {"ok": True}


@app.delete("/api/projects/{pid}/ops")
def undo(pid: str, all: bool = False, who: str = Depends(owner)):
    with Session(db) as s:
        p = get(s, pid, who)
        state = json.loads(p.state)
        state["ops"] = [] if all else state["ops"][:-1]
        state["runs"] = {}
        save(s, p, state, "Reset to original" if all else "Undid last operation")
        return {"ok": True}


def sections(s, p):
    raw, df, state = current(p)
    cfg = context(s, p, state, df)
    ops = state["ops"]
    op_rows = lambda kinds: [(i, o["type"], json.dumps({k: v for k, v in o["params"].items() if k != "dataset"}), o["time"])
                             for i, o in enumerate(ops, 1) if (o["type"] in kinds)]
    cleaning = {"drop_duplicates", "trim", "standardize_text", "fill_missing", "convert_type", "fix_dates",
                "merge_categories", "outliers", "drop_columns", "filter_rows"}
    transforms = {o["type"] for o in ops} - cleaning
    heads = ["#", "Operation", "Parameters", "Time (UTC)"]
    found = M.findings(df, cfg)
    kp = M.kpi_list(df, cfg)
    score = M.quality_report(df)[0]
    summary = [f"This report analyses '{p.name}' ({len(df):,} records, {len(df.columns)} columns). Current data quality score: {score}/100."]
    summary += [f"{k['name']}: {M.fmt(k['value'])}." for k in kp[:4]] + [f[0] for f in found[:3]]
    fn = lambda n: M.MODULES[n - 1][1](df, cfg)
    ins = fn(13)
    return [
        ("Executive summary", [M.text("", summary)]),
        ("Business understanding", fn(1)),
        ("Dataset description", [M.text("", f"Source file {p.filename}. Original size {raw.shape[0]:,} x {raw.shape[1]}; analysed size {df.shape[0]:,} x {df.shape[1]}.")] + fn(3)[:3]),
        ("Data dictionary", fn(4)),
        ("Data quality assessment", [b for b in fn(5)]),
        ("Cleaning operations", [M.rows("", op_rows(cleaning), heads) if op_rows(cleaning) else M.text("", "No cleaning operations were applied.")]),
        ("Transformation operations", [M.rows("", op_rows(transforms), heads) if op_rows(transforms) else M.text("", "No transformations were applied.")]),
        ("Validation results", fn(8)),
        ("Exploratory data analysis", fn(9)),
        ("KPI analysis", fn(10)),
        ("Hypothesis testing", fn(11)),
        ("Dashboard visualisations", fn(12)),
        ("Observations, insights, implications and recommendations", ins),
        ("Limitations", [M.text("", ["Findings are based only on the supplied dataset.", "Associations do not establish causation.",
                                     "Automated type detection and outlier rules should be reviewed by a domain expert.",
                                     "Dates that are not year-first are read as day-month-year."])]),
        ("Conclusion", [M.text("", f"The analysis produced {len(kp)} KPIs and {len(found)} evidence-based findings. Act on recommendations only after confirming them against business knowledge and newer data.")]),
    ]


@app.get("/api/projects/{pid}/download/{kind}")
def download(pid: str, kind: str, who: str = Depends(owner)):
    with Session(db) as s:
        p = get(s, pid, who)
        _, df, state = current(p)
        safe = "".join(c for c in p.name if c.isalnum() or c in " _-")[:60] or "data"
        safe = safe.encode("ascii", "ignore").decode() or "data"

        def send(body, name):
            return Response(body, media_type="application/octet-stream",
                            headers={"Content-Disposition": f'attachment; filename="{name}"'})

        def neutral(d):  # stop spreadsheet formula injection
            return d.map(lambda v: "'" + v if isinstance(v, str) and v[:1] in "=+-@\t\r" else v)

        def xlsx(d):
            buf = io.BytesIO()
            neutral(d).to_excel(buf, index=False)
            return buf.getvalue()

        if kind == "original":
            return send(p.raw, safe + "_original" + Path(p.filename).suffix.lower())
        if kind == "csv":
            return send(neutral(df).to_csv(index=False), safe + "_processed.csv")
        if kind == "xlsx":
            return send(xlsx(df), safe + "_processed.xlsx")
        if kind.startswith("dictionary"):
            d = pd.DataFrame(M.dictionary_records(df, state["settings"]))
            return send(xlsx(d), safe + "_dictionary.xlsx") if kind.endswith("xlsx") else send(neutral(d).to_csv(index=False), safe + "_dictionary.csv")
        if kind in ("pdf", "docx"):
            build = report.pdf_report if kind == "pdf" else report.docx_report
            return send(build(f"{p.name}: Data Analytics Report", sections(s, p)), f"{safe}_report.{kind}")
        raise HTTPException(404, "Unknown download type.")


@app.post("/api/projects/{pid}/ai/{n}")
def explain(pid: str, n: int, body: dict, who: str = Depends(owner)):
    if body.get("consent") is not True:
        raise HTTPException(400, "Consent is required before data summaries are sent to the AI service.")
    blocks = run_module(pid, n, "", who)["blocks"]
    try:
        return {"text": ai.explain(M.MODULES[n - 1][0], blocks, str(body.get("question", "")))}
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))


@app.get("/")
def index():
    return FileResponse(ROOT / "app" / "static" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "app" / "static"), name="static")
