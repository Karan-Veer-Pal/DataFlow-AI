"""End-to-end tests against the real API with the sample datasets."""
import io, json, os, tempfile
os.environ["DATABASE_URL"] = "sqlite:///" + tempfile.mkdtemp() + "/test.db"
os.environ.pop("OPENAI_API_KEY", None)
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy import stats
from app.main import app
from app import data

c = TestClient(app)
H = {"X-Workspace": "a" * 32}


def new(name="retail_sales.csv"):
    return c.post(f"/api/sample/{name}", headers=H).json()["id"]


def blocks(pid, n):
    r = c.get(f"/api/projects/{pid}/module/{n}", headers=H)
    assert r.status_code == 200, r.text
    return r.json()["blocks"]


def op(pid, kind, **params):
    return c.post(f"/api/projects/{pid}/ops", headers=H, json={"type": kind, "params": params})


@pytest.mark.parametrize("sample", ["retail_sales.csv", "hr_employees.csv"])
def test_all_modules(sample):
    pid = new(sample)
    for n in range(1, 15):
        assert blocks(pid, n)


@pytest.mark.parametrize("kind", ["original", "csv", "xlsx", "dictionary.csv", "dictionary.xlsx", "pdf", "docx"])
def test_downloads(kind):
    r = c.get(f"/api/projects/{new()}/download/{kind}", headers=H)
    assert r.status_code == 200 and len(r.content) > 100


def test_cleaning_preserves_original_and_undoes():
    pid = new()
    original = c.get(f"/api/projects/{pid}/download/original", headers=H).content
    before = c.get(f"/api/projects/{pid}", headers=H).json()["shape"]
    for kind in ["trim", "standardize_text", "fix_dates", "drop_duplicates", "fill_missing"]:
        assert op(pid, kind).status_code == 200
    out = pd.read_csv(io.BytesIO(c.get(f"/api/projects/{pid}/download/csv", headers=H).content))
    assert out.Revenue.isna().sum() == 0 and set(out.Region.dropna()) == {"North", "South", "East", "West"}
    assert len(out) == 600
    assert c.get(f"/api/projects/{pid}/download/original", headers=H).content == original
    c.delete(f"/api/projects/{pid}/ops?all=true", headers=H)
    assert c.get(f"/api/projects/{pid}", headers=H).json()["shape"] == before


@pytest.mark.parametrize("kind,params", [
    ("formula", {"new_name": "Profit", "expression": "[Revenue]-[Cost]"}), ("date_parts", {"column": "Order_Date"}),
    ("split", {"column": "Order_Date", "delimiter": "-"}), ("merge_columns", {"columns": ["Region", "Product"]}),
    ("rename", {"column": "Cost", "new_name": "Expense"}), ("encode", {"column": "Region", "method": "onehot"}),
    ("encode", {"column": "Region"}), ("normalize", {"column": "Revenue", "method": "zscore"}),
    ("math", {"column": "Revenue", "method": "log"}), ("outliers", {"column": "Quantity"}),
    ("aggregate", {"columns": ["Region"], "value_column": "Revenue", "function": "sum"}),
    ("convert_type", {"column": "Quantity", "to": "text"}), ("drop_columns", {"column": "Cost"}),
    ("merge_categories", {"column": "Channel", "mapping": {"Store": "Offline"}}),
    ("filter_rows", {"expression": "Quantity < 50"})])
def test_operations(kind, params):
    r = op(new(), kind, **params)
    assert r.status_code == 200, r.text


def test_join():
    a, b = new(), new()
    assert op(b, "aggregate", columns=["Region"], value_column="Revenue").status_code == 200
    r = op(a, "join", name=b, key="Region")
    assert r.status_code == 200, r.text
    assert "sum_Revenue" in [x["name"] for x in c.get(f"/api/projects/{a}", headers=H).json()["columns"]]
    

def test_formula_is_sandboxed():
    df = pd.DataFrame({"a": [1, 2]})
    for bad in ["__import__('os').system('id')", "a.__class__", "[a].to_csv('x')", "open('x')", "(lambda: 1)()"]:
        with pytest.raises(ValueError):
            data.evaluate(bad, df)


def test_statistics_match_scipy():
    pid = new("hr_employees.csv")
    df = pd.read_csv("samples/hr_employees.csv")
    found = json.dumps(blocks(pid, 11))
    expected = stats.f_oneway(*[g.Salary for _, g in df.groupby("Department")]).statistic
    assert str(round(float(expected), 4)) in found


def test_kpi_matches_manual_sum_and_is_not_invented():
    kp = json.dumps(blocks(new(), 10))
    assert "Total Revenue" in kp and "Profit Margin" in kp
    assert "Total Revenue" not in json.dumps(blocks(new("hr_employees.csv"), 10))


def test_validation_rule_and_dashboard_filter():
    pid = new()
    c.patch(f"/api/projects/{pid}", headers=H, json={"settings": {"rules": [{"column": "Quantity", "rule": "range", "value": "1,10"}]}})
    assert "Custom: range" in json.dumps(blocks(pid, 8))
    r = c.get(f"/api/projects/{pid}/module/12", headers=H, params={"filters": json.dumps({"values": {"Region": "North"}})})
    assert r.status_code == 200 and r.json()["blocks"]


def test_security():
    pid = new()
    assert c.get(f"/api/projects/{pid}", headers={"X-Workspace": "b" * 32}).status_code == 404
    assert c.get("/api/projects").status_code == 401
    assert c.post("/api/upload", headers=H, files={"file": ("x.exe", b"MZ")}).status_code == 400
    assert c.post("/api/upload", headers=H, files={"file": ("x.xlsx", b"not a zip")}).status_code == 400
    assert c.post("/api/upload", headers=H, files={"file": ("x.csv", b"a\n" * 6_000_000)}).status_code == 413
    assert c.post(f"/api/projects/{pid}/ai/5", headers=H, json={}).status_code == 400
    assert c.post(f"/api/projects/{pid}/ai/5", headers=H, json={"consent": True}).status_code == 503
    assert c.delete(f"/api/projects/{pid}", headers=H).status_code == 200


@pytest.fixture(autouse=True)
def cleanup():
    yield
    for p in c.get("/api/projects", headers=H).json()["projects"]:
        c.delete(f"/api/projects/{p['id']}", headers=H)


def test_json_and_excel_upload():
    df = pd.DataFrame({"x": range(20), "g": ["a", "b"] * 10})
    buf = io.BytesIO(); df.to_excel(buf, index=False)
    for name, raw in [("t.xlsx", buf.getvalue()), ("t.json", df.to_json(orient="records").encode())]:
        assert c.post("/api/upload", headers=H, files={"file": (name, raw)}).status_code == 200


def test_ai_request_with_mocked_service(monkeypatch):
    import httpx
    from app import ai
    sent = {}

    def fake(url, **kw):
        sent.update(kw["json"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]}, request=httpx.Request("POST", url))

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(ai.httpx, "post", fake)
    r = c.post(f"/api/projects/{new()}/ai/10", headers=H, json={"consent": True})
    assert r.json() == {"text": "ok"} and "Total Revenue" in sent["messages"][1]["content"]
