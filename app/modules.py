"""The 14 analytics modules. Each returns a list of blocks (cards, table, chart, text)
that both the web page and the PDF/DOCX report render."""
import re

import numpy as np
import pandas as pd
from scipy import stats

from .data import column_type, outlier_mask, to_dates, to_numbers, types, evaluate

ALPHA = 0.05


def clean(v):
    """Make a value JSON safe."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 4)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if v is None or v is pd.NaT or v is pd.NA:
        return None
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return v if isinstance(v, (str, int, bool)) else str(v)


def text(title, body):
    return {"type": "text", "title": title, "items": body if isinstance(body, list) else [body]}


def table(title, df, limit=200):
    df = df.head(limit)
    return {"type": "table", "title": title, "columns": [str(c) for c in df.columns],
            "rows": [[clean(v) for v in r] for r in df.itertuples(index=False, name=None)]}


def rows(title, records, columns):
    return table(title, pd.DataFrame(records, columns=columns))


def cards(items):
    return {"type": "cards", "items": [{"label": a, "value": b, "note": c} for a, b, c in items]}


def chart(kind, title, x=None, y=None, z=None):
    seq = lambda a: None if a is None else [clean(v) for v in a]
    return {"type": "chart", "kind": kind, "title": title, "x": seq(x), "y": seq(y),
            "z": None if z is None else [[clean(v) for v in r] for r in z]}


def fmt(v):
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.2f}".rstrip("0").rstrip(".")


def of(t, kind):
    return [c for c, k in t.items() if k == kind]


def find(df, *patterns, kind=None, exclude=None):
    t = types(df)
    for p in patterns:
        for c in df.columns:
            if re.search(p, c, re.I) and (kind is None or t[c] == kind) and not (exclude and re.search(exclude, c, re.I)):
                return c
    return None


NOT_ADDITIVE = r"price|rate|age|percent|pct|discount|margin|rating|score|year|month|temp|salary|experience|marks"


def measure(df):
    """The most business-relevant numeric column."""
    return (find(df, r"revenue", r"sales", r"amount", r"total", r"profit", r"salary", r"marks", kind="numeric", exclude=r"unit|price|target")
            or next(iter(of(types(df), "numeric")), None))


def how_to_combine(col):
    return "mean" if re.search(NOT_ADDITIVE, col or "", re.I) else "sum"


def monthly(df, date, value):
    d = pd.DataFrame({"d": to_dates(df[date]), "v": to_numbers(df[value])}).dropna()
    if d.empty:
        return None
    g = d.groupby(d.d.dt.to_period("M")).v.agg(how_to_combine(value))
    return g if len(g) > 1 else None


# ---------------- 1. business understanding ----------------
DOMAINS = {
    "Retail / Sales": r"sales|revenue|order|product|store|quantity|discount",
    "Human Resources": r"employee|salary|department|attrition|hire|performance",
    "Healthcare": r"patient|diagnos|doctor|hospital|disease|treatment",
    "Education": r"student|course|marks|grade|attendance|exam",
    "Finance": r"account|transaction|loan|balance|credit|expense",
    "Marketing": r"campaign|click|impression|conversion|lead",
}


def business(df, settings):
    ctx = settings.get("context", {})
    names = " ".join(df.columns)
    scores = {d: len(set(re.findall(p, names, re.I))) for d, p in DOMAINS.items()}
    best = max(scores, key=scores.get)
    domain = ctx.get("domain") or (best if scores[best] else "General (not identifiable from column names)")
    t, m = types(df), measure(df)
    cats, dates = of(t, "categorical"), of(t, "date")
    questions = []
    if m:
        questions += [f"Which {c} contributes the most to {m}?" for c in cats[:3]]
        if dates:
            questions.append(f"How does {m} change over {dates[0]}?")
        questions += [f"Is {m} related to {n}?" for n in of(t, "numeric") if n != m][:2]
    if not questions:
        questions = [f"How are records distributed across {c}?" for c in cats[:3]]
    return [
        cards([("Business domain", domain, "Your entry" if ctx.get("domain") else "Suggested from column names"),
               ("Records", f"{len(df):,}", ""), ("Columns", len(df.columns), "")]),
        text("Business problem", ctx.get("problem") or f"Not yet stated. Suggested: understand what drives {m or 'the main outcomes'} and where performance can improve."),
        text("Objectives", ctx.get("objectives") or ([f"Measure and monitor {m}"] if m else []) + ["Assess and improve data quality", "Find patterns that support decisions"]),
        text("Stakeholders", ctx.get("stakeholders") or "Not yet stated. Typical: business owner, department managers, data analyst."),
        text("Analytical goals", ["Describe what happened", "Compare groups and time periods", "Test whether observed differences are statistically reliable"]),
        text("Suggested business questions", questions or ["Add more descriptive columns to get suggestions."]),
        text("Scope", ctx.get("scope") or f"Analysis is limited to the {len(df):,} records and {len(df.columns)} columns in this dataset."),
    ]


# ---------------- 3. understanding ----------------
def keys(df):
    return [c for c in df.columns if df[c].notna().all() and df[c].is_unique and column_type(df[c], c) != "numeric"]


def understanding(df, settings):
    t = types(df)
    info = [(c, t[c], int(df[c].notna().sum()), int(df[c].isna().sum()), int(df[c].nunique()),
             ", ".join(str(clean(v)) for v in df[c].dropna().unique()[:5])) for c in df]
    nums = of(t, "numeric")
    out = [cards([("Rows", f"{len(df):,}", ""), ("Columns", len(df.columns), ""),
                  ("Missing cells", f"{int(df.isna().sum().sum()):,}", ""),
                  ("Duplicate rows", int(df.duplicated().sum()), "")]),
           text("Dataset overview", f"{len(df):,} records with {len(nums)} numeric, {len(of(t,'categorical'))} categorical, "
                f"{len(of(t,'date'))} date, {len(of(t,'id'))} identifier and {len(of(t,'text'))} text columns."),
           rows("Columns", info, ["Column", "Type", "Non-missing", "Missing", "Unique", "Sample unique values"])]
    if nums:
        d = pd.DataFrame({c: to_numbers(df[c]) for c in nums}).describe().T.reset_index(names="Column")
        out.append(table("Statistical summary", d))
    shared = [f"'{c}' also appears in dataset '{name}' (possible relationship)"
              for name, cols in settings.get("_others", {}).items() for c in df.columns if c in cols]
    out.append(text("Potential keys and relationships",
                    ([f"Candidate primary key: {k}" for k in keys(df)] or ["No single column uniquely identifies rows."]) + shared))
    out.append(table("Sample records", df, 10))
    return out


# ---------------- 4. data dictionary ----------------
MEANING = [(r"revenue|sales|amount", "Money earned from transactions"), (r"profit", "Earnings after costs"),
           (r"cost|expense", "Money spent"), (r"price", "Price per unit"), (r"qty|quantity|units", "Number of units"),
           (r"date|time", "When the event happened"), (r"region|city|state|country", "Geographic location"),
           (r"customer|client", "Customer attribute"), (r"product|item", "Product attribute"),
           (r"categor|segment|type", "Grouping attribute"), (r"(^|_)id$|code", "Identifier")]
USAGE = {"numeric": "Totals, averages, distributions, correlation", "categorical": "Grouping, filtering, comparison",
         "date": "Trends and seasonality", "id": "Counting and joining records", "text": "Labels and search"}


def dictionary_records(df, settings):
    t, edits = types(df), settings.get("dictionary", {})
    out = []
    for c in df:
        meaning = next((m for p, m in MEANING if re.search(p, c, re.I)), "Needs confirmation by a domain expert")
        r = {"Column": c, "Data type": t[c], "Description": f"{t[c].title()} field '{c.replace('_', ' ')}'",
             "Examples": ", ".join(str(clean(v)) for v in df[c].dropna().unique()[:3]),
             "Missing": int(df[c].isna().sum()), "Unique": int(df[c].nunique()),
             "Business meaning": meaning, "Analytical usage": USAGE[t[c]]}
        r.update(edits.get(c, {}))
        out.append(r)
    return out


def dictionary(df, settings):
    return [table("Data dictionary", pd.DataFrame(dictionary_records(df, settings)))]


# ---------------- 5. quality ----------------
def quality_report(df):
    t, issues, n = types(df), [], len(df)

    def add(col, kind, count, fix, weight=1.0):
        if count:
            share = count / n
            sev = "High" if share > 0.2 else "Medium" if share > 0.05 else "Low"
            issues.append({"Column": col, "Issue": kind, "Count": int(count), "Share %": round(share * 100, 2),
                           "Severity": sev, "Suggestion": fix, "_w": weight})

    add("(all)", "Duplicate records", df.duplicated().sum(), "Remove duplicates")
    for c in df:
        s = df[c]
        add(c, "Missing values", s.isna().sum(), "Fill missing values or drop rows")
        v = s.dropna()
        if v.empty:
            continue
        if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s):
            sv = v.astype(str)
            add(c, "Extra spaces", (sv != sv.str.strip().str.replace(r"\s+", " ", regex=True)).sum(), "Trim spaces", 0.5)
            if t[c] == "numeric":
                add(c, "Numbers stored as text", to_numbers(v).notna().sum(), "Convert type to number", 0.5)
                add(c, "Invalid numeric values", to_numbers(v).isna().sum(), "Convert type (invalid become missing)")
            if t[c] == "date":
                add(c, "Invalid dates", to_dates(v).isna().sum(), "Fix dates")
                shapes = sv.str.replace(r"\d", "9", regex=True)
                add(c, "Inconsistent date formats", len(sv) - shapes.value_counts().iloc[0], "Fix dates", 0.5)
            if t[c] == "categorical":
                norm = sv.str.strip().str.lower()
                variants = sv.groupby(norm).transform("nunique") > 1
                main = sv.groupby(norm).transform(lambda g: g.mode().iloc[0])
                add(c, "Inconsistent category spelling", (variants & (sv != main)).sum(), "Trim spaces and standardise text")
                counts = sv.value_counts()
                add(c, "Rare categorical values", counts[counts / len(sv) < 0.01].sum(), "Review and merge categories", 0.3)
        if t[c] == "numeric":
            num = to_numbers(s)
            add(c, "Outliers (IQR rule)", outlier_mask(s).sum(), "Verify, then cap or remove", 0.3)
            if re.search(r"qty|quantity|units|price|age|revenue|sales|cost", c, re.I):
                add(c, "Unexpected negative values", (num < 0).sum(), "Verify or filter rows")
        if t[c] == "id":
            add(c, "Repeated identifier", v.duplicated().sum(), "Check data integrity")
        if v.nunique() == 1:
            add(c, "Constant column", n, "Consider removing", 0.1)
    penalty = sum(min(i["Count"], n) / n * i["_w"] for i in issues) / len(df.columns) * 100 * 2
    score = round(max(0.0, 100 - penalty), 1)
    for i in issues:
        del i["_w"]
    return score, issues


def quality(df, settings):
    score, issues = quality_report(df)
    sev = lambda s: sum(i["Severity"] == s for i in issues)
    out = [cards([("Quality score", f"{score}/100", "100 minus weighted share of affected cells"),
                  ("Issue types found", len(issues), ""), ("High severity", sev("High"), ""),
                  ("Medium severity", sev("Medium"), ""), ("Low severity", sev("Low"), "")])]
    if issues:
        d = pd.DataFrame(issues)
        g = d.groupby("Issue").Count.sum().sort_values(ascending=False)
        out += [chart("bar", "Affected values by issue type", g.index, g.values), table("Data Quality Report", d)]
    else:
        out.append(text("Result", "No quality issues detected by the automated checks."))
    return out


# ---------------- 8. validation ----------------
def validation_results(df, settings):
    t, results = types(df), []

    def check(name, column, failed, detail=""):
        results.append({"Check": name, "Column": column, "Status": "Passed" if not failed else "Failed",
                        "Failed rows": int(failed), "Detail": detail})

    for c in df:
        s = df[c]
        if t[c] == "numeric":
            check("Data type: numeric", c, (s.notna() & to_numbers(s).isna()).sum())
        if t[c] == "date":
            d = to_dates(s)
            check("Date is valid", c, (s.notna() & d.isna()).sum())
            check("Date is not in the future", c, (d > pd.Timestamp.now()).sum())
        if t[c] == "id":
            check("Uniqueness", c, s.dropna().duplicated().sum())
            check("Mandatory field", c, s.isna().sum())
    for r in settings.get("rules", []):
        c, kind, value = r.get("column"), r.get("rule"), str(r.get("value", ""))
        label = f"Custom: {kind} {value}".strip()
        try:
            if kind == "expression":
                ok = evaluate(value, df).fillna(False).astype(bool)
                check("Business rule: " + value, "(row)", (~ok).sum())
                continue
            s = df[c]
            if kind == "mandatory":
                check(label, c, s.isna().sum())
            elif kind == "unique":
                check(label, c, s.dropna().duplicated().sum())
            elif kind == "range":
                lo, hi = (float(x) for x in value.split(","))
                num = to_numbers(s)
                check(label, c, (s.notna() & ~num.between(lo, hi)).sum())
            elif kind == "allowed":
                allowed = [x.strip() for x in value.split(",")]
                check(label, c, (s.notna() & ~s.astype(str).isin(allowed)).sum())
            elif kind == "reference":
                ref = settings.get("_refs", {}).get(value)
                if ref is None:
                    raise ValueError(f"No other dataset named '{value}' with column '{c}'")
                check(f"Referential integrity with {value}", c, (s.notna() & ~s.astype(str).isin(ref.get(c, []))).sum())
        except (ValueError, KeyError, TypeError) as exc:
            results.append({"Check": label, "Column": c, "Status": "Error", "Failed rows": 0, "Detail": str(exc)[:120]})
    return results


def validation(df, settings):
    res = validation_results(df, settings)
    passed = sum(r["Status"] == "Passed" for r in res)
    return [cards([("Checks run", len(res), ""), ("Passed", passed, ""), ("Not passed", len(res) - passed, "")]),
            rows("Validation report", res, ["Check", "Column", "Status", "Failed rows", "Detail"])]


# ---------------- 9. EDA ----------------
def correlations(df, nums):
    pairs = []
    num = pd.DataFrame({c: to_numbers(df[c]) for c in nums})
    corr = num.corr()
    for i, a in enumerate(nums):
        for b in nums[i + 1:]:
            if np.isfinite(corr.loc[a, b]):
                pairs.append((a, b, float(corr.loc[a, b])))
    return corr, sorted(pairs, key=lambda p: -abs(p[2]))


def eda(df, settings):
    t = types(df)
    nums, cats, dates = of(t, "numeric"), of(t, "categorical"), of(t, "date")
    out, m = [], measure(df)
    if nums:
        stat = []
        for c in nums:
            v = to_numbers(df[c]).dropna()
            if len(v):
                stat.append((c, len(v), v.mean(), v.median(), v.mode().iloc[0], v.min(), v.max(), v.std(), v.var(), v.skew(), int(outlier_mask(df[c]).sum())))
        out.append(rows("Descriptive statistics (univariate)", stat,
                        ["Column", "Count", "Mean", "Median", "Mode", "Min", "Max", "Std dev", "Variance", "Skew", "Outliers"]))
    for c in nums[:4]:
        v = to_numbers(df[c]).dropna()
        out += [chart("histogram", f"Distribution of {c}", v.head(5000)), chart("box", f"Box plot of {c}", y=v.head(5000))]
    for i, c in enumerate(cats[:4]):
        g = df[c].value_counts().head(10)
        out.append(chart(["bar", "pie", "donut", "bar"][i] if len(g) <= 8 else "bar", f"Records by {c}", g.index, g.values))
    if m:
        how = how_to_combine(m)
        for c in cats[:3]:
            g = to_numbers(df[m]).groupby(df[c]).agg(["count", how, "median"]).sort_values(how, ascending=False).head(15)
            out += [chart("bar", f"{how.title()} of {m} by {c}", g.index, g[how]),
                    table(f"{m} by {c} (bivariate)", g.reset_index())]
        if dates:
            g = monthly(df, dates[0], m)
            if g is not None:
                out += [chart("line", f"Monthly {how} of {m}", g.index.astype(str), g.values),
                        chart("area", f"Cumulative {m}", g.index.astype(str), g.cumsum().values)] if how == "sum" else \
                       [chart("line", f"Monthly average {m}", g.index.astype(str), g.values)]
    if len(nums) > 1:
        corr, pairs = correlations(df, nums[:12])
        out.append(chart("heatmap", "Correlation matrix (Pearson)", corr.columns, corr.index, corr.values))
        if pairs:
            a, b, r = pairs[0]
            d = pd.DataFrame({a: to_numbers(df[a]), b: to_numbers(df[b])}).dropna().head(3000)
            out.append(chart("scatter", f"{a} vs {b} (r = {r:.2f})", d[a], d[b]))
            out.append(text("Correlation findings", [f"{a} and {b}: r = {r:.2f}" for a, b, r in pairs[:5]] + ["Correlation does not show cause."]))
    if len(cats) > 1 and m:
        p = df.assign(_v=to_numbers(df[m])).pivot_table(index=cats[0], columns=cats[1], values="_v", aggfunc=how_to_combine(m))
        if p.shape[0] <= 20 and p.shape[1] <= 12:
            out.append(chart("heatmap", f"{m} by {cats[0]} and {cats[1]} (multivariate)", p.columns, p.index, p.values))
    return out or [text("EDA", "No numeric or categorical columns to analyse.")]


# ---------------- 10. KPIs ----------------
def kpi_list(df, settings):
    """Only KPIs whose required columns exist. Each: name, value, formula, definition."""
    out = []

    def add(name, value, formula, definition):
        if value is not None and np.isfinite(value):
            out.append({"name": name, "value": float(value), "formula": formula, "definition": definition})

    rev = find(df, r"revenue", r"sales", r"amount", kind="numeric", exclude=r"unit|price|target|profit")
    profit = find(df, r"profit", kind="numeric", exclude=r"margin")
    cost = find(df, r"cost", r"expense", kind="numeric", exclude=r"unit|price")
    order = find(df, r"order.?id", r"invoice")
    cust = find(df, r"customer.?id", r"customer.?name", r"^customer$")
    ret = find(df, r"return")
    conv = find(df, r"convert", r"conversion")
    target = find(df, r"target", kind="numeric")
    date = next(iter(of(types(df), "date")), None)
    total = lambda c: to_numbers(df[c]).sum()
    if rev:
        add("Total Revenue", total(rev), f"SUM({rev})", "Total income recorded")
    if profit:
        add("Total Profit", total(profit), f"SUM({profit})", "Total earnings after costs")
    elif rev and cost:
        add("Total Profit", total(rev) - total(cost), f"SUM({rev}) - SUM({cost})", "Revenue minus cost")
    p = next((k["value"] for k in out if k["name"] == "Total Profit"), None)
    if rev and p is not None and total(rev):
        add("Profit Margin %", p / total(rev) * 100, "Total Profit / Total Revenue x 100", "Profit earned per 100 of revenue")
    if rev and order and df[order].nunique():
        add("Average Order Value", total(rev) / df[order].nunique(), f"SUM({rev}) / DISTINCT({order})", "Average revenue per order")
    if rev and date:
        g = monthly(df, date, rev)
        if g is not None and g.iloc[-2]:
            add("Sales Growth % (last month)", (g.iloc[-1] / g.iloc[-2] - 1) * 100,
                f"({g.index[-1]} - {g.index[-2]}) / {g.index[-2]} x 100", "Change between the last two months in the data; check the last month is complete")
            add("Average Monthly Revenue", g.mean(), f"MEAN of monthly SUM({rev})", "Typical monthly performance")
    if cust and order:
        per = df.groupby(cust)[order].nunique()
        add("Repeat Customer Rate %", (per > 1).mean() * 100, "Customers with >1 order / all customers x 100",
            "Share of customers who bought again (not the same as period-based retention)")
    for col, name in ((ret, "Return Rate %"), (conv, "Conversion Rate %")):
        if col:
            v = df[col].dropna().astype(str).str.strip().str.lower()
            flags = v.map({"yes": 1, "y": 1, "true": 1, "1": 1, "1.0": 1, "returned": 1, "no": 0, "n": 0, "false": 0, "0": 0, "0.0": 0})
            if len(v) and flags.notna().all():
                add(name, flags.mean() * 100, f"Rows where {col} is yes / all rows x 100", f"Share of records flagged in {col}")
    if rev and target and total(target):
        add("Target Achievement %", total(rev) / total(target) * 100, f"SUM({rev}) / SUM({target}) x 100", "Revenue against target")
    for k in settings.get("kpis", []):
        try:
            col, how = k["column"], k.get("function", "sum")
            s = df[col] if how in ("count", "nunique") else to_numbers(df[col])
            if how not in ("sum", "mean", "median", "min", "max", "count", "nunique"):
                continue
            add(k["name"], getattr(s, how)(), f"{how.upper()}({col})", "Custom KPI")
        except (KeyError, TypeError):
            pass
    return out


def kpi(df, settings):
    ks = kpi_list(df, settings)
    if not ks:
        return [text("KPIs", "The dataset does not contain enough information for standard KPIs. Add a custom KPI.")]
    return [cards([(k["name"], fmt(k["value"]), k["formula"]) for k in ks]),
            rows("KPI definitions", [(k["name"], fmt(k["value"]), k["formula"], k["definition"]) for k in ks],
                 ["KPI", "Value", "Formula", "Definition"])]


# ---------------- 11. hypothesis testing ----------------
def _result(test, question, variables, h0, h1, assumptions, stat, p, effect_name, effect, business):
    sig = p < ALPHA
    size = abs(effect)
    cut = {"Cohen's d": (0.2, 0.5), "Cohen's d_z": (0.2, 0.5), "Eta squared": (0.01, 0.06),
           "Cramer's V": (0.1, 0.3), "r": (0.1, 0.3), "rho": (0.1, 0.3)}[effect_name]
    practical = "negligible" if size < cut[0] else "small" if size < cut[1] else "moderate or larger"
    return {"Research question": question, "Variables": variables, "H0": h0, "H1": h1, "Test": test,
            "Assumptions": assumptions, "Significance level": ALPHA, "Test statistic": round(float(stat), 4),
            "P-value": "< 0.0001" if p < 1e-4 else round(float(p), 4),
            "Effect size": f"{effect_name} = {effect:.3f} ({practical})",
            "Statistical conclusion": "Reject H0: statistically significant" if sig else "Fail to reject H0: not statistically significant",
            "Business interpretation": (business if sig else "The data do not give reliable evidence of this relationship.")
            + f" Practical size is {practical}; significance alone does not show business importance.", "_p": float(p), "_sig": sig}


def run_test(df, test, a, b):
    """test in: ttest, paired, anova, chi2, pearson, spearman. Raises ValueError when unsupported."""
    if a not in df or b not in df or a == b:
        raise ValueError("Choose two different columns.")
    if test in ("pearson", "spearman", "paired"):
        d = pd.DataFrame({"a": to_numbers(df[a]), "b": to_numbers(df[b])}).dropna()
        if len(d) < 10 or d.a.nunique() < 2 or d.b.nunique() < 2:
            raise ValueError("Need at least 10 complete numeric pairs with variation.")
        if test == "paired":
            diff = d.a - d.b
            if not diff.std() > 0:
                raise ValueError("The paired differences do not vary.")
            r = stats.ttest_rel(d.a, d.b)
            return _result("Paired t-test", f"Do {a} and {b} differ for the same records?", f"{a}, {b}",
                           "Mean difference is zero", "Mean difference is not zero",
                           f"Columns must be two measurements of the same unit (you confirm this). n={len(d)}; differences roughly normal or n>=30.",
                           r.statistic, r.pvalue, "Cohen's d_z", diff.mean() / diff.std(), f"{a} averages {fmt(diff.mean())} more than {b}.")
        fn = stats.pearsonr if test == "pearson" else stats.spearmanr
        r = fn(d.a, d.b)
        name, sym = ("Pearson correlation", "r") if test == "pearson" else ("Spearman correlation", "rho")
        return _result(name, f"Are {a} and {b} associated?", f"{a}, {b}", "No association", "There is an association",
                       f"Independent observations; {'linear relationship, no extreme outliers' if test == 'pearson' else 'monotonic relationship'}. n={len(d)}.",
                       r.statistic, r.pvalue, sym, r.statistic, f"{a} and {b} tend to move {'together' if r.statistic > 0 else 'in opposite directions'} (not proof of cause).")
    if test == "chi2":
        ct = pd.crosstab(df[a], df[b])
        if min(ct.shape) < 2 or max(ct.shape) > 30:
            raise ValueError("Chi-square needs 2 to 30 categories in each column.")
        chi, p, dof, exp = stats.chi2_contingency(ct)
        if (exp < 5).mean() > 0.2 or (exp < 1).any():
            raise ValueError("Expected counts are too small for a chi-square test. Merge rare categories first.")
        v = float(np.sqrt(stats.contingency.chi2_contingency(ct, correction=False)[0] / (ct.values.sum() * (min(ct.shape) - 1))))
        return _result("Chi-square test", f"Is {a} associated with {b}?", f"{a}, {b}", "The variables are independent",
                       "The variables are associated", f"Independent observations; expected counts checked (minimum {exp.min():.1f}).",
                       chi, p, "Cramer's V", v, f"The mix of {b} differs between {a} groups.")
    d = pd.DataFrame({"g": df[a], "v": to_numbers(df[b])}).dropna()
    groups = {k: g.v.values for k, g in d.groupby("g") if len(g) >= 5 and g.v.std() > 0}
    if test == "ttest":
        if len(groups) != 2:
            raise ValueError("A t-test needs exactly two groups with at least 5 values each.")
        (n1, x), (n2, y) = groups.items()
        r = stats.ttest_ind(x, y, equal_var=False)
        pooled = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1)) / (len(x) + len(y) - 2))
        return _result("Independent t-test (Welch)", f"Does average {b} differ between {n1} and {n2}?", f"{a} (group), {b}",
                       "Group means are equal", "Group means differ",
                       f"Independent observations; group sizes {len(x)} and {len(y)}; roughly normal or large samples; unequal variances allowed.",
                       r.statistic, r.pvalue, "Cohen's d", (x.mean() - y.mean()) / pooled,
                       f"Average {b} is {fmt(x.mean())} for {n1} and {fmt(y.mean())} for {n2}.")
    if test == "anova":
        if not 3 <= len(groups) <= 30:
            raise ValueError("ANOVA needs 3 to 30 groups with at least 5 values each.")
        vals = list(groups.values())
        lev = stats.levene(*vals).pvalue
        r = stats.f_oneway(*vals)
        allv = np.concatenate(vals)
        eta = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in vals) / ((allv - allv.mean()) ** 2).sum()
        warn = "" if lev >= ALPHA else " WARNING: unequal variances (Levene p<0.05); Kruskal-Wallis p = %.4f." % stats.kruskal(*vals).pvalue
        best = max(groups, key=lambda k: groups[k].mean())
        return _result("One-way ANOVA", f"Does average {b} differ across {a}?", f"{a} (group), {b}", "All group means are equal",
                       "At least one group mean differs", f"Independent observations; {len(vals)} groups; roughly normal.{warn}",
                       r.statistic, r.pvalue, "Eta squared", eta, f"{best} has the highest average {b}; a post-hoc test is needed to compare specific pairs.")
    raise ValueError("Unknown test.")


def auto_tests(df, settings):
    t = types(df)
    m = measure(df)
    nums = of(t, "numeric")
    cats = [c for c in of(t, "categorical") if 2 <= df[c].nunique() <= 15]
    wanted = [(x["test"], x["a"], x["b"]) for x in settings.get("tests", [])]
    if m:
        wanted += [("ttest" if df[c].nunique() == 2 else "anova", c, m) for c in cats[:3]]
        wanted += [("pearson" if abs(to_numbers(df[m]).skew()) < 1 else "spearman", n, m) for n in [n for n in nums if n != m][:2]]
    if len(cats) > 1:
        wanted.append(("chi2", cats[0], cats[1]))
    out, seen = [], set()
    for w in wanted:
        if w not in seen:
            seen.add(w)
            try:
                out.append(run_test(df, *w))
            except (ValueError, ZeroDivisionError):
                pass
    return out


def hypothesis(df, settings):
    res = auto_tests(df, settings)
    if not res:
        return [text("Hypothesis testing", "No test is supported by this data (needs enough rows and suitable column types).")]
    out = [rows("Summary", [(r["Research question"], r["Test"], r["P-value"], r["Statistical conclusion"]) for r in res],
                ["Question", "Test", "P-value", "Conclusion"])]
    out += [rows(f"H{i}: {r['Research question']}", [(k, str(v)) for k, v in r.items() if not k.startswith("_")], ["Item", "Detail"])
            for i, r in enumerate(res, 1)]
    if len(res) > 1:
        out.append(text("Multiple testing", f"{len(res)} tests were run. With a Bonferroni correction, require p < {ALPHA/len(res):.4f}."))
    return out


# ---------------- 12. dashboard ----------------
def dashboard(df, settings):
    f = settings.get("_filters", {})
    for c, v in f.get("values", {}).items():
        if c in df and v:
            df = df[df[c].astype(str) == v]
    date = next(iter(of(types(df), "date")), None)
    if date and (f.get("from") or f.get("to")):
        d = to_dates(df[date])
        keep = d.notna()
        if f.get("from"):
            keep &= d >= pd.Timestamp(f["from"])
        if f.get("to"):
            keep &= d <= pd.Timestamp(f["to"])
        df = df[keep]
    if df.empty:
        return [text("Dashboard", "No records match these filters.")]
    out = [cards([("Records shown", f"{len(df):,}", "")] + [(k["name"], fmt(k["value"]), "") for k in kpi_list(df, settings)[:6]])]
    t, m = types(df), measure(df)
    cats = [c for c in of(t, "categorical") if df[c].nunique() > 1]
    if date and m:
        g = monthly(df, date, m)
        if g is not None:
            out.append(chart("area", f"{m} by month", g.index.astype(str), g.values))
    for i, c in enumerate(cats[:4]):
        g = to_numbers(df[m]).groupby(df[c]).agg(how_to_combine(m)).sort_values(ascending=False).head(10) if m else df[c].value_counts().head(10)
        kind = "donut" if i % 2 and len(g) <= 8 and (g >= 0).all() else "bar"
        out.append(chart(kind, f"{m or 'Records'} by {c}", g.index, g.values))
    if m:
        v = to_numbers(df[m]).dropna()
        out.append(rows("Summary statistics", [(m, fmt(v.sum()), fmt(v.mean()), fmt(v.median()), fmt(v.min()), fmt(v.max()))],
                        ["Measure", "Sum", "Mean", "Median", "Min", "Max"]))
    return out


# ---------------- 13. insights ----------------
def findings(df, settings):
    """(observation, insight, implication, recommendation) built only from computed results."""
    t, m, out = types(df), measure(df), []
    if m and how_to_combine(m) == "sum":
        for c in [c for c in of(t, "categorical") if df[c].nunique() > 1][:3]:
            g = to_numbers(df[m]).groupby(df[c]).sum().sort_values(ascending=False)
            if g.sum() > 0 and (g >= 0).all():
                share = g.iloc[0] / g.sum() * 100
                out.append((f"{g.index[0]} has the highest total {m} in {c}: {fmt(g.iloc[0])} ({share:.1f}%). Lowest is {g.index[-1]}: {fmt(g.iloc[-1])}.",
                            f"{m} differs across {c}; an equal split would be {100/len(g):.1f}% each.",
                            f"Results depend {'heavily' if share > 2*100/len(g) else 'partly'} on {g.index[0]}.",
                            f"Compare {g.index[0]} and {g.index[-1]} (volume, price, mix) before moving resources."))
        date = next(iter(of(t, "date")), None)
        g = monthly(df, date, m) if date else None
        if g is not None and len(g) >= 3:
            out.append((f"Monthly {m} peaked in {g.idxmax()} ({fmt(g.max())}) and was lowest in {g.idxmin()} ({fmt(g.min())}).",
                        "Performance varies over time. Seasonality is a possible explanation, not established by this data.",
                        "Plans based on an average month may miss peaks and troughs.",
                        "Check that the first and last months are complete, then investigate what differed in the low month."))
    for r in auto_tests(df, settings):
        if r["_sig"] and "negligible" not in r["Effect size"]:
            out.append((f"{r['Test']}: p = {r['P-value']}, {r['Effect size']}.", r["Business interpretation"],
                        "This pattern is unlikely to be random noise, though it does not prove cause.",
                        f"Investigate why, and confirm with new data: {r['Research question']}"))
    score, issues = quality_report(df)
    if issues:
        top = max(issues, key=lambda i: i["Count"])
        out.append((f"Data quality score is {score}/100; largest issue: {top['Issue']} in {top['Column']} ({top['Count']} values).",
                    "Some results may be affected by data quality.", "Decisions could rest on incomplete or inconsistent records.",
                    top["Suggestion"] + " and fix the problem at the data source."))
    return out


def insights(df, settings):
    f = findings(df, settings)
    if not f:
        return [text("Insights", "Not enough evidence in this dataset to state findings.")]
    heads = ("Observations (what the data shows)", "Insights (what it means; possible explanations are labelled)",
             "Business implications", "Recommendations")
    return [text(h, [f"{n}. {row[i]}" for n, row in enumerate(f, 1)]) for i, h in enumerate(heads)]


MODULES = [
    ("Business Understanding", business), ("Data Acquisition", None), ("Data Understanding", understanding),
    ("Data Dictionary", dictionary), ("Data Quality Assessment", quality), ("Data Cleaning", None),
    ("Data Transformation", None), ("Data Validation", validation), ("Exploratory Data Analysis", eda),
    ("KPI Development", kpi), ("Hypothesis Testing", hypothesis), ("Dashboard", dashboard),
    ("Insights & Recommendations", insights), ("Final Report", None),
]
