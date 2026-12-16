"""Loading, type detection, safe expressions and the cleaning/transformation operations.

The raw upload is never modified. The working dataset is rebuilt by replaying the
operation list on the original, which gives lineage and undo for free.
"""
import ast
import io
import json
import re
import warnings
import zipfile

import numpy as np
import pandas as pd

MAX_ROWS, MAX_COLS = 200_000, 200
EXTENSIONS = (".csv", ".xlsx", ".xls", ".json")


def load(filename: str, raw: bytes) -> pd.DataFrame:
    ext = "." + filename.lower().rsplit(".", 1)[-1]
    if ext not in EXTENSIONS:
        raise ValueError("Only CSV, XLSX, XLS and JSON files are supported.")
    if ext == ".xlsx":
        if not zipfile.is_zipfile(io.BytesIO(raw)):
            raise ValueError("This is not a valid XLSX file.")
        if sum(i.file_size for i in zipfile.ZipFile(io.BytesIO(raw)).infolist()) > 150_000_000:
            raise ValueError("The workbook is too large when uncompressed.")
    try:
        if ext == ".csv":
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                text = raw.decode("latin-1")
            if "\x00" in text:
                raise ValueError("binary content")
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python", nrows=MAX_ROWS + 1)
        elif ext == ".json":
            obj = json.loads(raw.decode("utf-8-sig"))
            if isinstance(obj, dict):
                lists = [v for v in obj.values() if isinstance(v, list)]
                obj = lists[0] if lists else [obj]
            df = pd.json_normalize(obj)
        else:
            df = pd.read_excel(io.BytesIO(raw), nrows=MAX_ROWS + 1)
    except Exception as exc:
        raise ValueError(f"Could not read the file: {str(exc)[:150]}") from exc
    if df.empty or not len(df.columns):
        raise ValueError("The file has no data rows.")
    if len(df) > MAX_ROWS or len(df.columns) > MAX_COLS:
        raise ValueError(f"Limit is {MAX_ROWS:,} rows and {MAX_COLS} columns.")
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("Column names must be unique.")
    for c in df.columns:  # nested JSON values become text
        if df[c].map(lambda v: isinstance(v, (list, dict))).any():
            df[c] = df[c].astype(str)
    return df


def to_dates(s: pd.Series) -> pd.Series:
    """Parse dates. ISO (year first) is unambiguous; otherwise day-first is assumed."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    text = s.astype("string").str.strip()
    iso = text.str.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}", na=False)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mask, dayfirst in ((iso, False), (~iso & text.notna(), True)):
            if mask.any():
                parsed = pd.to_datetime(text[mask], errors="coerce", format="mixed", dayfirst=dayfirst, utc=True)
                out.loc[mask] = parsed.dt.tz_localize(None).astype("datetime64[ns]")
    return out


def to_numbers(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float) if s.dtype == bool else s
    text = s.astype("string").str.strip().str.replace(r"[,₹$€£%]", "", regex=True)
    return pd.to_numeric(text, errors="coerce").astype(float)


ID_NAME = re.compile(r"(^|[_\s])(id|code|no|number|key|zip|pincode|phone)$|[a-z](ID|Id)$", re.I)


def column_type(s: pd.Series, name: str) -> str:
    """One of: id, numeric, date, categorical, text."""
    v = s.dropna()
    if v.empty:
        return "text"
    unique = v.nunique()
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    if pd.api.types.is_bool_dtype(s):
        return "categorical"
    if ID_NAME.search(name) and unique > 0.5 * len(v):
        return "id"
    if pd.api.types.is_numeric_dtype(s):
        return "categorical" if unique <= 2 else "numeric"
    sample = v.astype(str).head(500)
    if sample.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|[A-Za-z]{3,} \d{1,2},? \d{4}", regex=True).mean() > 0.7:
        return "date"
    if to_numbers(sample).notna().mean() > 0.9:
        return "numeric"
    if unique <= max(20, min(50, 0.05 * len(v))) or unique <= 0.5 * len(v) and unique <= 100:
        return "categorical"
    return "id" if unique == len(v) and sample.str.len().mean() < 20 and not sample.str.contains(" ").any() else "text"


def types(df):
    return {c: column_type(df[c], c) for c in df.columns}


def outlier_mask(s: pd.Series) -> pd.Series:
    n = to_numbers(s)
    q1, q3 = n.quantile(0.25), n.quantile(0.75)
    spread = 1.5 * (q3 - q1)
    if not spread > 0:
        return pd.Series(False, index=s.index)
    return ((n < q1 - spread) | (n > q3 + spread)).fillna(False)


# ---------------- safe expressions (no eval) ----------------
_BIN = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
        ast.Mod: np.mod, ast.FloorDiv: np.floor_divide, ast.BitAnd: np.logical_and, ast.BitOr: np.logical_or}
_CMP = {ast.Eq: "eq", ast.NotEq: "ne", ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge"}
_FUNCS = {"abs": np.abs, "log": np.log, "sqrt": np.sqrt, "round": np.round, "exp": np.exp}


def evaluate(expr: str, df: pd.DataFrame):
    """Evaluate arithmetic / comparison expressions. Column names with spaces go in [brackets]."""
    if len(expr) > 300:
        raise ValueError("Expression is too long.")
    names = {}

    def alias(m):
        key = f"__c{len(names)}"
        names[key] = m.group(1)
        return key

    source = re.sub(r"\[([^\]]+)\]", alias, expr)

    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, str)):
            return float(node.value) if isinstance(node.value, int) else node.value
        if isinstance(node, ast.Name):
            col = names.get(node.id, node.id)
            if col not in df.columns:
                raise ValueError(f"Unknown column: {col}")
            s = df[col]
            return to_numbers(s) if column_type(s, col) == "numeric" else s
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            a, b = walk(node.left), walk(node.right)
            if isinstance(a, str) or isinstance(b, str):
                raise ValueError("Text cannot be used in arithmetic.")
            return _BIN[type(node.op)](a, b)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Not)):
            v = walk(node.operand)
            return -v if isinstance(node.op, ast.USub) else np.logical_not(v)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP:
            a, b = walk(node.left), walk(node.comparators[0])
            if not isinstance(a, pd.Series):
                raise ValueError("Put the column on the left side of a comparison.")
            return getattr(a, _CMP[type(node.ops[0])])(b)
        if isinstance(node, ast.BoolOp):
            values = [walk(v) for v in node.values]
            fn = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            out = values[0]
            for v in values[1:]:
                out = fn(out, v)
            return out
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and len(node.args) == 1:
            return _FUNCS[node.func.id](walk(node.args[0]))
        raise ValueError("Only columns, numbers, + - * / %, comparisons, and/or and abs/log/sqrt/round/exp are allowed.")

    try:
        result = walk(ast.parse(source, mode="eval").body)
    except SyntaxError as exc:
        raise ValueError("The expression is not valid.") from exc
    except TypeError as exc:
        raise ValueError("The expression mixes incompatible column types.") from exc
    return result if isinstance(result, pd.Series) else pd.Series(result, index=df.index)


# ---------------- operations ----------------
def _cols(df, p, default=None):
    cols = p.get("columns") or ([p["column"]] if p.get("column") else list(default or []))
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Unknown column(s): {', '.join(missing)}")
    if not cols:
        raise ValueError("Choose at least one column.")
    return cols


def _is_text(s):
    return pd.api.types.is_string_dtype(s) or s.dtype == object


def apply_op(df: pd.DataFrame, op: dict, aux: dict) -> pd.DataFrame:
    kind, p = op["type"], op.get("params", {})
    df = df.copy()
    t = types(df)
    text_cols = [c for c in df if _is_text(df[c])]

    if kind == "drop_duplicates":
        df = df.drop_duplicates(subset=p.get("columns") or None)
    elif kind == "trim":
        for c in _cols(df, p, text_cols):
            df[c] = df[c].map(lambda v: re.sub(r"\s+", " ", v).strip() or np.nan if isinstance(v, str) else v)
    elif kind == "standardize_text":
        fn = {"title": str.title, "lower": str.lower, "upper": str.upper}[p.get("case", "title")]
        for c in _cols(df, p, [c for c in text_cols if t[c] == "categorical"]):
            df[c] = df[c].map(lambda v: fn(v) if isinstance(v, str) else v)
    elif kind == "fill_missing":
        method = p.get("method", "auto")
        for c in _cols(df, p, [c for c in df if df[c].isna().any()] or df.columns):
            s = df[c]
            if method == "drop_rows":
                df = df[df[c].notna()]
                continue
            numeric = t[c] == "numeric"
            if numeric:
                df[c] = s = to_numbers(s)
            if method == "value":
                value = p.get("value", "")
                df[c] = s.fillna(float(value) if numeric else value)
            elif method == "ffill":
                df[c] = s.ffill()
            elif method in ("mean", "median") or (method == "auto" and numeric):
                if not numeric:
                    raise ValueError(f"{c} is not numeric.")
                df[c] = s.fillna(s.mean() if method == "mean" else s.median())
            elif method in ("mode", "auto"):
                if method == "auto" and t[c] in ("id", "date", "text"):
                    continue  # never invent identifiers or dates
                if s.notna().any():
                    df[c] = s.fillna(s.mode().iloc[0])
    elif kind == "convert_type":
        for c in _cols(df, p):
            to = p.get("to", "number")
            if to == "number":
                df[c] = to_numbers(df[c])
            elif to == "date":
                df[c] = to_dates(df[c])
            else:
                df[c] = df[c].astype("string").astype(object)
    elif kind == "fix_dates":
        for c in _cols(df, p, [c for c in df if t[c] == "date"]):
            df[c] = to_dates(df[c])  # unparseable values become missing
    elif kind == "merge_categories":
        c = _cols(df, p)[0]
        mapping = p.get("mapping") or {}
        df[c] = df[c].map(lambda v: mapping.get(str(v), v))
    elif kind == "outliers":
        action = p.get("action", "cap")
        for c in _cols(df, p, [c for c in df if t[c] == "numeric"]):
            mask = outlier_mask(df[c])
            if action == "remove":
                df = df[~mask.reindex(df.index, fill_value=False)]
            else:
                n = to_numbers(df[c])
                keep = n[~mask]
                df[c] = n.clip(keep.min(), keep.max())
    elif kind == "drop_columns":
        df = df.drop(columns=_cols(df, p))
    elif kind == "filter_rows":
        mask = evaluate(p.get("expression", ""), df).fillna(False).astype(bool)
        df = df[mask]
    elif kind == "rename":
        c, new = _cols(df, p)[0], str(p.get("new_name", "")).strip()
        if not new or new in df.columns:
            raise ValueError("Enter a new, unused column name.")
        df = df.rename(columns={c: new})
    elif kind == "formula":
        name = str(p.get("new_name", "")).strip()
        if not name or name in df.columns:
            raise ValueError("Enter a new, unused column name.")
        df[name] = evaluate(p.get("expression", ""), df).replace([np.inf, -np.inf], np.nan)
    elif kind == "date_parts":
        for c in _cols(df, p):
            d = to_dates(df[c])
            df[f"{c}_Year"] = d.dt.year
            df[f"{c}_Quarter"] = d.dt.quarter.map(lambda q: f"Q{int(q)}" if pd.notna(q) else np.nan)
            df[f"{c}_Month"] = d.dt.strftime("%Y-%m")
            df[f"{c}_Weekday"] = d.dt.day_name()
    elif kind == "split":
        c = _cols(df, p)[0]
        parts = df[c].astype("string").str.split(p.get("delimiter") or " ", n=4, expand=True, regex=False)
        for i in range(parts.shape[1]):
            df[f"{c}_{i + 1}"] = parts[i].astype(object)
    elif kind == "merge_columns":
        cols = _cols(df, p)
        name = p.get("new_name") or "_".join(cols)
        df[name] = df[cols].astype("string").fillna("").agg((p.get("delimiter") or " ").join, axis=1).astype(object)
    elif kind == "encode":
        for c in _cols(df, p):
            if p.get("method") == "onehot":
                if df[c].nunique() > 30:
                    raise ValueError("One-hot encoding is limited to 30 categories.")
                df = df.join(pd.get_dummies(df[c], prefix=c, dtype=int))
            else:
                codes = pd.factorize(df[c], sort=True)[0]
                df[f"{c}_code"] = pd.Series(codes, index=df.index).where(codes >= 0)
    elif kind in ("normalize", "math"):
        for c in _cols(df, p):
            n = to_numbers(df[c])
            method = p.get("method", "minmax" if kind == "normalize" else "log")
            if method == "minmax":
                span = n.max() - n.min()
                df[f"{c}_scaled"] = (n - n.min()) / span if span else 0.0
            elif method == "zscore":
                df[f"{c}_z"] = (n - n.mean()) / n.std()
            elif method == "log":
                df[f"{c}_log"] = np.log(n.where(n > 0))
            elif method == "sqrt":
                df[f"{c}_sqrt"] = np.sqrt(n.where(n >= 0))
            elif method == "square":
                df[f"{c}_squared"] = n ** 2
    elif kind == "aggregate":
        groups = _cols(df, p)
        value, how = p.get("value_column"), p.get("function", "sum")
        if value not in df.columns or how not in ("sum", "mean", "median", "min", "max", "count"):
            raise ValueError("Choose a value column and an aggregation.")
        if how != "count":
            df[value] = to_numbers(df[value])
        df = df.groupby(groups, dropna=False)[value].agg(how).reset_index(name=f"{how}_{value}")
    elif kind == "join":
        other = pd.read_json(io.StringIO(aux[p["dataset"]]), orient="split")
        key = p.get("key")
        if key not in df.columns or key not in other.columns:
            raise ValueError("The key column must exist in both datasets.")
        if other[key].duplicated().any():
            raise ValueError("The key must be unique in the dataset being joined.")
        df = df.merge(other, on=key, how="left", suffixes=("", "_joined"))
    else:
        raise ValueError(f"Unknown operation: {kind}")
    if df.empty or not len(df.columns):
        raise ValueError("This operation would remove all the data.")
    if len(df.columns) > MAX_COLS * 2:
        raise ValueError("Too many columns.")
    return df.reset_index(drop=True)


def replay(raw_df, ops, aux):
    df = raw_df
    for op in ops:
        df = apply_op(df, op, aux)
    return df
