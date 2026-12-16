"""Creates the synthetic demo datasets (run once). Data is invented and contains deliberate errors."""
from pathlib import Path
import numpy as np, pandas as pd
here = Path(__file__).parent
r = np.random.default_rng(42)
n = 600
region = r.choice(["North", "South", "East", "West"], n, p=[.35, .25, .2, .2])
product = r.choice(["Laptop", "Phone", "Tablet", "Monitor"], n)
price = pd.Series(product).map({"Laptop": 55000, "Phone": 22000, "Tablet": 30000, "Monitor": 12000}).to_numpy()
qty = r.integers(1, 8, n)
revenue = (price * qty * r.normal(1, .08, n)).round(2)
df = pd.DataFrame({"Order_ID": [f"ORD{i:05d}" for i in range(n)],
    "Order_Date": (pd.Timestamp("2025-01-01") + pd.to_timedelta(r.integers(0, 365, n), "D")).strftime("%Y-%m-%d"),
    "Customer_ID": [f"C{i:03d}" for i in r.integers(1, 220, n)], "Region": region, "Product": product,
    "Channel": r.choice(["Online", "Store"], n), "Quantity": qty, "Revenue": revenue,
    "Cost": (revenue * r.uniform(.65, .85, n)).round(2), "Returned": r.choice(["No", "Yes"], n, p=[.92, .08])})
df.loc[r.choice(n, 25, False), "Revenue"] = np.nan
df.loc[r.choice(n, 18, False), "Region"] = None
for i in r.choice(n, 30, False):
    if isinstance(df.at[i, "Region"], str):
        df.at[i, "Region"] = f"  {df.at[i, 'Region'].lower()} "
df.loc[r.choice(n, 6, False), "Order_Date"] = "31-31-2025"
df.loc[5, "Quantity"] = 90
pd.concat([df, df.sample(12, random_state=1)]).to_csv(here / "retail_sales.csv", index=False)
m = 300
dept = r.choice(["Engineering", "Sales", "HR"], m)
exp = r.integers(0, 20, m)
pd.DataFrame({"Employee_ID": [f"E{i:04d}" for i in range(m)], "Department": dept,
    "Gender": r.choice(["Female", "Male"], m), "Experience_Years": exp,
    "Salary": (400000 + exp * 60000 + (dept == "Engineering") * 250000 + r.normal(0, 90000, m)).round(0),
    "Performance_Score": r.integers(1, 6, m), "Attrition": r.choice(["No", "Yes"], m, p=[.84, .16])}
).to_csv(here / "hr_employees.csv", index=False)
