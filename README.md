# DataFlow AI  LIVE LINK :- https://dataflow-ai-adaw.onrender.com
Transform Raw Data into Actionable Insights. FastAPI + pandas/SciPy backend, single-page web UI, all 14 modules.


## Put it online (browser only, no commands)
1. Create a GitHub account and a new **private** repository. Choose "uploading an existing file" and drag in the *contents* of this folder.
2. Create a free database at neon.com and copy its connection string (starts with `postgresql://`).
3. At render.com: New > Blueprint > select the repository. Enter `DATABASE_URL` (from step 2). `OPENAI_API_KEY` is optional.
4. Wait for the build. Render shows your public URL.

To update: upload changed files to GitHub; Render redeploys. Without `DATABASE_URL` the app uses a local file that Render's free plan erases on every restart.

## Free-tier limits (checked December 2026; verify before the demo)
- Render free web service: sleeps after 15 minutes idle (about 1 minute to wake); 750 instance hours a month; limited memory, so keep demo files small. https://render.com/docs/free
- Neon free: 1 GB per project, 100 compute-unit hours a month. https://neon.com/faqs/managed-postgres-databases-free-tier
- OpenAI API: paid per use and separate from a ChatGPT subscription. Set a spending limit. Optional `OPENAI_MODEL` (default gpt-4o-mini; check it is still offered).

## Demonstration script (about 10 minutes)
Open the URL a few minutes early, then:
1. Home: click `retail_sales.csv`.
2. 01 enter a business problem and save. 02-04 show preview, profile, dictionary.
3. 05 show the quality score. 06 click One-click auto clean, then reopen 05 to compare.
4. 07 formula `[Revenue]-[Cost]`, new name `Profit`, Apply.
5. 08 add rule Quantity / range / `1,10` (finds the planted error).
6. 09-11 charts, KPIs, hypothesis tests. 12 filter by Region and dates.
7. 13 insights. 14 download PDF and DOCX.
Then try `hr_employees.csv` to show that sales KPIs are not invented.

## Run locally (optional, for developers)
    pip install -r requirements.txt -r requirements-dev.txt
    python -m pytest
    uvicorn app.main:app

## Known limitations
- The UI is plain JavaScript with Plotly, not React/TypeScript/Tailwind, so there is no build step.
- AI is an on-demand explanation in each module. Dictionary text, KPI suggestions, hypotheses and insights are rule-based.
- No user accounts: projects are tied to a private browser key. Do not upload confidential data.
- Limits: 10 MB upload, 200,000 rows, 200 columns, 20 projects per workspace, 50 operations per project. Only the first Excel sheet is read.
- Dates that are not year-first are read as day-month-year.
- One dashboard layout in light and dark; export is by browser print. Reports contain charts, not screenshots.
- No rate limiting and no antivirus scan. Files are validated by type, size and parsing.
- Not yet verified: a live Render/Neon deployment, the Docker build, and a real OpenAI call (tested with a simulated reply).
