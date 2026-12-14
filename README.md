# Customer Churn Intelligence & Retention System

**DEPI (Digital Egypt Pioneers Initiative) · Track: AI & Data Science · Capstone project**

A subscription streaming company loses customers without knowing who is about to leave or why.
This project predicts which active subscribers will cancel in the **next 90 days**, explains the
reasons behind each prediction, and gives the retention team a ranked list to act on, through a
dashboard, a REST API and a website.

It covers the full data-science workflow: a relational SQL database, SQL analysis, data cleaning with
automated validation, exploratory analysis, time-aware feature engineering, seven classification
models, MLflow experiment tracking, a FastAPI service, a Dash dashboard and the RetainLens website.

![Project infographic](infographic/infographic.png)

| | |
|---|---|
| Presentation | [presentation/](presentation/) |
| Infographic | [infographic/infographic.png](infographic/infographic.png) |
| Business report | [reports/final_report.md](reports/final_report.md) |
| Data dictionary | [docs/data_dictionary.md](docs/data_dictionary.md) |

## Team and work split

The work follows the project pipeline: each member owned one complete stage, from code to
explanation, and handed its output to the next stage.

| # | Member | Stage | Main files |
|---|---|---|---|
| 1 | **Ahmed Nour ELdin** | Data & SQL | `sql/schema.sql`, `src/generate_data.py`, `sql/analysis_queries.sql`, `src/run_sql.py`, `docs/data_dictionary.md` |
| 2 | **Youssef Mohamed El-Desouki** | Cleaning & EDA | `src/cleaning.py`, `notebooks/01_cleaning.ipynb`, `notebooks/02_eda.ipynb`, `reports/figures/` |
| 3 | **Mohamed Ibrahim Mahmoud El-Mawafi** | Machine learning | `src/features.py`, `src/train.py`, `notebooks/03_modeling.ipynb`, `outputs/model_comparison.csv` |
| 4 | **Youssef Ahmed Yahya Ahmed** | Product & serving | `src/track_mlflow.py`, `api/`, `dashboard/`, `web/index.html` |

### 1. Ahmed Nour ELdin: Data & SQL
- Designed the relational database: five tables (customers, subscriptions, transactions,
  support tickets, monthly usage) linked by `customer_id`, with keys and indexes.
- Built the month-by-month data generator for 20,000 customers (fixed seed, reproducible), including a
  3-5 month warning period before cancellation, two business events, and deliberate data-quality problems.
- Wrote 18 SQL analysis queries (CTEs, window functions, cohort and event analysis) and the shared
  `v_customer_status` view, and documented every column in the data dictionary.

### 2. Youssef Mohamed El-Desouki: Cleaning & EDA
- Found and fixed the data problems: impossible or missing ages (median by customer type plus a flag),
  inconsistent labels, duplicate payments, missing amounts, cancellations that end before they start,
  and negative support hours.
- Wrote 13 automatic validation checks that stop the pipeline if anything breaks; saved the clean tables
  back to the database.
- Ran the exploratory analysis: churn by contract, plan, segment and tenure, the effect of the price
  increase and the outage, and the key finding that viewing collapses 3-5 months before customers cancel.

### 3. Mohamed Ibrahim Mahmoud El-Mawafi: Machine learning
- Built quarterly customer snapshots with 34 features and a 90-day churn label, using only data
  available on the snapshot date (no leakage), with a time-based train / validation / test split.
- Trained, tuned and compared seven models: Logistic Regression, KNN, Decision Tree, SVM,
  Random Forest, Gradient Boosting and XGBoost. Chose XGBoost on validation PR-AUC.
- Set the decision threshold, created High / Medium / Low risk tiers and per-customer reasons, and
  estimated the business impact of a model-targeted retention campaign.

### 4. Youssef Ahmed Yahya Ahmed: Product & serving
- Logged every experiment in MLflow and registered the winning model as `churn-model@champion`.
- Built the FastAPI service (input validation, single and batch prediction, at-risk lists, model info).
- Built the Dash dashboard (overview, segments and retention, at-risk customers, model tabs) and the
  RetainLens website, where anyone can enter a customer's details and see whether they will stay or leave.

## Key results

| | |
|---|---|
| Customers analysed | 20,000 (2021-2025), 53% churned at some point |
| Early-warning signal | churners' viewing collapses **3-5 months before they cancel**; 3+ support tickets in 90 days = 94% churn |
| Strongest structural driver | contract type (monthly 75% vs annual 15% churn) |
| Business events found in the data | July 2024 price increase and March 2025 outage both caused churn spikes 3-5 months later |
| Chosen model | XGBoost, tested on an unseen later period |
| **Test accuracy** | **95.8%** (baseline "nobody churns": 91.2%), ROC-AUC 0.956, precision 89% |
| Riskiest 10% of customers | contain **78% of upcoming churners**, about **8x** a random 10% |
| Simulated retention campaign | model-targeted: **+$33K** net per quarter vs random targeting: no gain |

## Model comparison (out-of-time test set)

| Model | Valid PR-AUC | Test PR-AUC | Test ROC-AUC | Test accuracy | Precision | Recall | Churners in top 10% |
|---|---|---|---|---|---|---|---|
| **XGBoost** (chosen) | **0.854** | 0.823 | 0.956 | 95.8% | 89% | 61% | 78% |
| Gradient Boosting | 0.851 | 0.822 | 0.956 | 96.1% | 88% | 65% | 79% |
| Random Forest | 0.831 | 0.801 | 0.952 | 95.7% | 81% | 66% | 77% |
| Logistic Regression | 0.807 | 0.763 | 0.945 | 95.0% | 81% | 56% | 73% |
| Decision Tree | 0.770 | 0.746 | 0.941 | 95.1% | 77% | 64% | 75% |
| SVM (RBF) | 0.716 | 0.702 | 0.936 | 94.0% | 68% | 59% | 69% |
| KNN | 0.694 | 0.663 | 0.919 | 93.8% | 69% | 55% | 66% |
| *Always predict "stays"* | - | - | - | *91.2%* | - | *0%* | - |

The model is chosen on **validation** PR-AUC; the test period is only used to report results.
Accuracy is shown next to the "always stays" baseline because only ~9% of customers churn in a
90-day window.

![Model comparison](reports/figures/10_model_comparison.png)

## Approach and design decisions

- **Relational data.** Five tables (customers, subscriptions, transactions, support tickets, monthly
  usage) in SQLite, generated by a month-by-month simulation with realistic churn drivers, a warning
  period before cancellation, two business events, and deliberate data-quality problems.
  See [docs/data_dictionary.md](docs/data_dictionary.md).
- **SQL first.** 18 analysis queries (window functions, CTEs, cohort and event analysis) answer the
  business questions before any Python. See [sql/analysis_queries.sql](sql/analysis_queries.sql).
- **Cleaning with tests.** Every fix has a documented reason, and 13 automatic validation checks fail
  loudly if the data breaks.
- **Snapshot features, no leakage.** For each quarterly snapshot date, features use only data from
  before that date and the label is churn in the following 90 days. Fields that describe the future
  (subscription status, end date, cancellation tickets) are never used as inputs.
- **Time-based split.** Train on 12 snapshots (2022-06 to 2025-03), validate on 2025-06, test on
  2025-09, then score all active customers at 2025-12-31.
- **Honest metrics.** Accuracy is always reported next to the majority-class baseline, together with
  PR-AUC, precision, recall and recall in the top 10% (how a retention team actually uses the list).
- **Actionable output.** Each at-risk customer comes with plain-language reasons
  (e.g. "Monthly contract, Several tickets, Failed payment") for the retention conversation.

## RetainLens website

```bash
python -m uvicorn api.main:app --port 8765
```
Then open http://127.0.0.1:8765

Fill in a customer's contract, plan, viewing, support tickets and payments, press **Predict**, and
get **Will stay** or **Will leave** with the chance of cancelling in the next 90 days and the main
reasons. Two example buttons load a loyal customer and one who is drifting away.

![RetainLens](reports/figures/retainlens.png)

## Dashboard

`python dashboard/app.py` then open http://127.0.0.1:8050

| Tab | Contents |
|---|---|
| Overview | KPIs, monthly churn trend with events, churn by contract, plan, segment, channel |
| Segments & retention | segment x contract heatmap, Kaplan-Meier retention curves, churn by tenure, exit reasons |
| At-risk customers | ranked list of High / Medium risk customers with reasons, CSV download |
| Model | model comparison and feature importance |

All tabs react to the filter bar (customer type, region, channel, contract, plan).

![At-risk customers](reports/figures/dashboard_at_risk.png)

## Experiment tracking and model serving

**MLflow** - every model run is logged with its hyperparameters, validation and test metrics,
and the comparison tables; the winner is refit on the latest data and registered as
`churn-model` with the alias `champion`.

```bash
python src/track_mlflow.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000     # http://127.0.0.1:5000
```

**FastAPI** - a prediction service with automatic input validation and interactive docs.

```bash
python -m uvicorn api.main:app --port 8765                         # http://127.0.0.1:8765/docs
```

| Endpoint | What it returns |
|---|---|
| `GET /customers/{customer_id}` | churn probability, risk tier and reasons for an active customer (try `C17541`) |
| `GET /customers/at-risk?tier=High&limit=20` | the riskiest active customers |
| `POST /predict` | score one customer from their 34 features |
| `POST /predict/batch` | score up to 1,000 customers |
| `GET /model`, `GET /health` | model metadata and status |

To serve the model from the MLflow registry instead of the joblib file: `set MODEL_SOURCE=mlflow`.

## Project structure

```
churn-retention-system/
├── data/
│   ├── raw/                 generated CSVs (one per table)
│   └── processed/           clean tables + model datasets (created by the pipeline)
├── sql/
│   ├── schema.sql           table definitions, keys and indexes
│   └── analysis_queries.sql 18 business queries
├── src/
│   ├── generate_data.py     synthetic relational data + SQLite database
│   ├── run_sql.py           runs the SQL analysis, saves results
│   ├── cleaning.py          cleaning + 13 validation checks
│   ├── features.py          snapshot-based features and time split
│   ├── train.py             trains, tunes and compares 7 models; scores active customers
│   └── track_mlflow.py      logs all experiments and registers the champion model
├── notebooks/
│   ├── 01_cleaning.ipynb
│   ├── 02_eda.ipynb
│   └── 03_modeling.ipynb
├── dashboard/
│   ├── datastore.py         data layer (pure pandas)
│   └── app.py               Dash app
├── api/
│   ├── schemas.py           request / response models
│   ├── service.py           prediction logic
│   └── main.py              FastAPI app (also serves the website)
├── web/
│   └── index.html           RetainLens website (enter a customer, get stay / leave)
├── models/                  trained model (joblib)
├── outputs/                 SQL results, model comparison, predictions, feature importance
├── reports/
│   ├── final_report.md      business report
│   └── figures/             all charts and screenshots
├── docs/
│   └── data_dictionary.md
├── presentation/            project presentation (PowerPoint)
└── infographic/             one-slide project infographic
```

## How to run

Requires Python 3.11-3.13 (developed on 3.13, Windows).

```bash
git clone https://github.com/ahmed-nour77/Customer-Churn-Intelligence-Retention-System.git
cd Customer-Churn-Intelligence-Retention-System

python -m venv venv
venv\Scripts\activate            # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

python src/generate_data.py      # 1. create the database (data/churn.db)
python src/run_sql.py            # 2. SQL analysis      -> outputs/sql_results/
python src/cleaning.py           # 3. clean + validate  -> data/processed/
python src/features.py           # 4. snapshot features -> data/processed/model/
python src/train.py              # 5. train + compare   -> models/, outputs/predictions.csv
python src/track_mlflow.py       # 6. MLflow tracking + model registry
python dashboard/app.py          # 7. dashboard         -> http://127.0.0.1:8050
python -m uvicorn api.main:app --port 8765   # 8. website + API -> http://127.0.0.1:8765 (docs at /docs)
```

Run the notebooks in `notebooks/` in order for the full explanations and charts.
Everything is reproducible: the data generator uses a fixed seed. The trained model is already in
`models/`, so the website can run right after `pip install` (step 8), without steps 1-7.

## Libraries used

| Library | Used for |
|---|---|
| pandas, NumPy | data loading, cleaning and feature engineering |
| SQLite, SQLAlchemy | relational database and SQL queries from Python |
| Faker | realistic customer names in the generated data |
| scikit-learn | preprocessing pipelines, six of the seven models, metrics, calibration |
| XGBoost | the chosen model |
| Matplotlib, Seaborn | charts in the notebooks and the report |
| Plotly, Dash, Dash Bootstrap Components | the interactive dashboard |
| MLflow | experiment tracking and model registry |
| FastAPI, Uvicorn, Pydantic | the prediction API and the website server |
| joblib | saving and loading the trained model |
| Jupyter | the three analysis notebooks |

All versions are in `requirements.txt`.

## Limitations

- The data is synthetic. It was designed to behave like a real subscription business, including a
  warning period before customers cancel; results on real data would differ. For reference, similar
  models reach about 80% accuracy on the public IBM Telco churn dataset, which has no usage history.
- Business-impact numbers rely on assumed offer cost and success rate; a controlled pilot would
  measure the real effect.
