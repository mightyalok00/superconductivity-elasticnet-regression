# Superconductivity Critical Temperature Prediction

<p align="center">
  <b>ElasticNet • Ridge • Lasso • Linear Regression • FastAPI • Render</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white" />
  <a href="https://superconductivity-elasticnet-regression.onrender.com/"><img src="https://img.shields.io/badge/Live%20API-Render-success?logo=render&logoColor=white" /></a>
  <a href="https://github.com/mightyalok00/superconductivity-elasticnet-regression/actions/workflows/api-ci.yml"><img src="https://github.com/mightyalok00/superconductivity-elasticnet-regression/actions/workflows/api-ci.yml/badge.svg" /></a>
  <img src="https://img.shields.io/badge/API-v1.2.0-5eead4" />
  <img src="https://img.shields.io/badge/Model-v1.0.0-60a5fa" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green.svg" />
</p>

A reproducible machine-learning project for predicting superconducting critical temperature from engineered material properties and elemental composition. The repository combines exploratory analysis, regularized regression, cross-validation, scientific interpretation, automated notebook execution, and a Railway-ready FastAPI service.

---

## Overview

| Item | Details |
|---|---|
| Dataset size | **21,263 materials** |
| Engineered predictors | **81** |
| Target | **`critical_temp`** |
| Models | Linear Regression, Ridge, Lasso, ElasticNet |
| Validation | 5-fold cross-validation + untouched test set |
| Additional experiment | Elemental composition from `unique_m.csv` |
| Analytical coverage | **16/16 questions answered** |
| API | FastAPI **v1.2.0** |
| Model artifact | ElasticNet **v1.0.0** |
| Deployment | [Live on Render](https://superconductivity-elasticnet-regression.onrender.com/) |
| CI | API tests + model artifact build |
| License | MIT |

---

## Key Results

| Metric / Finding | Result |
|---|---:|
| Mean critical temperature | **34.42 K** |
| Median critical temperature | **20.00 K** |
| Target skewness | **0.860** |
| IQR extreme values | **1** |
| Strongest positive correlation | `wtd_std_ThermalConductivity` ≈ **+0.721** |
| Strongest negative correlation | `wtd_mean_Valence` ≈ **-0.632** |
| Predictor pairs with `|r| ≥ 0.90` | **74** |
| Weighted means stronger than simple means | **7 / 8** groups |
| Linear Regression RMSE | **17.378 K** |
| Linear Regression R² | **0.738** |
| Ridge best alpha | **0.1** |
| Lasso zero coefficients | **0 / 81** |
| ElasticNet best alpha | **0.0001** |
| ElasticNet best `l1_ratio` | **0.9** |
| ElasticNet CV RMSE | **17.699 ± 0.257 K** |
| ElasticNet CV R² | **0.734 ± 0.006** |
| ElasticNet test RMSE | **17.387 K** |
| ElasticNet test R² | **0.737** |
| Elemental composition RMSE gain | **0.876 K improvement** |
| Elemental composition R² gain | **+0.0258** |

---

## Model Comparison

The project compares four linear and regularized regression approaches under the same train/test split and evaluation framework.

| Model | Interpretation |
|---|---|
| Linear Regression | Best test RMSE among the compared models |
| Ridge Regression | Nearly identical predictive performance; useful for stabilizing coefficients under multicollinearity |
| Lasso Regression | Cross-validation selected very weak regularization; no coefficients were reduced exactly to zero |
| ElasticNet Regression | Stable mixed L1/L2 regularization with interpretable coefficients |

> **Important:** the project reports the measured result rather than forcing ElasticNet to appear superior. Linear Regression achieved the lowest test RMSE in the comparison.

<p align="center">
  <img src="outputs/figures/q10_model_comparison.png" alt="Regression model comparison by test RMSE" width="760">
</p>

---

## Final ElasticNet Performance

| Metric | Value |
|---|---:|
| MAE | **13.210 K** |
| MSE | **302.295** |
| RMSE | **17.387 K** |
| R² | **0.737** |
| Residual mean | **-0.160 K** |
| Residual SD | **17.386 K** |

### 5-Fold Cross-Validation

| Metric | Mean ± SD |
|---|---:|
| RMSE | **17.699 ± 0.257 K** |
| R² | **0.734 ± 0.006** |

The low fold-to-fold variation indicates reasonably stable performance across validation folds.

### Actual vs Predicted

<p align="center">
  <img src="outputs/figures/q14_actual_vs_predicted.png" alt="Actual versus predicted superconducting critical temperature using ElasticNet" width="640">
</p>

### Residual Distribution

<p align="center">
  <img src="outputs/figures/q14_residuals.png" alt="ElasticNet residual distribution" width="760">
</p>

---

## Feature Interpretation

The strongest linear relationships with critical temperature include:

- **Positive:** `wtd_std_ThermalConductivity` at approximately **+0.721**
- **Negative:** `wtd_mean_Valence` at approximately **-0.632**

The dataset also contains **74 predictor pairs with |r| ≥ 0.90**, indicating substantial multicollinearity. This is a key reason for comparing Ridge, Lasso, and ElasticNet with ordinary Linear Regression.

Weighted property means show stronger absolute correlation than their unweighted equivalents in **7 of 8** matched property groups, suggesting that composition-aware weighting preserves useful predictive information.

> Correlation and coefficient magnitude are interpreted as model associations, not causal physical laws.

---

## Elemental Composition Experiment

Question 15 tests whether adding elemental-composition variables from `unique_m.csv` improves prediction beyond the engineered features in `train.csv`.

The result is positive:

- **RMSE improves by 0.876 K**
- **R² improves by +0.0258**

This indicates that raw elemental composition contributes predictive signal that is not fully represented by the engineered feature set.

---

## Scientific / R&D Interpretation

The highest-magnitude standardized ElasticNet coefficients include:

- `wtd_gmean_atomic_radius`
- `wtd_mean_atomic_radius`
- `entropy_fie`
- `wtd_mean_atomic_mass`
- `std_ElectronAffinity`
- `wtd_mean_FusionHeat`
- `entropy_Valence`
- `wtd_gmean_Valence`

A practical materials-screening workflow could use the model to:

1. generate or collect candidate materials,
2. compute the required engineered features,
3. predict critical temperature,
4. rank candidates by predicted potential,
5. apply scientific and manufacturing constraints,
6. prioritize promising candidates for laboratory validation,
7. incorporate new experimental outcomes into future model versions.

The model is intended as **decision support**, not as proof of causation or a replacement for experimental validation.

---

## Live Deployment

**Production API:** https://superconductivity-elasticnet-regression.onrender.com

| Resource | URL |
|---|---|
| Interactive Application | https://superconductivity-elasticnet-regression.onrender.com/ |
| Swagger API Docs | https://superconductivity-elasticnet-regression.onrender.com/docs |
| Health Check | https://superconductivity-elasticnet-regression.onrender.com/health |
| Model Information | https://superconductivity-elasticnet-regression.onrender.com/api/v1/model-info |
| Feature Schema | https://superconductivity-elasticnet-regression.onrender.com/api/v1/schema |
| Live Metrics | https://superconductivity-elasticnet-regression.onrender.com/api/v1/metrics |
| Sample Payload | https://superconductivity-elasticnet-regression.onrender.com/api/v1/sample |

The public demo runs on Render using the repository Dockerfile. The free instance may take a minute to wake after inactivity.

---

## Production API Capabilities

The deployed FastAPI application now includes:

- interactive single-material prediction,
- **Load Sample**, **Predict**, **Reset**, **Download JSON**, and **Copy Endpoint** buttons,
- top-10 per-prediction feature contribution explanations,
- browser-session prediction history,
- side-by-side material comparison,
- grouped feature reference with descriptions and training min/median/max,
- training-range / out-of-distribution risk scoring,
- downloadable sample CSV,
- ranked bulk CSV prediction with optional minimum-temperature filtering,
- model comparison cards and evaluation plots,
- live uptime / request / prediction counters,
- request IDs and response-time headers,
- structured request logging,
- dark/light theme toggle,
- custom favicon and 404 page,
- versioned `/api/v1` routes,
- saved model artifact + metadata,
- automated API tests and CI.

### Versioned API

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/v1/predict` | POST | Single prediction with OOD score and feature contributions |
| `/api/v1/compare` | POST | Compare two complete materials |
| `/api/v1/predict-batch` | POST | Ranked CSV predictions with optional temperature filter |
| `/api/v1/sample` | GET | Example JSON payload |
| `/api/v1/sample.csv` | GET | Downloadable example CSV |
| `/api/v1/samples` | GET | Multiple example materials |
| `/api/v1/schema` | GET | Grouped feature metadata and training ranges |
| `/api/v1/top-features` | GET | Highest-magnitude ElasticNet coefficients |
| `/api/v1/model-info` | GET | Model configuration and validated metrics |
| `/api/v1/metrics` | GET | Live uptime, request and prediction counters |
| `/api/v1/features` | GET | Ordered model feature list |

Legacy routes remain available where applicable for compatibility.

---

## Production Deployment

The repository is deployed as an interactive FastAPI application on Render.

### Runtime Architecture

At runtime the service:

1. starts Uvicorn on Render's injected `$PORT`,
2. exposes `/health` immediately for deployment health checks,
3. loads `outputs/models/elasticnet_v1.joblib` when predictions are requested,
4. validates the full 81-feature schema,
5. returns predictions, OOD risk, latency, request IDs, and feature-contribution explanations,
6. supports ranked bulk CSV scoring and two-material comparisons.

If the saved artifact is unavailable, the application can fit a fallback ElasticNet model from `data/raw/train.csv`.

### Optional Railway Configuration

~~~bash
uvicorn app:app --host 0.0.0.0 --port $PORT
~~~

The included `railway.json` configures:

- Railpack build,
- `/health` deployment health check,
- restart-on-failure behavior,
- up to 10 restart attempts.

### Quick API Test

~~~bash
curl https://superconductivity-elasticnet-regression.onrender.com/api/v1/model-info
~~~

For an interactive request, open the [live application](https://superconductivity-elasticnet-regression.onrender.com/) or [Swagger docs](https://superconductivity-elasticnet-regression.onrender.com/docs).

---

## Analytical Coverage

The notebook answers all 16 structured project questions and includes an explicit conclusion after each section.

| # | Analysis Area | Status |
|---:|---|:---:|
| 1 | Target distribution, skewness, extreme values | Complete |
| 2 | Strongest positive and negative relationships | Complete |
| 3 | Multicollinearity | Complete |
| 4 | Weighted vs unweighted features | Complete |
| 5 | Number of elements vs critical temperature | Complete |
| 6 | Physical-property importance | Complete |
| 7 | Linear Regression baseline | Complete |
| 8 | Ridge vs Linear Regression | Complete |
| 9 | Lasso feature shrinkage | Complete |
| 10 | ElasticNet vs other models | Complete |
| 11 | Best `alpha` and `l1_ratio` | Complete |
| 12 | 5-fold CV stability | Complete |
| 13 | Positive / negative ElasticNet coefficients | Complete |
| 14 | Test metrics + residual analysis | Complete |
| 15 | Elemental-composition experiment | Complete |
| 16 | Scientific / R&D interpretation | Complete |

- [View all 16 questions](docs/16_questions.md)
- [Read the detailed results and interpretation](docs/RESULTS_AND_INTERPRETATION.md)

---

## Project Structure

~~~text
superconductivity-elasticnet-regression/
├── .github/
│   └── workflows/
│       ├── api-ci.yml
│       ├── execute-notebook.yml
│       └── generate-readme-figures.yml
├── data/
│   └── raw/
│       ├── train.csv
│       └── unique_m.csv
├── docs/
│   ├── 16_questions.md
│   ├── ARCHITECTURE.md
│   ├── DATA_CARD.md
│   ├── MODEL_CARD.md
│   └── RESULTS_AND_INTERPRETATION.md
├── notebooks/
│   └── Superconductivity_ElasticNet_16_Questions.ipynb
├── outputs/
│   ├── figures/
│   │   ├── q10_model_comparison.png
│   │   ├── q14_actual_vs_predicted.png
│   │   └── q14_residuals.png
│   ├── models/
│   │   ├── elasticnet_v1.joblib
│   │   └── model_metadata.json
│   └── reports/
│       └── final_summary.json
├── scripts/
│   ├── check_input_drift.py
│   ├── generate_readme_figures.py
│   ├── load_test.py
│   └── train_deployment_model.py
├── src/
│   ├── data_loader.py
│   ├── evaluation.py
│   └── modeling.py
├── tests/
│   ├── test_api.py
│   └── test_config.py
├── .dockerignore
├── .env.example
├── app.py
├── config.py
├── Dockerfile
├── Procfile
├── pyproject.toml
├── railway.json
├── requirements-api.txt
├── requirements.txt
├── run_analysis.py
├── CHANGELOG.md
├── LICENSE
└── README.md
~~~

---

## Local Setup

### Clone

~~~bash
git clone https://github.com/mightyalok00/superconductivity-elasticnet-regression.git
cd superconductivity-elasticnet-regression
~~~

### Create a virtual environment

~~~bash
python -m venv .venv
~~~

**Windows**

~~~bash
.venv\Scripts\activate
~~~

**macOS / Linux**

~~~bash
source .venv/bin/activate
~~~

### Install dependencies

~~~bash
pip install -r requirements.txt
~~~

### Run the API locally

~~~bash
uvicorn app:app --reload
~~~

Open:

~~~text
http://127.0.0.1:8000
http://127.0.0.1:8000/docs
~~~

### Run the notebook

Open:

~~~text
notebooks/Superconductivity_ElasticNet_16_Questions.ipynb
~~~

Or run:

~~~bash
python run_analysis.py
~~~

---

## ML Engineering

The repository now includes production-oriented engineering support in addition to the modeling notebook and live FastAPI application.

### Containerization

Build the API locally with Docker:

~~~bash
docker build -t superconductivity-api .
docker run --rm -p 8000:8000 superconductivity-api
~~~

The image uses the lean `requirements-api.txt` runtime dependency set, runs as a non-root user, exposes port 8000, and includes a Docker health check.

### Environment Configuration

Runtime settings are managed through `pydantic-settings` in `config.py`.

Copy the example configuration when local overrides are needed:

~~~bash
cp .env.example .env
~~~

Environment variables use the `SC_` prefix. Examples include:

~~~text
SC_APP_ENV=production
SC_CORS_ORIGINS=*
SC_ENABLE_RATE_LIMIT=false
SC_REQUESTS_PER_MINUTE=120
SC_REQUIRE_API_KEY=false
SC_API_KEY=replace-me
~~~

Rate limiting and API-key protection are intentionally disabled by default for the public portfolio demo and can be enabled through environment variables.

### Quality Gates

The API CI workflow verifies:

- Python source compilation,
- Ruff undefined-name / unused-import checks,
- deployment-model artifact generation,
- expanded FastAPI regression tests,
- coverage reporting,
- Docker image build,
- model metadata regeneration.

### Lightweight Monitoring Utilities

Check candidate-data mean shift against training statistics:

~~~bash
python scripts/check_input_drift.py path/to/new_candidates.csv
~~~

Run a small HTTP load/smoke test:

~~~bash
python scripts/load_test.py --url http://127.0.0.1:8000/health --requests 50 --concurrency 5
~~~

The drift checker is intentionally lightweight. It reports standardized mean shifts and should not be treated as a full production monitoring platform.

---

## Reproducibility

The repository includes GitHub Actions workflows for:

- validating the FastAPI application with automated tests,
- rebuilding and committing the deployment model artifact,
- executing the analysis notebook,
- regenerating README figures,
- committing generated analysis artifacts.

The modeling and deployment workflows use:

- fixed random state,
- consistent train/test splitting,
- scaling inside scikit-learn pipelines,
- GridSearchCV,
- 5-fold cross-validation,
- untouched final test evaluation,
- versioned model metadata,
- API regression tests before deployment.

---

## Technology Stack

- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Jupyter Notebook
- FastAPI
- Uvicorn
- Pydantic Settings
- Pytest / pytest-cov
- Ruff
- Docker
- GitHub Actions
- Render (public demo) and Railway (optional configuration)

---

## Limitations

- Correlation does not establish causation.
- Linear models may miss nonlinear interactions between material properties.
- Highly correlated predictors complicate coefficient-level interpretation.
- Some higher element-count groups contain relatively few observations.
- Dataset performance does not guarantee performance on unseen material families.
- Real scientific use requires independent data and laboratory validation.

---

## Future Work

- add a nonlinear benchmark such as Random Forest or Gradient Boosting,
- add SHAP-based explanations as an optional advanced interpretation layer,
- evaluate the model on an independent superconductivity dataset,
- add dedicated experiment tracking,
- add a stronger statistical drift-monitoring workflow if new production data becomes available,
- add deployment-time latency thresholds to CI,
- enable authentication/rate limiting if public usage grows substantially.

---

## Author

**Alok Agarwal**

SEO & Digital Marketing professional transitioning into **Data Science, AI and Machine Learning**, with a focus on practical analytics, reproducible ML workflows, model interpretation, and deployable applications.

[GitHub Profile](https://github.com/mightyalok00) · [LinkedIn](https://www.linkedin.com/in/alok-agarwal-seo-ai-ml/) · [Live ML App](https://superconductivity-elasticnet-regression.onrender.com/)

---

## Project Documentation

- [Model Card](docs/MODEL_CARD.md)
- [Data Card](docs/DATA_CARD.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Results & Interpretation](docs/RESULTS_AND_INTERPRETATION.md)
- [Changelog](CHANGELOG.md)

---

## License

The source code and project documentation are released under the [MIT License](LICENSE).

The included UCI Superconductivity dataset is third-party data and is not relicensed by this repository. Dataset reuse should follow the terms and attribution requirements of its original source.
