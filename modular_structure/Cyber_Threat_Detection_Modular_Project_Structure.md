# Cyber Threat Detection Platform — Modular Project Structure

## Learning Detection Delays: A Predictive Framework for Cyber Threat Identification

**Development blueprint** for a structured-data machine learning regression application. The machine learning workflow is developed and evaluated independently in Jupyter notebooks. Reusable Python modules organize data processing, training, evaluation and explainability. A selected preprocessing-and-regression pipeline can then be exposed through a FastAPI backend and consumed by a web frontend.

> **Prediction objective:** Estimate the number of hours between an initial compromise and the first identification of a threat, using only information that is available at the defined prediction point.
>
> **Important design condition:** Before deployment, confirm that every input feature is genuinely available at that prediction point. Features recorded only after detection or after incident progression must not be sent to the model.

---

# 1. Root project structure

```text
cyber-threat-detection-platform/
│
├── machine_learning/
├── backend/
├── frontend/
├── database/
├── deployment/
├── documentation/
│   ├── project_documentation.md
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── feature_contract.md
│   ├── api_documentation.md
│   ├── database_design.md
│   ├── model_card.md
│   ├── deployment_guide.md
│   └── user_manual.md
│
├── docker-compose.yml
├── .env.example
├── .gitignore
├── README.md
└── .github/
    └── workflows/
        ├── ml_ci.yml
        ├── backend_ci.yml
        ├── frontend_ci.yml
        └── deployment.yml
```

**Technology stack:** Python, Pandas, NumPy, scikit-learn, LightGBM, Matplotlib, Seaborn, SHAP, Joblib, FastAPI, Pydantic, SQLAlchemy, PostgreSQL, HTML5, CSS3, vanilla JavaScript, Chart.js, Pytest, Playwright, Docker and Nginx.

The web application, API, database and deployment folders represent the proposed application layer around the existing machine learning work. They can be implemented after the offline model pipeline is stable.

---

# 2. Machine Learning modular structure

The machine learning workspace contains the dataset, notebooks, reusable source modules, model artifacts, evaluation outputs and tests.

```text
machine_learning/
│
├── datasets/
│   ├── raw/
│   │   └── Cyber_06 (1).csv
│   │
│   ├── processed/
│   │   ├── cleaned_cyber_incidents.csv
│   │   └── selected_features.csv
│   │
│   ├── split/
│   │   ├── X_train.csv
│   │   ├── X_test.csv
│   │   ├── y_train.csv
│   │   └── y_test.csv
│   │
│   └── data_dictionary.csv
│
└── notebooks/
    ├── 01_data_understanding.ipynb
    ├── 02_exploratory_data_analysis.ipynb
    ├── 03_data_validation_and_cleaning.ipynb
    ├── 04_feature_analysis_and_selection.ipynb
    ├── 05_data_preprocessing.ipynb
    ├── 06_chronological_data_splitting.ipynb
    ├── 07_linear_regression.ipynb
    ├── 08_random_forest_regression.ipynb
    ├── 09_xgboost_regression.ipynb
    ├── 10_lightgbm_regression.ipynb
    ├── 11_catboost_regression.ipynb
    ├── 12_model_comparison.ipynb
    ├── 13_hyperparameter_tuning.ipynb
    ├── 14_final_model_evaluation.ipynb
    ├── 15_shap_explainability.ipynb
    └── 16_final_model_export.ipynb
```

## 2.1 Machine Learning source modules

Reusable Python modules keep each stage independent and make the notebook workflow easier to maintain.

```text
machine_learning/
└── src/
    ├── __init__.py
    ├── config.py
    ├── data_loader.py
    ├── data_validation.py
    ├── data_cleaning.py
    ├── exploratory_analysis.py
    ├── feature_selection.py
    ├── leakage_checks.py
    ├── preprocessing.py
    ├── data_splitting.py
    ├── model_training.py
    ├── model_evaluation.py
    ├── model_comparison.py
    ├── hyperparameter_tuning.py
    ├── explainability.py
    ├── model_export.py
    └── prediction.py
```

### Responsibilities of the source modules

| Module | Responsibility |
|---|---|
| `config.py` | Store project paths, target-column name and shared configuration. |
| `data_loader.py` | Load the source CSV dataset. |
| `data_validation.py` | Check schema, missing values, duplicates, data types and invalid values. |
| `data_cleaning.py` | Apply approved cleaning and data-type conversion steps. |
| `exploratory_analysis.py` | Generate reusable descriptive statistics and EDA plots. |
| `feature_selection.py` | Maintain the approved model input feature list. |
| `leakage_checks.py` | Check that input variables do not reveal the target or use post-detection information. |
| `preprocessing.py` | Build and apply the numerical and categorical preprocessing pipeline. |
| `data_splitting.py` | Create chronological training and test partitions. |
| `model_training.py` | Train candidate regression algorithms. |
| `model_evaluation.py` | Calculate regression metrics and create evaluation plots. |
| `model_comparison.py` | Compare candidate models using consistent evaluation data and metrics. |
| `hyperparameter_tuning.py` | Tune the selected candidate using training data only. |
| `explainability.py` | Generate feature-importance and SHAP explanations. |
| `model_export.py` | Save the selected fitted preprocessing-and-model pipeline and metadata. |
| `prediction.py` | Validate new input data and return predicted detection-delay hours. |

## 2.2 Machine Learning outputs and tests

Candidate models and experiment outputs remain separate from the approved production pipeline.

```text
machine_learning/
├── artifacts/
│   ├── candidates/
│   │   ├── linear_regression.joblib
│   │   ├── random_forest.joblib
│   │   ├── xgboost.joblib
│   │   ├── lightgbm.joblib
│   │   └── catboost.joblib
│   │
│   └── production/
│       ├── detection_delay_pipeline.joblib
│       ├── feature_schema.json
│       ├── model_metadata.json
│       └── model_metrics.json
│
├── evaluation/
│   ├── reports/
│   │   ├── data_quality_report.csv
│   │   ├── model_comparison.csv
│   │   └── final_regression_report.json
│   │
│   ├── regression_metrics/
│   ├── actual_vs_predicted/
│   ├── residual_plots/
│   ├── feature_importance/
│   └── shap_explanations/
│
└── tests/
    ├── test_data_loader.py
    ├── test_data_validation.py
    ├── test_preprocessing.py
    ├── test_leakage_checks.py
    ├── test_model_loading.py
    └── test_prediction.py
```

**Model-development rules**

1. Use the same chronological split for candidate-model comparisons.
2. Fit preprocessing steps on training data only; apply the fitted transformer to validation and test data.
3. Perform cross-validation and hyperparameter tuning using training data only.
4. Keep the test set untouched until final model evaluation.
5. Evaluate regression performance using MAE, MSE, RMSE and R².
6. Compare the tuned model with the original model using the same held-out test set.
7. Export the fitted preprocessing steps together with the selected model so inference uses the same transformations.
8. Record the model version, feature list, training period and evaluation metrics.

---

# 3. Backend modular structure

The backend provides a controlled API for receiving incident information, validating model inputs and returning the predicted detection delay.

```text
backend/
├── .vscode/
│   ├── settings.json
│   └── launch.json
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   │
│   ├── api/
│   ├── config/
│   ├── core/
│   ├── db/
│   ├── middleware/
│   ├── models/
│   ├── repositories/
│   ├── schemas/
│   ├── services/
│   └── utils/
│
├── artifacts/
│   └── ml/
│       ├── detection_delay_pipeline.joblib
│       ├── feature_schema.json
│       ├── model_metadata.json
│       └── model_metrics.json
│
├── migrations/
│   ├── versions/
│   ├── env.py
│   └── script.py.mako
│
├── scripts/
│   ├── register_model.py
│   └── verify_model.py
│
├── logs/
│   └── .gitkeep
│
├── tests/
├── .env.example
├── .gitignore
├── alembic.ini
├── requirements.txt
├── pytest.ini
├── Dockerfile
└── README.md
```

Use `.env` only for local secrets and configuration; do not commit it. Commit `.env.example` with placeholder values. The production model artifacts are copied from the machine learning production folder during a controlled release.

## 3.1 Backend API, configuration and core

API endpoints define the HTTP interface. Configuration stores environment-specific settings. Core modules load the model and perform inference.

```text
backend/app/
└── api/
    ├── __init__.py
    ├── dependencies.py
    └── v1/
        ├── __init__.py
        ├── router.py
        └── endpoints/
            ├── __init__.py
            ├── predictions.py
            ├── incidents.py
            ├── analytics.py
            ├── model_info.py
            └── health.py
```

```text
backend/app/
├── config/
│   ├── __init__.py
│   ├── settings.py
│   ├── database_config.py
│   └── ml_config.py
│
└── core/
    ├── __init__.py
    ├── exceptions.py
    ├── constants.py
    ├── logging.py
    └── ml/
        ├── __init__.py
        ├── model_loader.py
        ├── input_validator.py
        ├── feature_builder.py
        ├── predictor.py
        └── explainability.py
```

## 3.2 Backend database, middleware and models

Database modules manage connections and sessions. Middleware handles common HTTP concerns. ORM models represent stored incidents, predictions and model versions.

```text
backend/app/
├── db/
│   ├── __init__.py
│   ├── base.py
│   ├── session.py
│   ├── connection.py
│   └── init_db.py
│
├── middleware/
│   ├── __init__.py
│   ├── cors.py
│   ├── error_handler.py
│   ├── request_logging.py
│   ├── rate_limiter.py
│   └── request_id.py
│
└── models/
    ├── __init__.py
    ├── base_model.py
    ├── incident.py
    ├── prediction.py
    ├── prediction_explanation.py
    └── model_version.py
```

## 3.3 Backend repositories

Repositories handle database operations and keep persistence logic separate from prediction logic.

```text
backend/app/
└── repositories/
    ├── __init__.py
    ├── base_repository.py
    ├── incident_repository.py
    ├── prediction_repository.py
    └── model_repository.py
```

## 3.4 Backend schemas and services

Pydantic schemas define request and response contracts. Services implement application logic and coordinate model inference and data storage.

```text
backend/app/
├── schemas/
│   ├── __init__.py
│   ├── common_schema.py
│   ├── incident_schema.py
│   ├── prediction_schema.py
│   ├── analytics_schema.py
│   └── model_schema.py
│
└── services/
    ├── __init__.py
    ├── incident_service.py
    ├── prediction_service.py
    ├── analytics_service.py
    └── model_service.py
```

## 3.5 Backend utilities and tests

```text
backend/app/
└── utils/
    ├── __init__.py
    ├── validators.py
    ├── date_utils.py
    ├── response_utils.py
    └── export_utils.py

backend/tests/
├── conftest.py
├── unit/
│   ├── test_input_validator.py
│   ├── test_prediction_service.py
│   ├── test_model_loader.py
│   └── test_incident_service.py
└── integration/
    ├── test_prediction_api.py
    ├── test_incident_api.py
    └── test_database.py
```

**Backend layering rule:** API → schema and service → repository → ORM and database. The prediction service invokes `core/ml/`. Repository modules must not contain model-training logic or make security-risk decisions.

---

# 4. Frontend modular structure

A modular frontend can provide a form for entering incident characteristics and a results view for the estimated detection delay. The proposed frontend uses HTML5, CSS3 and vanilla JavaScript.

```text
frontend/
├── index.html
├── pages/
├── components/
│   ├── navbar.html
│   ├── sidebar.html
│   ├── footer.html
│   ├── loading-spinner.html
│   ├── notification-panel.html
│   ├── error-state.html
│   └── status-badge.html
│
├── assets/
│   ├── css/
│   ├── js/
│   ├── icons/
│   ├── fonts/
│   ├── images/
│   └── vendor/
│       └── chart.min.js
│
├── tests/
│   ├── unit/
│   └── e2e/
│
├── package.json
├── playwright.config.js
├── nginx.conf
├── Dockerfile
├── .gitignore
└── README.md
```

The frontend uses a shared API client, reusable UI components and page-specific JavaScript modules. The frontend must display API validation errors and inference failures clearly.

## 4.1 Frontend HTML pages

```text
frontend/pages/
├── dashboard/
│   ├── overview.html
│   └── detection-delay-dashboard.html
│
├── incidents/
│   ├── incident-list.html
│   ├── incident-input.html
│   └── incident-details.html
│
├── predictions/
│   ├── prediction-form.html
│   ├── prediction-result.html
│   └── prediction-history.html
│
├── analytics/
│   ├── detection-delay-analysis.html
│   ├── threat-type-analysis.html
│   └── model-performance.html
│
├── reports/
│   └── reports.html
│
└── errors/
    ├── 404.html
    └── 500.html
```

## 4.2 Frontend CSS structure

```text
frontend/assets/css/
├── base/
│   ├── reset.css
│   ├── variables.css
│   ├── typography.css
│   └── global.css
│
├── layout/
│   ├── layout.css
│   ├── navbar.css
│   ├── sidebar.css
│   └── grid.css
│
├── components/
│   ├── buttons.css
│   ├── cards.css
│   ├── forms.css
│   ├── tables.css
│   ├── alerts.css
│   ├── charts.css
│   └── loader.css
│
├── pages/
│   ├── dashboard.css
│   ├── incidents.css
│   ├── predictions.css
│   ├── analytics.css
│   └── reports.css
│
└── responsive.css
```

## 4.3 Frontend JavaScript: configuration and services

Centralize HTTP communication in the API client. Page services call the corresponding backend endpoints.

```text
frontend/assets/js/
├── config/
│   ├── config.js
│   ├── endpoints.js
│   └── constants.js
│
├── core/
│   ├── app.js
│   ├── api-client.js
│   └── error-handler.js
│
├── services/
│   ├── incident-service.js
│   ├── prediction-service.js
│   ├── analytics-service.js
│   └── report-service.js
│
├── modules/
│   ├── dashboard/
│   │   └── dashboard.js
│   ├── incidents/
│   │   ├── incident-list.js
│   │   └── incident-form.js
│   ├── predictions/
│   │   ├── prediction-form.js
│   │   ├── prediction-result.js
│   │   └── prediction-history.js
│   ├── analytics/
│   │   ├── detection-delay-analysis.js
│   │   └── model-performance.js
│   └── reports/
│       └── report-generator.js
│
├── components/
│   ├── component-loader.js
│   ├── navbar.js
│   ├── sidebar.js
│   ├── modal.js
│   ├── data-table.js
│   ├── toast.js
│   └── loader.js
│
├── charts/
│   ├── chart-config.js
│   ├── detection-delay-chart.js
│   ├── threat-type-chart.js
│   └── model-performance-chart.js
│
└── utils/
    ├── validators.js
    ├── formatters.js
    ├── dom-utils.js
    └── export-utils.js
```

Display the predicted delay with the unit **hours**. Label it as a model estimate, not a confirmed detection time or guaranteed outcome. Never display a fabricated prediction when the API or model is unavailable.

---

# 5. Database and deployment structure

The database stores application records and prediction history. The original training dataset remains in the machine learning workspace and should not be copied into the application database unless there is a defined operational need.

```text
database/
├── schema.sql
├── seed_data.sql
├── indexes.sql
├── README.md
│
├── views/
│   ├── incident_summary_view.sql
│   ├── prediction_history_view.sql
│   └── model_performance_view.sql
│
└── queries/
    ├── incident_queries.sql
    ├── prediction_queries.sql
    └── analytics_queries.sql
```

```text
deployment/
├── nginx/
│   ├── nginx.conf
│   └── default.conf
│
├── docker/
│   ├── docker-compose.dev.yml
│   └── docker-compose.prod.yml
│
└── scripts/
    ├── deploy.sh
    ├── startup.sh
    ├── shutdown.sh
    ├── backup_database.sh
    ├── restore_database.sh
    ├── deploy_model.sh
    └── health_check.sh
```

Database migrations should be the authoritative schema history if Alembic is used. Deployment should keep model artifacts versioned and make it possible to identify which model generated each prediction.

---

# 6. Feature contract and prediction-time safeguards

## 6.1 Target variable

| Item | Definition |
|---|---|
| Prediction task | Regression |
| Target column | `time_to_detection_hours` |
| Target meaning | Elapsed hours from initial compromise to first threat identification |
| Prediction output | Estimated detection delay in hours |

## 6.2 Current selected model input features

The current machine learning workflow uses the following 27 selected features:

**Threat and attack characteristics**

- `threat_type`
- `threat_actor_sophistication`
- `initial_access_vector`
- `is_targeted_attack`
- `is_zero_day`
- `num_affected_hosts`
- `obfuscation_technique_count`
- `stealth_score`
- `uses_encrypted_c2`
- `uses_living_off_the_land`
- `mimics_legitimate_traffic`
- `anti_forensics_used`
- `targeted_asset_criticality`
- `threat_intel_ioc_match`

**Security operations and organisational readiness**

- `soc_analyst_count`
- `soc_shift_coverage`
- `alert_fatigue_score`
- `mean_daily_alerts`
- `has_threat_hunting_team`

**Security tooling and coverage**

- `siem_deployed`
- `edr_deployed`
- `ndr_deployed`
- `ueba_deployed`
- `soar_deployed`
- `endpoint_monitoring_coverage_pct`
- `log_retention_days`
- `patch_compliance_pct`

This is the current analytical feature list. It must be reviewed against the real operational prediction point before it becomes the API input contract.

## 6.3 Leakage exclusions

The current workflow excludes these columns from model inputs:

- `incident_id`
- `org_id`
- `incident_date`
- `attack_stage_at_detection`
- `lateral_movement_before_detection`
- `data_staged_pre_detection`
- `time_to_detection_hours` (the target)

Identifiers and the target are not model predictors. Date is used to establish chronological splitting, not as a model input in the current feature set. Variables describing events that occur before detection require careful review: their names alone do not prove that they are available at the intended prediction time.

**Required validation before deployment:** Define the exact prediction moment (for example, when an incident is first reported or when initial compromise is suspected). For every feature, document its source, collection time and availability at that moment. Remove or redesign any feature that is only known after detection or after later incident investigation. The production `feature_schema.json` must contain only approved prediction-time inputs.

---

# 7. Integration and implementation workflow

## 7.1 Offline machine learning workflow

```text
Raw dataset
    ↓
Data loading and validation
    ↓
Exploratory data analysis
    ↓
Feature review and leakage checks
    ↓
Preprocessing
    ↓
Chronological train-test split
    ↓
Candidate regression model training
    ↓
Model comparison
    ↓
Hyperparameter tuning
    ↓
Final test evaluation
    ↓
SHAP explainability
    ↓
Export selected preprocessing-and-model pipeline
```

## 7.2 Online prediction workflow

```text
User enters incident characteristics
    ↓
Frontend validates required fields
    ↓
Frontend API client sends prediction request
    ↓
FastAPI endpoint validates request schema
    ↓
Prediction service checks the approved feature contract
    ↓
Preprocessing-and-model pipeline generates prediction
    ↓
Prediction service returns estimated hours
    ↓
Backend stores prediction and model version (if persistence is enabled)
    ↓
Frontend displays the estimated detection delay
```

## 7.3 Implementation phases

1. **Machine learning modularisation:** Move the existing notebook logic into reusable source modules while preserving the validated workflow.
2. **Pipeline verification:** Confirm that the saved preprocessing and model pipeline reproduces the notebook's predictions.
3. **Prediction-time feature audit:** Verify that all 27 candidate inputs are available at the intended prediction moment; revise the feature contract if necessary.
4. **Backend development:** Build the FastAPI request schema, model loader, prediction service and prediction endpoint.
5. **Frontend development:** Build the incident input form, prediction result page and relevant analytics views.
6. **Database integration:** Add incident and prediction-history storage if required by the application.
7. **Testing:** Test input validation, preprocessing consistency, model loading, API responses and frontend error handling.
8. **Deployment:** Package the approved model and application services, configure environment variables and verify health checks.

The model should load once during backend startup rather than being reloaded for every request. Store the model version with each prediction. If inference fails, return an explicit error instead of a default or fabricated estimate.

---

# 8. Project documentation and maintenance

Keep the following documents updated as the project evolves:

| Document | Purpose |
|---|---|
| `project_documentation.md` | Problem statement, objectives, scope and overall workflow. |
| `architecture.md` | Machine learning, backend, frontend and deployment architecture. |
| `data_dictionary.md` | Dataset columns, data types and descriptions. |
| `feature_contract.md` | Approved model inputs, types, constraints and prediction-time availability. |
| `api_documentation.md` | Prediction endpoint, request schema and response format. |
| `database_design.md` | Tables, relationships and indexes. |
| `model_card.md` | Model purpose, training data, evaluation, limitations and intended use. |
| `deployment_guide.md` | Environment setup, artifact release and deployment steps. |
| `user_manual.md` | Instructions for entering incident information and reading predictions. |

---

**Document status:** Proposed modular directory and application architecture based on the current Cyber Threat Detection regression project. It is a development blueprint, not a statement that every listed module or application layer has already been implemented. Confirm the prediction-time feature contract before exposing the model for operational use.
