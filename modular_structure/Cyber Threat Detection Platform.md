# Cyber Threat Detection Platform

## Updated Machine Learning Structure

```text
cyber-threat-detection-platform/
│
├── machine_learning/
│   │
│   ├── datasets/
│   │   ├── raw/
│   │   │   └── Cyber_06 (1).csv
│   │   ├── processed/
│   │   └── data_dictionary.csv
│   │
│   ├── notebooks/
│   │   ├── 01_data_understanding.ipynb
│   │   ├── 02_exploratory_data_analysis.ipynb
│   │   ├── 03_data_validation_and_cleaning.ipynb
│   │   ├── 04_feature_analysis_and_selection.ipynb
│   │   ├── 05_data_preprocessing.ipynb
│   │   ├── 06_model_training.ipynb
│   │   ├── 07_hyperparameter_tuning.ipynb
│   │   ├── 08_shap_explainability.ipynb
│   │   └── 09_final_model_export.ipynb
│   │
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── data_loader.py
│   │   ├── data_validation.py
│   │   ├── data_cleaning.py
│   │   ├── exploratory_analysis.py
│   │   ├── feature_selection.py
│   │   ├── preprocessing.py
│   │   ├── model_training.py
│   │   ├── hyperparameter_tuning.py
│   │   ├── model_evaluation.py
│   │   ├── explainability.py
│   │   ├── model_export.py
│   │   └── prediction.py
│   │
│   ├── artifacts/
│   │   └── production/
│   │       ├── detection_delay_pipeline.joblib
│   │       ├── feature_schema.json
│   │       ├── model_metadata.json
│   │       └── model_metrics.json
│   │
│   └── evaluation/
│       └── regression_metrics/
│           └── model_metrics.csv
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   ├── dependencies.py
│   │   │   └── v1/
│   │   │       ├── __init__.py
│   │   │       ├── router.py
│   │   │       └── endpoints/
│   │   │           ├── predictions.py
│   │   │           ├── incidents.py
│   │   │           ├── analytics.py
│   │   │           ├── model_info.py
│   │   │           └── health.py
│   │   ├── config/
│   │   │   ├── settings.py
│   │   │   ├── database_config.py
│   │   │   └── ml_config.py
│   │   ├── core/
│   │   │   ├── constants.py
│   │   │   ├── exceptions.py
│   │   │   ├── logging.py
│   │   │   └── ml/
│   │   │       ├── model_loader.py
│   │   │       ├── input_validator.py
│   │   │       ├── feature_builder.py
│   │   │       ├── predictor.py
│   │   │       └── explainability.py
│   │   ├── db/
│   │   │   ├── base.py
│   │   │   ├── session.py
│   │   │   ├── connection.py
│   │   │   └── init_db.py
│   │   ├── middleware/
│   │   │   ├── cors.py
│   │   │   ├── error_handler.py
│   │   │   ├── request_logging.py
│   │   │   ├── rate_limiter.py
│   │   │   └── request_id.py
│   │   ├── models/
│   │   │   ├── base_model.py
│   │   │   ├── incident.py
│   │   │   ├── prediction.py
│   │   │   ├── prediction_explanation.py
│   │   │   └── model_version.py
│   │   ├── repositories/
│   │   │   ├── base_repository.py
│   │   │   ├── incident_repository.py
│   │   │   ├── prediction_repository.py
│   │   │   └── model_repository.py
│   │   ├── schemas/
│   │   │   ├── common_schema.py
│   │   │   ├── incident_schema.py
│   │   │   ├── prediction_schema.py
│   │   │   ├── analytics_schema.py
│   │   │   └── model_schema.py
│   │   ├── services/
│   │   │   ├── incident_service.py
│   │   │   ├── prediction_service.py
│   │   │   ├── analytics_service.py
│   │   │   └── model_service.py
│   │   └── utils/
│   │       ├── validators.py
│   │       ├── date_utils.py
│   │       ├── response_utils.py
│   │       └── export_utils.py
│   ├── artifacts/
│   │   └── ml/
│   │       ├── detection_delay_pipeline.joblib
│   │       ├── feature_schema.json
│   │       ├── model_metadata.json
│   │       └── model_metrics.json
│   ├── migrations/
│   │   ├── versions/
│   │   ├── env.py
│   │   └── script.py.mako
│   ├── scripts/
│   │   ├── register_model.py
│   │   └── verify_model.py
│   ├── logs/
│   │   └── .gitkeep
│   ├── .env.example
│   ├── requirements.txt
│   ├── alembic.ini
│   ├── Dockerfile
│   └── README.md
│
├── frontend/
│   ├── index.html
│   ├── pages/
│   │   ├── dashboard/
│   │   │   ├── overview.html
│   │   │   └── detection-delay-dashboard.html
│   │   ├── incidents/
│   │   │   ├── incident-list.html
│   │   │   ├── incident-input.html
│   │   │   └── incident-details.html
│   │   ├── predictions/
│   │   │   ├── prediction-form.html
│   │   │   ├── prediction-result.html
│   │   │   └── prediction-history.html
│   │   ├── analytics/
│   │   │   ├── detection-delay-analysis.html
│   │   │   ├── threat-type-analysis.html
│   │   │   └── model-performance.html
│   │   ├── reports/
│   │   │   └── reports.html
│   │   └── errors/
│   │       ├── 404.html
│   │       └── 500.html
│   ├── components/
│   │   ├── navbar.html
│   │   ├── sidebar.html
│   │   ├── footer.html
│   │   ├── loading-spinner.html
│   │   ├── notification-panel.html
│   │   ├── error-state.html
│   │   └── status-badge.html
│   ├── assets/
│   │   ├── css/
│   │   │   ├── base/
│   │   │   ├── layout/
│   │   │   ├── components/
│   │   │   ├── pages/
│   │   │   └── responsive.css
│   │   ├── js/
│   │   │   ├── config/
│   │   │   ├── core/
│   │   │   ├── services/
│   │   │   ├── modules/
│   │   │   ├── components/
│   │   │   ├── charts/
│   │   │   └── utils/
│   │   ├── icons/
│   │   ├── fonts/
│   │   ├── images/
│   │   └── vendor/
│   ├── package.json
│   ├── nginx.conf
│   ├── Dockerfile
│   ├── .gitignore
│   └── README.md
│
├── database/
│   ├── schema.sql
│   ├── seed_data.sql
│   ├── indexes.sql
│   ├── README.md
│   ├── views/
│   │   ├── incident_summary_view.sql
│   │   ├── prediction_history_view.sql
│   │   └── model_performance_view.sql
│   └── queries/
│       ├── incident_queries.sql
│       ├── prediction_queries.sql
│       └── analytics_queries.sql
│
├── deployment/
│   ├── nginx/
│   │   ├── nginx.conf
│   │   └── default.conf
│   ├── docker/
│   │   ├── docker-compose.dev.yml
│   │   └── docker-compose.prod.yml
│   └── scripts/
│       ├── deploy.sh
│       ├── startup.sh
│       ├── shutdown.sh
│       ├── backup_database.sh
│       ├── restore_database.sh
│       ├── deploy_model.sh
│       └── health_check.sh
│
├── documentation/
│   ├── project_documentation.md
│   ├── architecture.md
│   ├── data_dictionary.md
│   ├── api_documentation.md
│   ├── database_design.md
│   ├── model_card.md
│   ├── deployment_guide.md
│   └── user_manual.md
│
├── .github/
│   └── workflows/
│       ├── ml_ci.yml
│       ├── backend_ci.yml
│       ├── frontend_ci.yml
│       └── deployment.yml
│
├── docker-compose.yml
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Evaluation Metrics

The `model_metrics.csv` file can contain:

| Metric | Purpose |
|---|---|
| MAE | Average absolute prediction error |
| MSE | Average squared prediction error |
| RMSE | Prediction error in the target's unit (hours) |
| R² Score | Explains the variance captured by the regression model |

**Note:** Keep SHAP explainability as its own notebook/module; it is separate from the evaluation metrics folder. The metrics should be calculated on an appropriate held-out dataset before describing them as generalisation performance.