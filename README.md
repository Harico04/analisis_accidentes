# Driver injury and death in car accidents (INEGI ATUS 2023)

## Project overview

**Question.** Which factors are associated with the driver being injured or killed in a car
accident in Mexico?

**Data.** INEGI's *Accidentes de Tránsito Terrestre en Zonas Urbanas y Suburbanas* (ATUS), 2023,
public open data. Each row is an accident, not a person.

**Population.** Accidents with no motorcycle and no bicycle: 273,523 accidents. Motorcycle crashes
are a different mechanism (40 % driver injury, no seatbelt possible) and would distort the
seatbelt effect.

**Targets.**
- `lesion_conductor`: at least one driver injured or killed (5.8 %). Main target.
- `muerte_conductor`: at least one driver killed (0.37 %, 1,020 accidents). Secondary target.

**The seatbelt problem.** 75 % of the records say the seatbelt use is unknown (`Se ignora`). The
share depends on the state (32 %–96 %) and on the outcome: injured and killed drivers get their
seatbelt recorded more often. The data is therefore *missing not at random*, so it is not imputed.
Two models are used instead:
- **Model A** (all data): "unknown" is kept as its own category and the state enters as a fixed
  effect. It estimates the other factors and is the model the API serves.
- **Model B** (recorded seatbelt only, 68,681 accidents): estimates the seatbelt effect with state
  fixed effects. Its odds ratios stay valid if selection depends on the outcome, as in a
  case-control study. Its probabilities are recalibrated to the full-data base rate.

The seatbelt result is sensitive to how the missing records are treated. Comparing within each
state, the injury odds ratio is 1.17. Bounding the unknowns (all "yes" or all "no") gives 0.93 to
1.32, and the effect varies a lot between states. The notebook (§4.3) and
`artefactos/v1/reportes/` have the full sensitivity analysis.

**Model performance** (stratified 20 % test set). Injury: PR-AUC 0.25 against a 0.058 base rate,
ROC-AUC 0.80 (gradient boosting). Death: PR-AUC 0.07 against a 0.0037 base rate, ROC-AUC 0.85
(logistic regression).

## MLOps stages

| Stage | What happens | Where |
|---|---|---|
| 1. Data ingestion | Download the ATUS ZIP from INEGI, extract only the configured years, record the SHA-256 of the ZIP and of each year's CSV | `src/cinturon/data.py`, `config.yaml` |
| 2. Data processing | Clean types and special codes, drop records with no accident or no driver information, write a parquet file | `src/cinturon/data.py` |
| 3. Exploratory analysis | Population definition, target rates, missing-data analysis, sensitivity of the seatbelt effect | `notebooks/01_eda.py` (marimo) |
| 4. Feature engineering | Population filter, targets, derived variables (hour band, age group, zone, vehicle types), shared by training, API and notebook; guard against leakage columns | `src/cinturon/features.py`, `tests/test_features.py` |
| 5. Training | Models A and B, logistic regression and gradient boosting, stratified split, fixed seed | `src/cinturon/train.py`, `src/cinturon/modelos.py` |
| 6. Evaluation | PR-AUC, ROC-AUC, Brier score, calibration curve, permutation importance, partial dependence, odds ratios with confidence intervals, A-vs-B comparison, Mantel-Haenszel and bounds for the seatbelt | `src/cinturon/train.py`, `src/cinturon/stats.py` → `reports/` |
| 7. Versioning and promotion | A training run is promoted to a numbered version: models, reports, `version.json` (data hashes, git commit, library versions) and `SHA256SUMS` | `src/cinturon/publicar.py` → `artefactos/vN/` |
| 8. Packaging | Docker images with the pinned model version built in. The build fails if an artifact file doesn't match its checksum, or if INEGI's data differs from the data the version was trained on | `Dockerfile`, `compose.yaml` |
| 9. Serving | REST API (FastAPI) for predictions, model metadata and factor tables; interactive EDA dashboard | `src/cinturon/api.py`, `notebooks/01_eda.py` |
| 10. Reproducibility | Locked dependencies (`uv.lock`), fixed seed, data fingerprints, `git clone` + `docker compose up --build` | whole repository |
| 11. Testing | Unit tests for leakage, statistics, API, publishing and data verification | `tests/` |

## Quick start (Docker)

Prerequisites: git, and Docker with Compose v2.

```bash
git clone <repository-url>
cd analisis_cinturon
docker compose up --build
```

- API: http://localhost:8000/docs
- Dashboard: http://localhost:2718

The API is built with the published model version `v1` (`artefactos/v1`); nothing is trained on
startup. Building the dashboard downloads INEGI's data (a 131 MB ZIP, so it needs internet access)
and checks that it is the same data `v1` was trained on. Stop with `docker compose down`.

## Running with Docker

| Service | What it does | Runs with |
|---|---|---|
| api | FastAPI inference service with the pinned model version | `docker compose up` |
| dashboard | The EDA notebook as an interactive marimo app (code hidden) | `docker compose up` |
| pipeline | Training job: downloads and cleans the data, trains, then exits | `docker compose --profile train run --rm pipeline` |

**Configuration** (environment variables, no code changes needed):
- `MODELO_VERSION` (default `v1`): which folder of `artefactos/` the images are built with.
- `DATOS_ESTRICTO` (default `1`): if INEGI has revised the 2023 data since the model was trained,
  the dashboard build fails on purpose. `DATOS_ESTRICTO=0 docker compose up --build` continues with
  a warning instead.
- `CINTURON_FORZAR=1`: makes the training job retrain even if its models are up to date.

**API endpoints:**
- `GET /health`: status and served model version
- `GET /modelo`: manifest and test metrics of the served models
- `GET /factores?objetivo=lesion_conductor|muerte_conductor`: odds ratios (models A and B) and the
  seatbelt sensitivity table
- `POST /predict`, `POST /predict/lote`: probability of driver injury and death for one or many
  accidents
