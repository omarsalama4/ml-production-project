# ML Production Project: Breast Cancer Classifier

## Project goal

This project takes a simple classification model from a Jupyter notebook to a clean, reproducible
Python application. The focus is on how the project is organised and engineered: configuration,
logging, error handling, saving the model and running it again without retraining. Model accuracy
is a secondary goal.

**Assignment 02** extends the same project with a backend API: the saved pipeline from Task 01 is
served with **FastAPI**, and every request and response is validated with **Pydantic**. Nothing is
retrained. See [What Assignment 02 adds](#what-assignment-02-adds) and
[Serving the model with FastAPI](#serving-the-model-with-fastapi).

## Dataset

I use the **Breast Cancer Wisconsin (Diagnostic)** dataset that ships with scikit-learn, so no
download is needed.

- 569 samples, 30 numeric features computed from images of a breast mass (radius, texture, area,
  smoothness and so on, each as mean, standard error and worst value)
- 2 classes: `malignant` (212 samples) and `benign` (357 samples)
- No missing values

The classes are imbalanced (about 63% benign), so the train/test split is stratified and I report
precision, recall and F1 as well as accuracy.

## ML pipeline

```
Load data -> Inspect -> Split train/test (80/20, stratified)
-> Preprocess (StandardScaler) -> Fit model -> Evaluate
-> Save fitted pipeline (joblib) -> Reload -> Predict
```

The scaler and the model live in one scikit-learn `Pipeline`. The scaler is fitted only when the
pipeline is fitted on the training set, so nothing about the test set leaks into preprocessing.
The same saved pipeline is used at prediction time, so new data is scaled exactly like the training
data.

## Model choice

The default model is **Logistic Regression**. In the notebook it scored a little higher than a
Random Forest on this data, and it is simple, fast and easy to explain. You can switch to Random
Forest with `MODEL_NAME=random_forest` in `.env` (Random Forest skips the scaler because trees do
not need scaled features).

## Evaluation results

Test set: 114 samples, random seed 42.

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Logistic Regression (default) | 0.9825 | 0.9812 | 0.9812 | 0.9812 |
| Random Forest | 0.9561 | 0.9551 | 0.9504 | 0.9526 |

Confusion matrix for Logistic Regression (rows are the true class):

| | predicted malignant | predicted benign |
|---|---|---|
| **malignant** | 41 | 1 |
| **benign** | 1 | 71 |

## Folder structure

```
ml-production-project/
|-- notebooks/
|   `-- 01_exploration.ipynb   # my experiments: inspect data, baseline, checks
|-- production_app/
|   |-- __init__.py            # marks the package
|   |-- config.py              # reads settings from environment variables / .env
|   |-- logging_config.py      # configures logging once, gives named loggers
|   |-- data.py                # loads the dataset, summarises it, splits train/test
|   |-- preprocessing.py       # preprocessing steps (fitted inside the pipeline)
|   |-- training.py            # creates the model, builds the pipeline, fits it
|   |-- evaluation.py          # accuracy, precision, recall, F1, confusion matrix
|   |-- model_service.py       # saves/loads the pipeline with joblib, validates input, predicts
|   |-- main.py                # orchestrates training and prediction
|   |-- schemas.py             # NEW (Task 02): Pydantic request, response and error schemas
|   `-- api.py                 # NEW (Task 02): FastAPI app with /health and /predict
|-- models/                    # the trained pipeline is saved here (not committed)
|-- samples/
|   `-- sample_input.csv       # 5 rows to try prediction on
|-- run.py                     # command-line entry point: train, predict, serve
|-- .env.example               # settings with safe example values
|-- .gitignore
|-- .pre-commit-config.yaml    # Ruff, Black and basic file checks
|-- pyproject.toml             # project metadata, dependencies, tool settings
|-- uv.lock                    # exact versions for a reproducible environment
`-- README.md
```

The notebook is the record of my experiments. The `production_app` package is the source of truth
for the application, and it runs without the notebook.

## Installation and setup

### 1. Prerequisites

- Git
- [uv](https://docs.astral.sh/uv/), the Python package and project manager. Install it with:
  - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
  - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- You do not need to install Python yourself: uv downloads the version in `.python-version` (3.12)
  if it is missing.
- VS Code with the Python and Jupyter extensions, if you want to open the notebook there.

### 2. Clone the repository

```bash
git clone <this-repository-url>
cd ml-production-project
```

### 3. Create the virtual environment and install dependencies

```bash
uv sync
```

This creates `.venv/` and installs the exact versions from `uv.lock`, including the development
tools (Ruff, Black, pre-commit, Jupyter kernel). In VS Code, choose `.venv` as the Python
interpreter.

### 4. Configure environment variables (optional)

Every setting has a safe default, so this step is optional. To change a setting, copy the example
file and edit it:

```bash
cp .env.example .env        # Windows PowerShell: Copy-Item .env.example .env
```

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_PATH` | `models/breast_cancer_pipeline.joblib` | where the pipeline is saved and loaded |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `APP_ENV` | `development` | name of the environment, shown in the logs |
| `TEST_SIZE` | `0.2` | share of the data used for the test set |
| `RANDOM_SEED` | `42` | seed for the split and the model |
| `MODEL_NAME` | `logistic_regression` | or `random_forest` |
| `API_HOST` | `127.0.0.1` | address the API listens on (use `0.0.0.0` to reach it from other machines) |
| `API_PORT` | `8000` | port the API listens on |

Variables set in your shell override the values in `.env`.

## Running the application

### Train, evaluate and save the pipeline

```bash
uv run python run.py train
```

This loads and inspects the data, splits it, fits the pipeline, logs the metrics and the
classification report, and saves the fitted pipeline to `models/breast_cancer_pipeline.joblib`.

### Predict with the saved pipeline (no retraining)

```bash
uv run python run.py predict
uv run python run.py predict --input path/to/your_file.csv
```

The input CSV needs the 30 feature columns with the dataset's feature names (see
`samples/sample_input.csv`). The command loads the saved pipeline and logs a prediction and its
probability for each row. If the model has not been trained yet, or the input is missing columns or
has non-numeric values, it logs a clear error and exits with code 1.

### Run the notebook

Open `notebooks/01_exploration.ipynb` in VS Code and select the `.venv` kernel, or run:

```bash
uv run jupyter nbconvert --to notebook --execute notebooks/01_exploration.ipynb --output 01_exploration.ipynb
```

## What Assignment 02 adds

Task 01 trained a pipeline and saved it to `models/breast_cancer_pipeline.joblib`. Task 02 puts
that saved pipeline behind an HTTP API, without retraining and without duplicating ML logic.

| File | Change |
|---|---|
| `production_app/schemas.py` | **New.** Pydantic models: `PredictionRequest` (the 30 Task 01 features, each a finite number >= 0), `PredictionResponse`, `HealthResponse` and the error bodies. |
| `production_app/api.py` | **New.** The FastAPI app with `GET /health` and `POST /predict`, start-up model loading and error handlers. |
| `production_app/model_service.py` | **Extended.** Loading now rejects unreadable or foreign files (`ModelLoadError`), `check_feature_names()` makes sure the artifact matches the API schema, `predict_one()` predicts a single observation, and each prediction also carries the numeric class. |
| `production_app/config.py`, `.env.example` | **Extended.** `API_HOST` and `API_PORT`. |
| `run.py` | **Extended.** New `serve` command. `train` and `predict` work as before. |
| `pyproject.toml`, `uv.lock` | `fastapi`, `pydantic` and `uvicorn` added with `uv add`. |

Everything from Task 01 (the notebook, the training pipeline, the CLI, Ruff, Black and pre-commit)
is unchanged and still works.

### API flow

```
HTTP POST /predict (JSON body)
  -> FastAPI routes the request to predict() in api.py
  -> Pydantic (PredictionRequest) checks every feature: present, a number, finite, >= 0,
     and no unknown fields                          -- fails -> 422 with the field errors
  -> the values are put in the Task 01 feature order
  -> model_service.predict_one() runs the saved, already fitted pipeline
     (StandardScaler + LogisticRegression) loaded once at start-up -- no training here
  -> PredictionResponse (Pydantic) -> JSON: class index, readable label, probability
```

At start-up, FastAPI's lifespan loads the settings, sets up logging and loads the saved pipeline
once into memory. If the file is missing or unreadable, the service still starts, but `/health`
reports `unavailable` and `/predict` returns `503` until a model is saved. The service checks for
the file again on the next request, so you do not need to restart it after training.

## Serving the model with FastAPI

### 1. Install the dependencies

```bash
uv sync
```

`uv sync` installs FastAPI, Pydantic and Uvicorn from `uv.lock` together with the Task 01
dependencies.

### 2. Get the saved model artifact

The model file is not committed (it is a generated file). Create it once with the Task 01 training
command:

```bash
uv run python run.py train
```

This writes `models/breast_cancer_pipeline.joblib` (or the path in `MODEL_PATH`). The API only
loads this file; it never trains. Only load artifacts that this project created: joblib files can
run code when they are loaded.

### 3. Start the API

```bash
uv run python run.py serve                # uses API_HOST and API_PORT (127.0.0.1:8000)
uv run python run.py serve --port 8080    # another port
uv run python run.py serve --reload       # restart automatically when the code changes
```

Or run Uvicorn directly:

```bash
uv run uvicorn production_app.api:app --host 127.0.0.1 --port 8000
```

Open the interactive documentation (Swagger UI) at <http://127.0.0.1:8000/docs>. The "Try it out"
button on `/predict` comes with a valid example body.

### 4. Stop the API

Press `Ctrl+C` in the terminal where it runs. The log shows `API stopped`.

### Endpoints

#### `GET /health`

Tells you whether the service can serve predictions.

- `200` when the model is loaded:

```json
{"status": "ok", "model_loaded": true, "model_name": "logistic_regression",
 "app_env": "development", "version": "0.1.0", "detail": null}
```

- `503` when the model cannot be loaded (missing or unreadable file):

```json
{"status": "unavailable", "model_loaded": false, "model_name": null,
 "app_env": "development", "version": "0.1.0",
 "detail": "The model is not available. Train and save it first, then try again."}
```

```bash
curl http://127.0.0.1:8000/health
```

#### `POST /predict`

Takes **one** observation and returns the predicted class.

Request body: a JSON object with all 30 features. Use the Task 01 feature names (as in
`samples/sample_input.csv`, for example `"mean radius"`). The snake_case form (`"mean_radius"`) is
also accepted.

| Feature group | Names |
|---|---|
| mean | `mean radius`, `mean texture`, `mean perimeter`, `mean area`, `mean smoothness`, `mean compactness`, `mean concavity`, `mean concave points`, `mean symmetry`, `mean fractal dimension` |
| standard error | `radius error`, `texture error`, `perimeter error`, `area error`, `smoothness error`, `compactness error`, `concavity error`, `concave points error`, `symmetry error`, `fractal dimension error` |
| worst | `worst radius`, `worst texture`, `worst perimeter`, `worst area`, `worst smoothness`, `worst compactness`, `worst concavity`, `worst concave points`, `worst symmetry`, `worst fractal dimension` |

Rules for every feature: required, a JSON number (an integer is fine, a string like `"12.5"` is
not), finite (no NaN or infinity) and `>= 0`. Fields that are not in the list are rejected.

Example request (the first row of `samples/sample_input.csv`):

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"mean radius": 19.55, "mean texture": 28.77, "mean perimeter": 133.6, "mean area": 1207.0,
       "mean smoothness": 0.0926, "mean compactness": 0.2063, "mean concavity": 0.1784,
       "mean concave points": 0.1144, "mean symmetry": 0.1893, "mean fractal dimension": 0.06232,
       "radius error": 0.8426, "texture error": 1.199, "perimeter error": 7.158,
       "area error": 106.4, "smoothness error": 0.006356, "compactness error": 0.04765,
       "concavity error": 0.03863, "concave points error": 0.01519, "symmetry error": 0.01936,
       "fractal dimension error": 0.005252, "worst radius": 25.05, "worst texture": 36.27,
       "worst perimeter": 178.6, "worst area": 1926.0, "worst smoothness": 0.1281,
       "worst compactness": 0.5329, "worst concavity": 0.4251, "worst concave points": 0.1941,
       "worst symmetry": 0.2818, "worst fractal dimension": 0.1005}'
```

On Windows PowerShell, save the JSON body to a file (for example `body.json`) and send it with
`curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@body.json"`,
or use Swagger UI.

Response `200`:

```json
{"predicted_class": 0, "label": "malignant", "probability": 1.0, "model_name": "logistic_regression"}
```

- `predicted_class`: `0` = `malignant`, `1` = `benign` (the dataset's class order)
- `label`: the readable class name
- `probability`: the model's probability for the predicted class (Logistic Regression supports
  `predict_proba`), rounded to 4 decimals

### Errors

| Status | When | Body |
|---|---|---|
| `422` | A feature is missing, has the wrong type, is negative, NaN or infinite, an unknown field is sent, or the body is not valid JSON | `{"detail": "The request body is not valid.", "errors": [{"field": ..., "message": ...}]}` |
| `503` | The saved model is missing, unreadable or does not match the 30 features | `{"detail": "The model is not available. Train and save it first, then try again."}` |
| `500` | Any unexpected error | `{"detail": "Internal server error."}` |

Examples of `422` responses:

```json
{"detail": "The request body is not valid.",
 "errors": [{"field": "mean radius", "message": "Field required"}]}

{"detail": "The request body is not valid.",
 "errors": [{"field": "mean area", "message": "Input should be a valid number"}]}

{"detail": "The request body is not valid.",
 "errors": [{"field": "worst area", "message": "Input should be greater than or equal to 0"},
            {"field": "foo", "message": "Extra inputs are not permitted"}]}
```

Error bodies never contain stack traces, file paths or settings. The full details (for example the
model path that was not found) go to the server log only.

### Troubleshooting

| Problem | Fix |
|---|---|
| `/health` returns `503` and `/predict` returns `503` | The model file is missing or unreadable. Run `uv run python run.py train`, then call `/health` again (no restart needed). Check `MODEL_PATH` in `.env` and the server log. |
| `422` with `Field required` | A feature is missing or misspelt. Copy the names from the table above or from Swagger UI. |
| `422` with `Input should be a valid number` | A value was sent as a string (`"12.5"`) or `null`. Send plain JSON numbers. |
| `422` with `Extra inputs are not permitted` | The body has a field that is not one of the 30 features. |
| `422` with `The body is not valid JSON` | Check quotes and commas; on PowerShell, send the body from a file. |
| `Address already in use` / port error at start-up | Another program uses the port. Start with `--port 8080` or set `API_PORT`. |
| The app stops at start-up with a settings error | A value in `.env` is invalid (for example `API_PORT=abc`). The log names the setting. |
| `/docs` does not open from another machine | The default host `127.0.0.1` only accepts local connections. Use `--host 0.0.0.0` if you need that. |

## Code quality

```bash
uv run ruff check .          # lint
uv run black --check .       # formatting
uv run pre-commit install    # run the hooks on every commit
uv run pre-commit run --all-files
```
