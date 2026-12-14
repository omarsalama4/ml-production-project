# ML Production Project: Breast Cancer Classifier

## Project goal

This project takes a simple classification model from a Jupyter notebook to a clean, reproducible
Python application. The focus is on how the project is organised and engineered: configuration,
logging, error handling, saving the model and running it again without retraining. Model accuracy
is a secondary goal.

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
|   `-- main.py                # orchestrates training and prediction
|-- models/                    # the trained pipeline is saved here (not committed)
|-- samples/
|   `-- sample_input.csv       # 5 rows to try prediction on
|-- run.py                     # command-line entry point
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

## Code quality

```bash
uv run ruff check .          # lint
uv run black --check .       # formatting
uv run pre-commit install    # run the hooks on every commit
uv run pre-commit run --all-files
```
