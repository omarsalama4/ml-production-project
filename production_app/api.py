"""FastAPI service: HTTP/JSON request -> Pydantic validation -> saved pipeline -> JSON response.

The saved pipeline is loaded once at start-up and kept in memory. Requests never train or refit
the model. Endpoint functions stay small: validation lives in schemas.py and the ML logic in
model_service.py.

Start it with `uv run python run.py serve` or `uv run uvicorn production_app.api:app`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from production_app import __version__
from production_app.config import Settings
from production_app.logging_config import get_logger
from production_app.main import init_app
from production_app.model_service import (
    InvalidInputError,
    ModelLoadError,
    ModelNotFoundError,
    check_feature_names,
    load_pipeline,
    predict_one,
)
from production_app.schemas import (
    FEATURE_NAMES,
    ErrorResponse,
    FieldError,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
    ValidationErrorResponse,
)

logger = get_logger(__name__)

# What clients are told when the model cannot be used. It never includes paths or tracebacks;
# the details go to the server log instead.
MODEL_UNAVAILABLE = "The model is not available. Train and save it first, then try again."


class ModelUnavailableError(RuntimeError):
    """The saved pipeline could not be loaded, so predictions cannot be served."""


def load_model(app: FastAPI) -> None:
    """Load the saved pipeline into app.state. On failure, keep the service up but unhealthy."""
    settings: Settings = app.state.settings
    try:
        artifact = load_pipeline(settings.model_path)
        check_feature_names(artifact, FEATURE_NAMES)
    except (ModelNotFoundError, ModelLoadError) as exc:
        logger.error("Model not loaded: %s", exc)
        app.state.artifact = None
        return
    app.state.artifact = artifact
    logger.info("Model ready: %s", artifact["model_name"])


def get_artifact(app: FastAPI) -> dict[str, Any]:
    """Return the loaded pipeline. If it was missing at start-up, try loading it once more."""
    if app.state.artifact is None:
        load_model(app)
    if app.state.artifact is None:
        raise ModelUnavailableError(MODEL_UNAVAILABLE)
    return app.state.artifact


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.settings = init_app()
    load_model(app)
    yield
    logger.info("API stopped")


app = FastAPI(
    title="Breast Cancer Classifier API",
    description=(
        "Serves the saved scikit-learn pipeline from Task 01. Send the 30 features of one "
        "observation to /predict and get the predicted class and its label back."
    ),
    version=__version__,
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Explain what is wrong with the body, field by field, without echoing the input back."""
    errors = []
    for error in exc.errors():
        if error["type"] == "json_invalid":  # its location is a character position, not a field
            errors.append(FieldError(field="body", message="The body is not valid JSON"))
            continue
        field = ".".join(str(part) for part in error["loc"] if part != "body")
        errors.append(FieldError(field=field or "body", message=error["msg"]))
    logger.info("Rejected request to %s: %d validation error(s)", request.url.path, len(errors))
    body = ValidationErrorResponse(detail="The request body is not valid.", errors=errors)
    return JSONResponse(status_code=422, content=body.model_dump())


@app.exception_handler(InvalidInputError)
async def handle_invalid_input(request: Request, exc: InvalidInputError) -> JSONResponse:
    logger.info("Rejected input on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=422, content=ErrorResponse(detail=str(exc)).model_dump())


@app.exception_handler(ModelUnavailableError)
async def handle_model_unavailable(request: Request, exc: ModelUnavailableError) -> JSONResponse:
    return JSONResponse(status_code=503, content=ErrorResponse(detail=str(exc)).model_dump())


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    """Last resort: log the full error on the server and send the client a plain message."""
    logger.exception("Unexpected error on %s", request.url.path)
    body = ErrorResponse(detail="Internal server error.")
    return JSONResponse(status_code=500, content=body.model_dump())


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse, "description": "The model cannot be loaded"}},
)
def health(request: Request) -> JSONResponse:
    """200 when the model is loaded and predictions can be served, 503 when it is not."""
    settings: Settings = request.app.state.settings
    try:
        artifact = get_artifact(request.app)
    except ModelUnavailableError:
        body = HealthResponse(
            status="unavailable",
            model_loaded=False,
            app_env=settings.app_env,
            version=__version__,
            detail=MODEL_UNAVAILABLE,
        )
        return JSONResponse(status_code=503, content=body.model_dump())
    body = HealthResponse(
        status="ok",
        model_loaded=True,
        model_name=artifact["model_name"],
        app_env=settings.app_env,
        version=__version__,
    )
    return JSONResponse(status_code=200, content=body.model_dump())


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        422: {"model": ValidationErrorResponse, "description": "The body is not valid"},
        503: {"model": ErrorResponse, "description": "The model is not available"},
    },
)
def predict(request: Request, observation: PredictionRequest) -> PredictionResponse:
    """Predict the class of one observation with the saved pipeline (no retraining)."""
    artifact = get_artifact(request.app)
    result = predict_one(artifact, observation.to_feature_record())
    return PredictionResponse(
        predicted_class=result["class_index"],
        label=result["prediction"],
        probability=result["probability"],
        model_name=result["model_name"],
    )
