"""Pydantic schemas for the API: the request body, the responses and the error bodies.

The request uses the same 30 feature names as Task 01 (for example "mean radius"). Each field also
has a snake_case name (for example "mean_radius"), so clients may send either form. Every value
must be a finite, non-negative number: all of the dataset's measurements are sizes, ratios or
counts, so a negative value, NaN or infinity cannot be a real observation.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

# A measurement: a real number (an integer is accepted too), finite and not negative.
Feature = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class PredictionRequest(BaseModel):
    """One observation with the 30 features the saved pipeline was trained on."""

    model_config = ConfigDict(
        strict=True,  # "12.5" as a string is a wrong type, not a number
        extra="forbid",  # an unknown or misspelt field is an error, not silently ignored
        validate_by_alias=True,
        validate_by_name=True,
        json_schema_extra={
            "examples": [
                {
                    "mean radius": 19.55,
                    "mean texture": 28.77,
                    "mean perimeter": 133.6,
                    "mean area": 1207.0,
                    "mean smoothness": 0.0926,
                    "mean compactness": 0.2063,
                    "mean concavity": 0.1784,
                    "mean concave points": 0.1144,
                    "mean symmetry": 0.1893,
                    "mean fractal dimension": 0.06232,
                    "radius error": 0.8426,
                    "texture error": 1.199,
                    "perimeter error": 7.158,
                    "area error": 106.4,
                    "smoothness error": 0.006356,
                    "compactness error": 0.04765,
                    "concavity error": 0.03863,
                    "concave points error": 0.01519,
                    "symmetry error": 0.01936,
                    "fractal dimension error": 0.005252,
                    "worst radius": 25.05,
                    "worst texture": 36.27,
                    "worst perimeter": 178.6,
                    "worst area": 1926.0,
                    "worst smoothness": 0.1281,
                    "worst compactness": 0.5329,
                    "worst concavity": 0.4251,
                    "worst concave points": 0.1941,
                    "worst symmetry": 0.2818,
                    "worst fractal dimension": 0.1005,
                }
            ]
        },
    )

    mean_radius: Feature = Field(alias="mean radius")
    mean_texture: Feature = Field(alias="mean texture")
    mean_perimeter: Feature = Field(alias="mean perimeter")
    mean_area: Feature = Field(alias="mean area")
    mean_smoothness: Feature = Field(alias="mean smoothness")
    mean_compactness: Feature = Field(alias="mean compactness")
    mean_concavity: Feature = Field(alias="mean concavity")
    mean_concave_points: Feature = Field(alias="mean concave points")
    mean_symmetry: Feature = Field(alias="mean symmetry")
    mean_fractal_dimension: Feature = Field(alias="mean fractal dimension")
    radius_error: Feature = Field(alias="radius error")
    texture_error: Feature = Field(alias="texture error")
    perimeter_error: Feature = Field(alias="perimeter error")
    area_error: Feature = Field(alias="area error")
    smoothness_error: Feature = Field(alias="smoothness error")
    compactness_error: Feature = Field(alias="compactness error")
    concavity_error: Feature = Field(alias="concavity error")
    concave_points_error: Feature = Field(alias="concave points error")
    symmetry_error: Feature = Field(alias="symmetry error")
    fractal_dimension_error: Feature = Field(alias="fractal dimension error")
    worst_radius: Feature = Field(alias="worst radius")
    worst_texture: Feature = Field(alias="worst texture")
    worst_perimeter: Feature = Field(alias="worst perimeter")
    worst_area: Feature = Field(alias="worst area")
    worst_smoothness: Feature = Field(alias="worst smoothness")
    worst_compactness: Feature = Field(alias="worst compactness")
    worst_concavity: Feature = Field(alias="worst concavity")
    worst_concave_points: Feature = Field(alias="worst concave points")
    worst_symmetry: Feature = Field(alias="worst symmetry")
    worst_fractal_dimension: Feature = Field(alias="worst fractal dimension")

    def to_feature_record(self) -> dict[str, float]:
        """Return the values keyed by the original feature names, in training order."""
        return self.model_dump(by_alias=True)


# The feature names in the order the request declares them, which is the training order.
FEATURE_NAMES: list[str] = [
    field.alias or name for name, field in PredictionRequest.model_fields.items()
]


class PredictionResponse(BaseModel):
    """The model's answer for one observation."""

    predicted_class: int = Field(description="Class index: 0 = malignant, 1 = benign")
    label: str = Field(description="Readable class label, for example 'benign'")
    probability: float = Field(
        ge=0, le=1, description="The model's probability for the predicted class"
    )
    model_name: str = Field(description="The model inside the saved pipeline")


class HealthResponse(BaseModel):
    """Whether the service is up and can serve predictions."""

    status: Literal["ok", "unavailable"]
    model_loaded: bool
    model_name: str | None = None
    app_env: str
    version: str
    detail: str | None = None


class FieldError(BaseModel):
    """One problem with the request body."""

    field: str
    message: str


class ValidationErrorResponse(BaseModel):
    """Returned with HTTP 422 when the request body is not a valid observation."""

    detail: str
    errors: list[FieldError] = []


class ErrorResponse(BaseModel):
    """Returned for controlled server-side errors, such as a missing model."""

    detail: str
