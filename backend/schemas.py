"""Pydantic request/response models for the API."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class FeatureContribution(BaseModel):
    feature: str
    value: Any
    contribution: float = Field(description="SHAP value for the explained class (log-odds-like scale)")
    direction: Literal["toward", "away"] = Field(
        description="'toward' pushes the flow towards the explained class, 'away' pushes against it"
    )


class FlowResult(BaseModel):
    index: int = Field(description="0-based position of the flow in the submitted data")
    prediction: Literal["Normal", "Attack"]
    attack_type: str | None = Field(None, description="Most likely attack category when prediction is Attack")
    most_likely_attack: str = Field(description="Most likely attack category, even if the flow was judged Normal")
    confidence: float = Field(description="Confidence in the Normal/Attack decision (0-1)")
    attack_probability: float = Field(description="P(any attack) = 1 - P(Normal)")
    type_probability: float = Field(description="Probability of most_likely_attack")
    explained_class: str | None = None
    explanation: str | None = None
    top_features: list[FeatureContribution] | None = None


class PredictRequest(BaseModel):
    flows: list[dict[str, Any]] = Field(min_length=1, max_length=10000)
    threshold: float | None = Field(
        None, ge=0, le=1, description="Flag a flow as Attack when P(attack) >= threshold (default: model default)"
    )
    explain_limit: int = Field(25, ge=0, le=500, description="Explain at most this many flagged flows")


class PredictResponse(BaseModel):
    model: str
    threshold: float
    n_flows: int
    n_attacks: int
    n_normal: int
    attack_distribution: dict[str, int]
    warnings: list[str]
    inference_ms: float
    results: list[FlowResult]


class ExplainRequest(BaseModel):
    flow: dict[str, Any]
    target_class: str | None = Field(None, description="Class to explain (default: the predicted one)")
    top_k: int = Field(8, ge=1, le=20)
    threshold: float | None = Field(None, ge=0, le=1)


class ExplainResponse(BaseModel):
    model: str
    threshold: float
    result: FlowResult
    warnings: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model: str | None = None
    trained_on: str | None = None
    synthetic_data: bool = False
    detail: str | None = None
