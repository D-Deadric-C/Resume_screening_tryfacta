from typing import Literal

from pydantic import BaseModel, Field


class Requirement(BaseModel):
    text: str = Field(min_length=3)
    kind: Literal["must", "nice"] = "must"
    weight: float | None = None


class Knockout(BaseModel):
    type: Literal["license", "cert", "clearance", "citizenship", "min_years"]
    value: str | float
    state: str | None = None


class JobCreate(BaseModel):
    title: str
    description: str
    location_state: str | None = None
    slots: int = Field(default=1, ge=1, le=100)
    requirements: list[Requirement] = []
    knockouts: list[Knockout] = []


class DecisionIn(BaseModel):
    decision: Literal["advance", "reject"]
    reason: str = Field(min_length=5, description="Required: every human decision is explained")
    reviewer: str = Field(min_length=2)


class RevealIn(BaseModel):
    reviewer: str = Field(min_length=2)
    purpose: str = Field(min_length=5)
