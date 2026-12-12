"""Wire-level data contracts shared by the engine and the HTTP layer."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator


class Severity(str, Enum):
    LOW = "LOW"
    MED = "MED"
    HIGH = "HIGH"


class BoundingBox(BaseModel):
    """A grounded entity. Coordinates are normalized to [0, 1000] relative to the image."""

    id: int = Field(ge=1)
    label: str = Field(min_length=1, max_length=80)
    ymin: int = Field(ge=0, le=1000)
    xmin: int = Field(ge=0, le=1000)
    ymax: int = Field(ge=0, le=1000)
    xmax: int = Field(ge=0, le=1000)
    severity: Severity = Severity.MED

    @model_validator(mode="after")
    def _non_degenerate(self) -> "BoundingBox":
        if self.ymax <= self.ymin or self.xmax <= self.xmin:
            raise ValueError("bounding box must have positive area")
        return self
