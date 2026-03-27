from enum import Enum
from pydantic import BaseModel, Field


class Grade(str, Enum):
    A = "A"
    B = "B"
    C = "C"
    D = "D"
    F = "F"


class HireSignal(str, Enum):
    strong_yes = "strong_yes"
    yes = "yes"
    weak_yes = "weak_yes"
    no = "no"
    strong_no = "strong_no"


class Quality(str, Enum):
    excellent = "excellent"
    good = "good"
    acceptable = "acceptable"
    weak = "weak"
    missing = "missing"


class ScoreItem(BaseModel):
    score: int = Field(..., ge=0, le=100)
    max: int = Field(default=100)
    weight: float
    note: str


class MetaBlock(BaseModel):
    evaluated_at: str
    model_version: str
    evaluation_duration_ms: int


class SummaryBlock(BaseModel):
    grade: Grade
    hire_signal: HireSignal
    one_line_verdict: str
