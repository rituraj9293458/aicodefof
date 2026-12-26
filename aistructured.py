from typing import Literal
from pydantic import BaseModel, Field


class RAGOutput(BaseModel):
    found: bool = Field(default=True, description="True only if supported by the text")
    answer: str = Field(min_length=1, description="Final grounded answer")
    confidence: Literal["low", "medium", "high"] = Field(description="Confidence level")
    relevance_score: float = Field(ge=0.0, le=1.0, description="Match score (0 to 1)")
    search_mode: Literal["bm25", "vector", "hybrid"] = "hybrid"
    keywords: list[str] = Field(default_factory=list, max_length=5, description="Matched terms")
    algo_scores: dict[str, float] = Field(default_factory=dict, description="Score per algorithm")
    citations: list[str] = Field(default_factory=list, description="Exact source lines or chunk IDs")