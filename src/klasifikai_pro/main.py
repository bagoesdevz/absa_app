from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .comparison import compare_sentence, train_comparison_session
from .nlp import ASPECT_KEYWORDS, build_action_plan, detect_column_mapping, preprocess_rows


STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Klasifika.ai Pro", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class MappingRequest(BaseModel):
    columns: list[str]


class PreprocessRequest(BaseModel):
    rows: list[dict[str, Any]]
    text_column: str = Field(min_length=1)
    label_column: str | None = None
    apply_ros: bool = True


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1)
    model_id: str | None = None
    rows: list[dict[str, Any]] = Field(default_factory=list)


class ActionPlanRequest(BaseModel):
    aspect: str = Field(min_length=1)
    negative_keywords: list[str] = Field(default_factory=list)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "aspects": list(ASPECT_KEYWORDS)}


@app.post("/api/map-columns")
def map_columns(payload: MappingRequest) -> dict[str, str | None]:
    return detect_column_mapping(payload.columns)


@app.post("/api/preprocess")
def preprocess(payload: PreprocessRequest) -> dict[str, Any]:
    try:
        result = preprocess_rows(payload.rows, payload.text_column, payload.label_column, payload.apply_ros)
        result["training"] = train_comparison_session(result["rows"])
        return result
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=f"Kolom tidak ditemukan: {exc}") from exc


@app.post("/api/compare")
def compare(payload: AnalyzeRequest) -> dict[str, Any]:
    try:
        return compare_sentence(payload.model_id, payload.text, payload.rows)
    except Exception as exc:  # pragma: no cover - defensive API failure path
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/action-plan")
def targeted_action_plan(payload: ActionPlanRequest) -> dict[str, str]:
    return {"plan": build_action_plan(payload.aspect, payload.negative_keywords)}
