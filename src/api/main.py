from __future__ import annotations

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from src.api.config import get_settings
from src.api.schemas import ExtractRequest, ExtractResponse, HealthResponse
from src.api.service import BanglaMedNERService, ModelArtifactUnavailableError


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.ner_service = BanglaMedNERService(settings=get_settings())
    yield


app = FastAPI(
    title="BanglaMedNER-LIVE API",
    description=(
        "Cross-lingual Bangla & Banglish Medical Named Entity Recognition and "
        "Standardized English Clinical Concept Mapping REST API."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def get_service(request: Request) -> BanglaMedNERService:
    service = getattr(request.app.state, "ner_service", None)
    if service is None:
        service = BanglaMedNERService(settings=get_settings())
        request.app.state.ner_service = service
    return service


@app.exception_handler(ModelArtifactUnavailableError)
async def artifact_unavailable_handler(_: Request, exc: ModelArtifactUnavailableError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(request: Request) -> HealthResponse:
    service = get_service(request)
    return service.health()


@app.post("/extract", response_model=ExtractResponse, tags=["NER & Concept Mapping"])
def extract_entities(payload: ExtractRequest, request: Request) -> ExtractResponse:
    service = get_service(request)
    try:
        return service.analyze(payload)
    except ModelArtifactUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failure: {exc}") from exc


@app.post("/predict", response_model=ExtractResponse, tags=["NER & Concept Mapping"])
def predict_entities(payload: ExtractRequest, request: Request) -> ExtractResponse:
    return extract_entities(payload, request)
