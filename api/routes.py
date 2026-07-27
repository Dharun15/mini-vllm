from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from api.schemas import (
    GenerateRequest,
    GenerateResponse,
)

from engine.engine import InferenceEngine

router = APIRouter()

engine = InferenceEngine()


@router.post(
    "/generate",
    response_model=GenerateResponse,
)
def generate(request: GenerateRequest):

    return engine.generate(
        prompt=request.prompt,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
    )


@router.post("/stream")
def stream(request: GenerateRequest):

    return StreamingResponse(
        engine.stream(
            prompt=request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
        ),
        media_type="text/plain",
    )


@router.get("/health")
def health():

    return {"status": "healthy"}