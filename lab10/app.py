"""Run: python -m uvicorn lab10.app:app --host 127.0.0.1 --port 8000."""
from contextlib import asynccontextmanager
from typing import Annotated

import torch
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictFloat

from lab10.model import load_model
from lab10.preprocessing import preprocess

Pixel = Annotated[StrictFloat, Field(ge=-1, le=1, allow_inf_nan=False)]
Row = Annotated[list[Pixel], Field(min_length=28, max_length=28)]
Image = Annotated[list[Row], Field(min_length=28, max_length=28)]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    image: Image = Field(description='28x28 grayscale; (pixel/255 - 0.5)/0.5 in [-1,1]; cast to float32')


class PredictResponse(BaseModel):
    probabilities: Annotated[list[float], Field(min_length=10, max_length=10)]
    prediction: int
    confidence: float


def create_app():
    @asynccontextmanager
    async def lifespan(app):
        torch.set_num_threads(1)
        app.state.model = load_model()
        yield
        del app.state.model

    service = FastAPI(title='Lab 10 Fashion-MNIST inference', version='1.0', lifespan=lifespan)

    @service.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # Do not echo the full image or non-JSON values (NaN/Inf) in errors.
        errors = [{k: e[k] for k in ('loc', 'msg', 'type')} for e in exc.errors()]
        return JSONResponse(status_code=400, content={'detail': errors})

    @service.get('/health')
    def health():
        return {'status': 'ok', 'model': 'lab07/layerwise_25', 'device': 'cpu'}

    @service.post('/predict', response_model=PredictResponse, responses={400: {'description': 'Invalid image or JSON'}})
    def predict(payload: PredictRequest):
        image = preprocess(payload.image)
        with torch.inference_mode():
            probabilities = service.state.model(image).softmax(dim=1)[0].tolist()
        prediction = max(range(10), key=probabilities.__getitem__)
        return dict(probabilities=probabilities, prediction=prediction, confidence=probabilities[prediction])

    # FastAPI defaults to 422; this lab deliberately returns 400 for invalid input.
    schema = service.openapi()
    schema['paths']['/predict']['post']['responses'].pop('422', None)
    service.openapi_schema = schema
    return service


app = create_app()
