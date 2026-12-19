from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
import os
import re

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from serving import (DEFAULT_LOTS, PredictionService,
                     AddressNotFound, AmbiguousAddress)


class PredictRequest(BaseModel):
    address: str = Field(min_length=1, max_length=200)
    sale_date: date

    @field_validator("address")
    @classmethod
    def nonempty_address(cls, value):
        if not value.strip():
            raise ValueError("Address cannot be blank")
        return value.strip()

    @field_validator("sale_date", mode="before")
    @classmethod
    def iso_date(cls, value):
        if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError("Use YYYY-MM-DD")
        return date.fromisoformat(value)


def create_app(lots_path=None):
    @asynccontextmanager
    async def lifespan(app):
        source = Path(lots_path or os.environ.get("PLUTO_LOTS", str(DEFAULT_LOTS)))
        app.state.service = PredictionService(source)
        yield

    app = FastAPI(title="Queens Home Sale Prediction", lifespan=lifespan)

    @app.get("/add")
    def add_numbers(a: int, b: int):
        return {"sum": a + b}

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        if request.url.path == "/predict":
            if any(error["loc"][-1] == "sale_date" for error in exc.errors()):
                return JSONResponse(status_code=422, content={
                    "detail": "Invalid sale_date. Use YYYY-MM-DD (a valid calendar date)."
                })
            return JSONResponse(status_code=422, content={
                "detail": "Provide a non-empty address and sale_date."
            })
        from fastapi.exception_handlers import request_validation_exception_handler
        return await request_validation_exception_handler(request, exc)

    @app.post("/predict")
    def predict(payload: PredictRequest, request: Request):
        try:
            return request.app.state.service.predict(payload.address, payload.sale_date)
        except AddressNotFound:
            raise HTTPException(404, "Address not found. Check the Queens street address and ZIP.") from None
        except AmbiguousAddress:
            raise HTTPException(409, "Address matches multiple lots. Include the ZIP or use an unambiguous address.") from None

    return app


app = create_app()
