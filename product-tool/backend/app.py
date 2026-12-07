from __future__ import annotations

import hmac
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from .service import BatchService
from .settings import Settings
from .store import BatchConflict, BatchNotFound


class ImageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(min_length=1, max_length=8192)


class BatchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    batch_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    images: list[ImageInput] = Field(min_length=1, max_length=128)
    save_annotations: bool = False


def create_app(settings: Settings | None = None, *, service: BatchService | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    service = service or BatchService(settings)

    @asynccontextmanager
    async def lifespan(app):
        settings.validate(http=True)
        service.start()  # Model initialization runs in the background; /v1/info remains responsive.
        try:
            yield
        finally:
            service.close()

    app = FastAPI(title="Product Personalizer Worker", version="1", lifespan=lifespan)
    app.state.service = service
    bearer = HTTPBearer(auto_error=False)

    def authenticated(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if settings.worker_mode == "mock" and settings.allow_insecure_mock and not settings.api_token:
            return
        if credentials is None or credentials.scheme.lower() != "bearer" or not hmac.compare_digest(credentials.credentials, settings.api_token):
            raise HTTPException(401, "Bearer token is missing or invalid", headers={"WWW-Authenticate": "Bearer"})

    @app.middleware("http")
    async def request_limits(request, call_next):
        try:
            if int(request.headers.get("content-length", "0")) > 2 * 1024 * 1024:
                return Response("Request body exceeds 2 MiB", status_code=413)
        except ValueError:
            return Response("Invalid Content-Length", status_code=400)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/health")
    def health():
        info = service.info()
        return {"service": info["service"], "status": info["status"], "ready": info["ready"], "engine_mode": info["engine_mode"]}

    @app.get("/v1/info", dependencies=[Depends(authenticated)])
    def info():
        return service.info()

    @app.post("/v1/batches", status_code=202, dependencies=[Depends(authenticated)])
    def submit(body: BatchInput):
        try:
            return service.submit(body.batch_id, [item.model_dump() for item in body.images], body.save_annotations)
        except BatchConflict as error:
            raise HTTPException(409, str(error)) from error
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(503, str(error)) from error

    @app.get("/v1/batches/{batch_id}", dependencies=[Depends(authenticated)])
    def batch(batch_id: str):
        try:
            return service.get(batch_id)
        except BatchNotFound as error:
            raise HTTPException(404, "Batch not found") from error

    @app.post("/v1/batches/{batch_id}/cancel", dependencies=[Depends(authenticated)])
    def cancel(batch_id: str):
        try:
            return service.cancel(batch_id)
        except BatchNotFound as error:
            raise HTTPException(404, "Batch not found") from error

    @app.get("/v1/batches/{batch_id}/annotations/{content_key}", dependencies=[Depends(authenticated)])
    def annotation(batch_id: str, content_key: str):
        try:
            saved = service.get(batch_id)
        except BatchNotFound as error:
            raise HTTPException(404, "Batch not found") from error
        if not any(item.get("annotation_key") == content_key for item in saved["results"]):
            raise HTTPException(404, "Annotation not found in this batch")
        path = service.engine.annotation_file(content_key)
        if path is None:
            raise HTTPException(404, "Annotation file is no longer available")
        return FileResponse(path, media_type="image/jpeg", filename=content_key + ".jpg")

    return app


app = create_app()

