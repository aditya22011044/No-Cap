"""Media upload endpoints + stored-file serving."""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.app.api.deps import ServicesDep
from backend.app.schemas.common import UploadResponse
from backend.app.services.media_service import infer_media_kind
from src.utils.errors import ValidationError

router = APIRouter(tags=["upload"])


async def _store(container: ServicesDep, file: UploadFile, expected_kind: str) -> UploadResponse:
    kind = infer_media_kind(file.content_type, file.filename)
    if kind != expected_kind:
        raise ValidationError(
            f"Expected {expected_kind} upload but received {kind}.",
            hint=f"Send the file to /upload/{expected_kind}.",
            context={"expected": expected_kind, "actual": kind},
        )
    data = await file.read()
    meta = container.media.save_upload(
        filename=file.filename,
        content_type=file.content_type,
        data=data,
    )
    return UploadResponse(**meta)


@router.post("/upload/image", response_model=UploadResponse)
async def upload_image(container: ServicesDep, file: UploadFile = File(...)) -> UploadResponse:
    """Validate and store an uploaded image."""

    return await _store(container, file, "image")


@router.post("/upload/video", response_model=UploadResponse)
async def upload_video(container: ServicesDep, file: UploadFile = File(...)) -> UploadResponse:
    """Validate and store an uploaded video."""

    return await _store(container, file, "video")


@router.get("/upload/files/{file_id}")
def serve_file(file_id: str, container: ServicesDep) -> FileResponse:
    """Serve a previously uploaded file by its ``file_id``."""

    path = container.media.stored_path(file_id)
    if path is None:
        raise HTTPException(status_code=404, detail=f"Unknown upload '{file_id}'.")
    return FileResponse(path)


__all__ = ["router"]
