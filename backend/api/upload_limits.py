from pathlib import Path
from fastapi.responses import JSONResponse
from config import settings

UPLOAD_PATH = "/upload"
UPLOAD_CHUNK_BYTES = 1024 * 1024
MULTIPART_OVERHEAD_BYTES = 64 * 1024


class UploadTooLargeError(Exception):
    pass


def max_upload_bytes() -> int:
    return settings.max_upload_mb * 1024 * 1024


def save_upload(source, destination: Path, limit: int) -> int:
    written = 0
    with open(destination, "wb") as f:
        while chunk := source.read(UPLOAD_CHUNK_BYTES):
            written += len(chunk)
            if written > limit:
                raise UploadTooLargeError
            f.write(chunk)
    return written


async def reject_oversized_upload(request, call_next):
    if request.method == "POST" and request.url.path == UPLOAD_PATH:
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > max_upload_bytes() + MULTIPART_OVERHEAD_BYTES:
            return JSONResponse(
                status_code=413,
                content={"detail": f"File is larger than {settings.max_upload_mb} MB"},
            )
    return await call_next(request)
