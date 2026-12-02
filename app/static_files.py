"""Serve portal assets without consulting host-specific MIME registry settings."""

from __future__ import annotations

import os
from pathlib import Path

from starlette.datastructures import Headers
from starlette.responses import FileResponse, Response
from starlette.staticfiles import NotModifiedResponse, StaticFiles
from starlette.types import Scope

MEDIA_TYPES = {
    ".css": "text/css", ".js": "application/javascript", ".html": "text/html",
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml", ".ico": "image/x-icon", ".json": "application/json",
    ".woff": "font/woff", ".woff2": "font/woff2",
}


class PortalStaticFiles(StaticFiles):
    def file_response(self, full_path: str | os.PathLike, stat_result: os.stat_result,
                      scope: Scope, status_code: int = 200) -> Response:
        response = FileResponse(full_path, status_code=status_code, stat_result=stat_result,
                                media_type=MEDIA_TYPES.get(Path(full_path).suffix.lower(), "application/octet-stream"))
        if self.is_not_modified(response.headers, Headers(scope=scope)):
            return NotModifiedResponse(response.headers)
        return response
