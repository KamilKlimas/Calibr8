from pathlib import PurePath

from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from starlette.types import Scope

HASHED_DIR = "assets"
"""Vite hashes content into every file name here, so a name never changes content."""

IMMUTABLE = "public, max-age=31536000, immutable"
REVALIDATE = "no-cache"


class FrontendFiles(StaticFiles):
    """A rebuilt image must not serve a cached index.html naming deleted assets."""

    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        hashed = PurePath(path).parts[:1] == (HASHED_DIR,)
        response.headers["Cache-Control"] = IMMUTABLE if hashed else REVALIDATE
        return response
