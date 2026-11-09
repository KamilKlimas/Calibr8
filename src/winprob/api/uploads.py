import asyncio
import hashlib
import re
from collections.abc import AsyncIterable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from winprob.errors import InputRejected

MAX_UPLOAD_BYTES = 1024**3
"""The largest corpus demo is 707 MB."""

GENERATED_NAME = re.compile(r"[0-9a-f]{32}\.dem")


class UploadTooLarge(InputRejected):
    pass


@dataclass(frozen=True)
class SavedUpload:
    path: Path
    sha256: str


async def save_upload(
    chunks: AsyncIterable[bytes], directory: Path, limit: int = MAX_UPLOAD_BYTES
) -> SavedUpload:
    """Counts on the way in, so an oversized transfer stops at the limit."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{uuid4().hex}.dem"
    digest = hashlib.sha256()
    total = 0

    try:
        with path.open("xb") as file:

            def absorb(chunk: bytes) -> None:
                digest.update(chunk)
                file.write(chunk)

            async for chunk in chunks:
                total += len(chunk)
                if total > limit:
                    raise UploadTooLarge(f"The file is over the {limit} byte limit.")
                await asyncio.to_thread(absorb, chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return SavedUpload(path, digest.hexdigest())


def clear_uploads(directory: Path) -> None:
    """Generated names only, so a misconfigured directory cannot lose real demos."""
    if not directory.is_dir():
        return
    for path in directory.iterdir():
        if GENERATED_NAME.fullmatch(path.name) and path.is_file():
            path.unlink()
