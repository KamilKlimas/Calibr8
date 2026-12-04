import asyncio
import errno
import hashlib
import re
from collections.abc import AsyncIterable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from winprob.errors import InputRejected, WinprobError

MAX_UPLOAD_BYTES = 1024**3
"""The largest corpus demo is 707 MB."""

GENERATED_NAME = re.compile(r"[0-9a-f]{32}\.dem")

SIZE_UNITS = (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024))


def size_label(size: int) -> str:
    """Names the largest unit that divides the size exactly, so the label is exact."""
    for unit, unit_bytes in SIZE_UNITS:
        if size >= unit_bytes and size % unit_bytes == 0:
            return f"{size // unit_bytes} {unit}"
    return f"{size} bytes"


class UploadTooLarge(InputRejected):
    pass


class UploadStorageFull(WinprobError):
    """The server ran out of disk, so neither the user nor the engine is at fault."""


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
    except BaseException as error:
        path.unlink(missing_ok=True)
        if isinstance(error, OSError) and error.errno == errno.ENOSPC:
            raise UploadStorageFull("The server has no disk space left.") from error
        raise
    return SavedUpload(path, digest.hexdigest())


def clear_uploads(directory: Path) -> None:
    """Generated names only, so a misconfigured directory cannot lose real demos."""
    if not directory.is_dir():
        return
    for path in directory.iterdir():
        if GENERATED_NAME.fullmatch(path.name) and path.is_file():
            path.unlink()
