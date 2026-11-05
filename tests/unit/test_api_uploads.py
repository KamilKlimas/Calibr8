import asyncio
import hashlib
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from winprob.api.uploads import SavedUpload, UploadTooLarge, save_upload
from winprob.errors import InputRejected


async def stream(*chunks: bytes) -> AsyncIterator[bytes]:
    for chunk in chunks:
        yield chunk


def save(chunks, directory: Path, limit: int = 10) -> SavedUpload:
    return asyncio.run(save_upload(chunks, directory, limit))


def test_chunks_are_written_in_order_to_a_new_file(tmp_path):
    upload = save(stream(b"ab", b"cd"), tmp_path)

    assert upload.path.read_bytes() == b"abcd"


def test_hash_covers_every_chunk_as_one_file(tmp_path):
    upload = save(stream(b"ab", b"cd"), tmp_path)

    assert upload.sha256 == hashlib.sha256(b"abcd").hexdigest()


def test_missing_uploads_directory_is_created(tmp_path):
    upload = save(stream(b"ab"), tmp_path / "a" / "b")

    assert upload.path.is_file()


def test_saved_name_is_generated_and_stays_in_the_directory(tmp_path):
    first = save(stream(b"a"), tmp_path).path
    second = save(stream(b"a"), tmp_path).path

    assert first != second
    assert first.parent == tmp_path
    assert first.suffix == ".dem"
    assert len(first.stem) == 32
    assert all(c in "0123456789abcdef" for c in first.stem)


def test_file_exactly_at_the_limit_is_accepted(tmp_path):
    upload = save(stream(b"12345", b"67890"), tmp_path, limit=10)

    assert upload.path.stat().st_size == 10


def test_file_over_the_limit_is_rejected_and_nothing_stays_on_disk(tmp_path):
    with pytest.raises(UploadTooLarge):
        save(stream(b"12345", b"678901"), tmp_path, limit=10)

    assert list(tmp_path.iterdir()) == []


def test_transfer_stops_at_the_chunk_that_crosses_the_limit(tmp_path):
    read: list[bytes] = []

    async def counted() -> AsyncIterator[bytes]:
        for chunk in (b"123456", b"123456", b"123456"):
            read.append(chunk)
            yield chunk

    with pytest.raises(UploadTooLarge):
        save(counted(), tmp_path, limit=10)

    assert len(read) == 2


def test_interrupted_transfer_leaves_nothing_on_disk(tmp_path):
    async def interrupted() -> AsyncIterator[bytes]:
        yield b"12"
        raise ConnectionError("client left")

    with pytest.raises(ConnectionError):
        save(interrupted(), tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_oversized_upload_is_an_input_rejection():
    assert issubclass(UploadTooLarge, InputRejected)
