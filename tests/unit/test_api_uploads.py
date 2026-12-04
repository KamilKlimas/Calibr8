import asyncio
import errno
import hashlib
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from winprob.api.uploads import (
    SavedUpload,
    UploadStorageFull,
    UploadTooLarge,
    clear_uploads,
    save_upload,
    size_label,
)
from winprob.errors import EngineError, InputRejected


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


class DiskFullAfterFirstWrite:
    def __init__(self, file):
        self.file = file
        self.writes = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def write(self, chunk: bytes) -> int:
        if self.writes:
            raise OSError(errno.ENOSPC, "No space left on device")
        self.writes += 1
        return self.file.write(chunk)


@pytest.fixture
def full_disk(monkeypatch):
    real_open = Path.open
    monkeypatch.setattr(
        Path,
        "open",
        lambda self, *args, **kwargs: DiskFullAfterFirstWrite(
            real_open(self, *args, **kwargs)
        ),
    )


def test_full_disk_is_a_named_error_and_the_partial_file_is_deleted(
    tmp_path, full_disk
):
    with pytest.raises(UploadStorageFull) as raised:
        save(stream(b"12", b"34"), tmp_path)

    assert isinstance(raised.value.__cause__, OSError)
    assert raised.value.__cause__.errno == errno.ENOSPC
    assert list(tmp_path.iterdir()) == []


def test_other_os_errors_are_not_reported_as_a_full_disk(tmp_path):
    async def failing() -> AsyncIterator[bytes]:
        yield b"12"
        raise PermissionError(errno.EACCES, "Permission denied")

    with pytest.raises(PermissionError):
        save(failing(), tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_full_disk_is_neither_the_users_fault_nor_an_engine_bug():
    assert not issubclass(UploadStorageFull, InputRejected)
    assert not issubclass(UploadStorageFull, EngineError)


def test_clearing_removes_every_file_that_upload_saving_generated(tmp_path):
    save(stream(b"a"), tmp_path)
    save(stream(b"b"), tmp_path)

    clear_uploads(tmp_path)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "name",
    [
        "furia-vs-vitality-m1-mirage.dem",
        "notes.txt",
        f"{'a' * 32}.json",
        f"{'a' * 31}.dem",
        f"{'A' * 32}.dem",
    ],
)
def test_clearing_keeps_files_the_server_did_not_name(tmp_path, name):
    kept = tmp_path / name
    kept.write_bytes(b"keep")

    clear_uploads(tmp_path)

    assert kept.read_bytes() == b"keep"


def test_clearing_leaves_a_directory_with_a_generated_name(tmp_path):
    folder = tmp_path / f"{'a' * 32}.dem"
    folder.mkdir()

    clear_uploads(tmp_path)

    assert folder.is_dir()


def test_clearing_a_missing_directory_does_nothing(tmp_path):
    clear_uploads(tmp_path / "missing")

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("size", "label"),
    [
        (1024**3, "1 GiB"),
        (3 * 1024**2, "3 MiB"),
        (1536 * 1024, "1536 KiB"),
        (1024, "1 KiB"),
        (1000, "1000 bytes"),
        (1025, "1025 bytes"),
    ],
)
def test_size_label_uses_the_largest_unit_that_divides_the_size(size, label):
    assert size_label(size) == label
