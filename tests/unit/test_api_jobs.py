import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier

import pytest
from pydantic import TypeAdapter, ValidationError

from winprob.api.jobs import (
    JOB_TTL,
    DoneJob,
    FailedJob,
    IllegalJobTransition,
    Job,
    JobStore,
    PendingJob,
    RunningJob,
)
from winprob.errors import EngineError
from winprob.report.schema import Report

REPORT = Report.model_construct()
T0 = datetime(2026, 11, 6, 12, 0, tzinfo=UTC)
COMMON = {"job_id": "a", "game": "cs2", "created_at": T0}
TIMED = {**COMMON, "started_at": T0, "finished_at": T0}
FAILURE = {"kind": "internal", "reason": "Something went wrong."}


def ticking_clock():
    moments = (T0 + timedelta(seconds=s) for s in range(100))
    return lambda: next(moments)


def advance(store: JobStore, job_id: str, target: str) -> None:
    if target == "pending":
        return
    store.start(job_id)
    if target == "done":
        store.finish(job_id, REPORT)
    if target == "failed":
        store.fail(job_id, "internal", "Something went wrong.")


@pytest.mark.parametrize(
    ("payload", "state"),
    [
        ({**COMMON, "status": "pending"}, PendingJob),
        ({**COMMON, "status": "running", "started_at": T0}, RunningJob),
        ({**TIMED, "status": "done"}, DoneJob),
        ({**TIMED, **FAILURE, "status": "failed"}, FailedJob),
    ],
)
def test_status_selects_the_job_variant(payload, state):
    assert type(TypeAdapter(Job).validate_python(payload)) is state


@pytest.mark.parametrize(
    "payload",
    [
        {**COMMON, "status": "pending", "reason": "Not yet."},
        {**COMMON, "status": "running"},
        {**COMMON, "status": "done", "started_at": T0},
        {**TIMED, "status": "failed", "kind": "internal"},
        {**TIMED, "status": "failed", "kind": "internal", "reason": ""},
        {**TIMED, "status": "failed", "kind": "bad_luck", "reason": "Why."},
        {**TIMED, "status": "cancelled"},
        {**COMMON, "status": "pending", "created_at": datetime(2026, 11, 6)},
    ],
)
def test_illegal_job_shapes_are_rejected(payload):
    with pytest.raises(ValidationError):
        TypeAdapter(Job).validate_python(payload)


def test_status_must_match_the_variant_it_is_built_as():
    with pytest.raises(ValidationError):
        PendingJob.model_validate({**COMMON, "status": "done"})


def test_jobs_are_immutable():
    with pytest.raises(ValidationError):
        PendingJob(**COMMON).game = "valorant"


def test_new_job_is_pending_and_can_be_read_back():
    store = JobStore()

    job = store.create("cs2")

    assert isinstance(job, PendingJob)
    assert store.get(job.job_id) == job


def test_each_job_gets_its_own_id():
    store = JobStore()

    assert store.create("cs2").job_id != store.create("cs2").job_id


def test_unknown_job_reads_as_absent():
    store = JobStore()

    assert store.get("missing") is None
    assert store.report("missing") is None


def test_successful_path_keeps_earlier_fields_and_stamps_each_step():
    store = JobStore(ticking_clock())
    created = store.create("valorant")

    running = store.start(created.job_id)
    done = store.finish(created.job_id, REPORT)

    assert isinstance(done, DoneJob)
    assert store.get(created.job_id) == done
    assert (done.job_id, done.game) == (created.job_id, "valorant")
    assert done.created_at == created.created_at == T0
    assert done.started_at == running.started_at == T0 + timedelta(seconds=1)
    assert done.finished_at == T0 + timedelta(seconds=2)


def test_failed_job_carries_its_kind_and_reason():
    store = JobStore(ticking_clock())
    job_id = store.create("cs2").job_id
    store.start(job_id)

    failed = store.fail(job_id, "input_rejected", "Not a demo.")

    assert isinstance(failed, FailedJob)
    assert store.get(job_id) == failed
    assert (failed.kind, failed.reason) == ("input_rejected", "Not a demo.")
    assert failed.finished_at == T0 + timedelta(seconds=2)


@pytest.mark.parametrize("target", ["pending", "running", "failed"])
def test_report_is_absent_unless_the_job_is_done(target):
    store = JobStore()
    job_id = store.create("cs2").job_id

    advance(store, job_id, target)

    assert store.report(job_id) is None


def test_done_job_has_its_report():
    store = JobStore()
    job_id = store.create("cs2").job_id

    advance(store, job_id, "done")

    assert store.report(job_id) is REPORT


def test_report_is_not_part_of_the_job_payload():
    store = JobStore()
    job_id = store.create("cs2").job_id

    advance(store, job_id, "done")

    job = store.get(job_id)
    assert job is not None
    assert "report" not in job.model_dump()


@pytest.mark.parametrize(
    ("target", "move"),
    [
        ("running", lambda store, job_id: store.start(job_id)),
        ("done", lambda store, job_id: store.start(job_id)),
        ("failed", lambda store, job_id: store.start(job_id)),
        ("pending", lambda store, job_id: store.finish(job_id, REPORT)),
        ("done", lambda store, job_id: store.finish(job_id, REPORT)),
        ("failed", lambda store, job_id: store.finish(job_id, REPORT)),
        ("pending", lambda store, job_id: store.fail(job_id, "internal", "Why.")),
        ("done", lambda store, job_id: store.fail(job_id, "internal", "Why.")),
        ("failed", lambda store, job_id: store.fail(job_id, "internal", "Why.")),
    ],
)
def test_illegal_transition_raises_and_leaves_the_job_unchanged(target, move):
    store = JobStore()
    job_id = store.create("cs2").job_id
    advance(store, job_id, target)
    before = store.get(job_id)
    report_before = store.report(job_id)

    with pytest.raises(IllegalJobTransition):
        move(store, job_id)

    assert store.get(job_id) == before
    assert store.report(job_id) is report_before


def test_transition_of_an_unknown_job_raises():
    with pytest.raises(IllegalJobTransition, match="unknown"):
        JobStore().start("missing")


def test_illegal_transition_is_an_engine_error():
    assert issubclass(IllegalJobTransition, EngineError)


class SettableClock:
    def __init__(self) -> None:
        self.now = T0

    def __call__(self) -> datetime:
        return self.now


def finished_store(target: str) -> tuple[JobStore, SettableClock, str]:
    clock = SettableClock()
    store = JobStore(clock)
    job_id = store.create("cs2").job_id
    advance(store, job_id, target)
    return store, clock, job_id


@pytest.mark.parametrize("target", ["done", "failed"])
def test_finished_job_is_kept_until_just_before_its_lifetime_ends(target):
    store, clock, job_id = finished_store(target)

    clock.now = T0 + JOB_TTL - timedelta(seconds=1)

    assert store.get(job_id) is not None


@pytest.mark.parametrize("target", ["done", "failed"])
def test_finished_job_reads_as_absent_once_its_lifetime_ends(target):
    store, clock, job_id = finished_store(target)

    clock.now = T0 + JOB_TTL

    assert store.get(job_id) is None


def test_report_expires_together_with_its_job():
    store, clock, job_id = finished_store("done")

    clock.now = T0 + JOB_TTL

    assert store.report(job_id) is None
    assert store.get(job_id) is None


def test_lifetime_counts_from_the_end_of_the_job_not_its_creation():
    clock = SettableClock()
    store = JobStore(clock)
    job_id = store.create("cs2").job_id
    store.start(job_id)
    clock.now = T0 + JOB_TTL
    store.finish(job_id, REPORT)

    clock.now = T0 + JOB_TTL + timedelta(seconds=1)

    assert store.report(job_id) is REPORT


@pytest.mark.parametrize("target", ["pending", "running"])
def test_unfinished_job_never_expires(target):
    store, clock, job_id = finished_store(target)

    clock.now = T0 + JOB_TTL * 100

    assert store.get(job_id) is not None


def test_new_submissions_alone_remove_expired_jobs():
    store, clock, job_id = finished_store("done")

    clock.now = T0 + JOB_TTL
    new_id = store.create("cs2").job_id

    assert set(store._jobs) == {new_id}
    assert job_id not in store._reports


def test_expiry_keeps_jobs_that_are_still_alive():
    store, clock, old_id = finished_store("done")
    clock.now = T0 + JOB_TTL - timedelta(seconds=1)
    young_id = store.create("cs2").job_id
    advance(store, young_id, "done")

    clock.now = T0 + JOB_TTL

    assert store.get(old_id) is None
    assert store.report(young_id) is REPORT


def test_only_one_of_many_concurrent_starts_wins():
    def slow_clock():
        time.sleep(0.01)
        return T0

    store = JobStore(slow_clock)
    job_id = store.create("cs2").job_id
    workers = 8
    barrier = Barrier(workers)

    def attempt(_):
        barrier.wait()
        try:
            store.start(job_id)
        except IllegalJobTransition:
            return False
        return True

    with ThreadPoolExecutor(workers) as pool:
        outcomes = list(pool.map(attempt, range(workers)))

    assert outcomes.count(True) == 1
