import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Semaphore, current_thread

import pytest

from winprob.api.jobs import DoneJob, FailedJob, JobStore, PendingJob, RunningJob
from winprob.api.runner import (
    INTERNAL_REASON,
    JOB_THREAD_PREFIX,
    MAX_CONCURRENT_PARSES,
    JobRunner,
)
from winprob.errors import (
    ArtifactError,
    EngineError,
    InputRejected,
    UpstreamUnavailable,
)
from winprob.report.schema import Report

REPORT = Report.model_construct()
TIMEOUT = 5


class DemoRejected(InputRejected):
    pass


class ParserPanic(BaseException):
    pass


def raising(error: BaseException) -> Callable[[], Report]:
    def work() -> Report:
        raise error

    return work


def settle(runner: JobRunner, store: JobStore, *job_ids: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while not all(isinstance(store.get(i), DoneJob | FailedJob) for i in job_ids):
        assert time.monotonic() < deadline
        time.sleep(0.001)
    runner.shutdown()


def run_to_end(work: Callable[[], Report]) -> tuple[JobStore, str]:
    store = JobStore()
    runner = JobRunner(store)
    job_id = runner.submit("cs2", work).job_id
    settle(runner, store, job_id)
    return store, job_id


def test_submit_returns_the_job_it_created():
    store = JobStore()
    runner = JobRunner(store)

    job = runner.submit("valorant", lambda: REPORT)
    settle(runner, store, job.job_id)

    assert isinstance(job, PendingJob)
    assert job.game == "valorant"
    assert store.get(job.job_id) is not None


def test_successful_work_finishes_the_job_with_its_report():
    store, job_id = run_to_end(lambda: REPORT)

    assert isinstance(store.get(job_id), DoneJob)
    assert store.report(job_id) is REPORT


def test_any_input_rejection_fails_the_job_with_its_own_message():
    store, job_id = run_to_end(raising(DemoRejected("Not a demo.")))

    job = store.get(job_id)
    assert isinstance(job, FailedJob)
    assert (job.kind, job.reason) == ("input_rejected", "Not a demo.")
    assert store.report(job_id) is None


def test_input_rejection_without_a_message_still_ends_the_job():
    store, job_id = run_to_end(raising(DemoRejected()))

    job = store.get(job_id)
    assert isinstance(job, FailedJob)
    assert (job.kind, job.reason) == ("input_rejected", "DemoRejected")


def test_upstream_refusal_fails_the_job_with_its_own_kind_and_message(caplog):
    with caplog.at_level(logging.ERROR, logger="winprob.api.runner"):
        store, job_id = run_to_end(raising(UpstreamUnavailable("Key rejected.")))

    job = store.get(job_id)
    assert isinstance(job, FailedJob)
    assert (job.kind, job.reason) == ("upstream_unavailable", "Key rejected.")
    assert caplog.records == []


def test_upstream_refusal_without_a_message_still_ends_the_job():
    store, job_id = run_to_end(raising(UpstreamUnavailable()))

    job = store.get(job_id)
    assert isinstance(job, FailedJob)
    assert job.reason == "UpstreamUnavailable"


@pytest.mark.parametrize(
    "error",
    [
        EngineError("secret detail"),
        ArtifactError("secret detail"),
        ValueError("secret detail"),
        ParserPanic("secret detail"),
    ],
)
def test_anything_else_is_an_internal_failure_without_its_details(error):
    store, job_id = run_to_end(raising(error))

    job = store.get(job_id)
    assert isinstance(job, FailedJob)
    assert (job.kind, job.reason) == ("internal", INTERNAL_REASON)


@pytest.mark.parametrize("error", [EngineError, ParserPanic])
def test_internal_failure_logs_the_job_id_and_the_stack_trace(error, caplog):
    with caplog.at_level(logging.ERROR, logger="winprob.api.runner"):
        _, job_id = run_to_end(raising(error("secret detail")))

    assert job_id in caplog.text
    assert "secret detail" in caplog.text
    assert caplog.records[0].exc_info is not None


def test_input_rejection_is_not_logged_as_an_error(caplog):
    with caplog.at_level(logging.ERROR, logger="winprob.api.runner"):
        run_to_end(raising(DemoRejected("Not a demo.")))

    assert caplog.records == []


@pytest.mark.parametrize(
    "error", [DemoRejected("No."), EngineError("Bug."), ParserPanic("Panic.")]
)
def test_failed_job_does_not_take_its_worker_down(error):
    store = JobStore()
    runner = JobRunner(store, workers=1)

    runner.submit("cs2", raising(error))
    next_id = runner.submit("cs2", lambda: REPORT).job_id
    settle(runner, store, next_id)

    assert isinstance(store.get(next_id), DoneJob)


def test_jobs_above_the_limit_wait_in_pending():
    store = JobStore()
    runner = JobRunner(store)
    started = Semaphore(0)
    release = Event()

    def work() -> Report:
        started.release()
        assert release.wait(TIMEOUT)
        return REPORT

    jobs = [runner.submit("cs2", work) for _ in range(MAX_CONCURRENT_PARSES + 1)]
    for _ in range(MAX_CONCURRENT_PARSES):
        assert started.acquire(timeout=TIMEOUT)

    states = [type(store.get(job.job_id)) for job in jobs]
    release.set()
    settle(runner, store, *(job.job_id for job in jobs))

    assert states.count(RunningJob) == MAX_CONCURRENT_PARSES
    assert states.count(PendingJob) == 1
    assert all(isinstance(store.get(job.job_id), DoneJob) for job in jobs)


def test_direct_run_waits_for_a_free_worker_like_any_job():
    runner = JobRunner(JobStore(), workers=1)
    release = Event()
    order: list[str] = []

    def blocking() -> Report:
        assert release.wait(TIMEOUT)
        return REPORT

    runner.submit("cs2", blocking)
    with ThreadPoolExecutor(1) as caller:
        direct = caller.submit(runner.run, lambda: order.append("run"))
        time.sleep(0.05)
        order.append("released")
        release.set()
        direct.result(TIMEOUT)
    runner.shutdown()

    assert order == ["released", "run"]


def test_direct_run_returns_the_result_from_a_pool_thread():
    runner = JobRunner(JobStore())

    name = runner.run(lambda: current_thread().name)
    runner.shutdown()

    assert name.startswith(JOB_THREAD_PREFIX)


def test_direct_run_raises_the_original_error():
    runner = JobRunner(JobStore())

    with pytest.raises(EngineError, match="Bug."):
        runner.run(raising(EngineError("Bug.")))
    runner.shutdown()


def test_shutdown_drops_jobs_that_have_not_started():
    store = JobStore()
    runner = JobRunner(store, workers=1)
    started = Event()
    release = Event()

    def blocking() -> Report:
        started.set()
        assert release.wait(TIMEOUT)
        return REPORT

    running_id = runner.submit("cs2", blocking).job_id
    assert started.wait(TIMEOUT)
    queued_id = runner.submit("cs2", lambda: REPORT).job_id
    with ThreadPoolExecutor(1) as caller:
        stopping = caller.submit(runner.shutdown)
        time.sleep(0.05)
        release.set()
        stopping.result(TIMEOUT)

    assert isinstance(store.get(running_id), DoneJob)
    assert isinstance(store.get(queued_id), PendingJob)


def test_shutdown_waits_for_running_work():
    store = JobStore()
    runner = JobRunner(store)
    started = Event()

    def slow() -> Report:
        started.set()
        time.sleep(0.05)
        return REPORT

    job_id = runner.submit("cs2", slow).job_id
    assert started.wait(TIMEOUT)
    runner.shutdown()

    assert isinstance(store.get(job_id), DoneJob)
