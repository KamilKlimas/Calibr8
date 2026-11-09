import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from winprob.api.jobs import JobStore, PendingJob
from winprob.errors import InputRejected, UpstreamUnavailable
from winprob.report.schema import GameName, Report

logger = logging.getLogger(__name__)

MAX_CONCURRENT_PARSES = 2
"""One large demo peaks at ~1.4 GiB, so the pool size is a memory limit."""

INTERNAL_REASON = "The server failed to process this job."
JOB_THREAD_PREFIX = "winprob-job"


class JobRunner:
    """The only way to run a parse, so the memory limit has no back door."""

    def __init__(self, store: JobStore, workers: int = MAX_CONCURRENT_PARSES) -> None:
        self._store = store
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix=JOB_THREAD_PREFIX)

    def submit(self, game: GameName, work: Callable[[], Report]) -> PendingJob:
        job = self._store.create(game)
        self._pool.submit(self._run_job, job.job_id, work)
        return job

    def run[T](self, work: Callable[[], T]) -> T:
        return self._pool.submit(work).result()

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)

    def _run_job(self, job_id: str, work: Callable[[], Report]) -> None:
        self._store.start(job_id)
        try:
            report = work()
        except InputRejected as error:
            reason = str(error) or type(error).__name__
            self._store.fail(job_id, "input_rejected", reason)
        except UpstreamUnavailable as error:
            reason = str(error) or type(error).__name__
            self._store.fail(job_id, "upstream_unavailable", reason)
        # A Rust parser panic is a BaseException; missing it would strand the job.
        except BaseException:
            logger.exception("Job %s failed", job_id)
            self._store.fail(job_id, "internal", INTERNAL_REASON)
        else:
            self._store.finish(job_id, report)
