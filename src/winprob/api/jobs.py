from collections.abc import Callable
from datetime import UTC, datetime
from threading import Lock
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from winprob.errors import EngineError
from winprob.report.schema import GameName, Report

FailureKind = Literal["input_rejected", "upstream_unavailable", "internal"]


class IllegalJobTransition(EngineError):
    pass


class JobModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, json_schema_serialization_defaults_required=True
    )

    job_id: str
    game: GameName
    created_at: AwareDatetime


class PendingJob(JobModel):
    status: Literal["pending"] = "pending"


class RunningJob(JobModel):
    status: Literal["running"] = "running"
    started_at: AwareDatetime


class DoneJob(JobModel):
    status: Literal["done"] = "done"
    started_at: AwareDatetime
    finished_at: AwareDatetime


class FailedJob(JobModel):
    status: Literal["failed"] = "failed"
    started_at: AwareDatetime
    finished_at: AwareDatetime
    kind: FailureKind
    reason: str = Field(min_length=1)


Job = Annotated[
    PendingJob | RunningJob | DoneJob | FailedJob, Field(discriminator="status")
]


def utc_now() -> datetime:
    return datetime.now(UTC)


class JobStore:
    """One process only: pool threads write jobs while request threads read them."""

    def __init__(self, clock: Callable[[], datetime] = utc_now) -> None:
        self._clock = clock
        self._lock = Lock()
        self._jobs: dict[str, Job] = {}
        self._reports: dict[str, Report] = {}

    def create(self, game: GameName) -> PendingJob:
        job = PendingJob(job_id=uuid4().hex, game=game, created_at=self._clock())
        with self._lock:
            self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def report(self, job_id: str) -> Report | None:
        with self._lock:
            return self._reports.get(job_id)

    def start(self, job_id: str) -> RunningJob:
        with self._lock:
            pending = self._require(job_id, PendingJob)
            job = RunningJob(
                job_id=pending.job_id,
                game=pending.game,
                created_at=pending.created_at,
                started_at=self._clock(),
            )
            self._jobs[job_id] = job
        return job

    def finish(self, job_id: str, report: Report) -> DoneJob:
        with self._lock:
            running = self._require(job_id, RunningJob)
            job = DoneJob(
                job_id=running.job_id,
                game=running.game,
                created_at=running.created_at,
                started_at=running.started_at,
                finished_at=self._clock(),
            )
            self._jobs[job_id] = job
            self._reports[job_id] = report
        return job

    def fail(self, job_id: str, kind: FailureKind, reason: str) -> FailedJob:
        with self._lock:
            running = self._require(job_id, RunningJob)
            job = FailedJob(
                job_id=running.job_id,
                game=running.game,
                created_at=running.created_at,
                started_at=running.started_at,
                finished_at=self._clock(),
                kind=kind,
                reason=reason,
            )
            self._jobs[job_id] = job
        return job

    def _require[S: JobModel](self, job_id: str, state: type[S]) -> S:
        job = self._jobs.get(job_id)
        if not isinstance(job, state):
            found = "unknown" if job is None else job.status
            raise IllegalJobTransition(
                f"Job {job_id} must be {state.__name__}, found {found}."
            )
        return job
