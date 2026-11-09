import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import requests

from winprob.paths import DEMO_DIR

PORT = 8765
BASE = f"http://127.0.0.1:{PORT}/api"
PING_INTERVAL_SEC = 0.02
POLL_INTERVAL_SEC = 0.5
IDLE_SEC = 10
STARTUP_TIMEOUT_SEC = 300
JOB_TIMEOUT_SEC = 300
REQUEST_TIMEOUT_SEC = 120
RESPONSIVE_LIMIT_SEC = 1.0


@dataclass(frozen=True)
class Sample:
    at: float
    latency: float


class Timer(threading.Thread):
    def __init__(self, path: str, interval: float) -> None:
        super().__init__(daemon=True)
        self.path = path
        self.interval = interval
        self.samples: list[Sample] = []
        self.finished = threading.Event()

    def run(self) -> None:
        with requests.Session() as session:
            while not self.finished.is_set():
                started = time.perf_counter()
                session.get(BASE + self.path, timeout=REQUEST_TIMEOUT_SEC)
                self.samples.append(Sample(started, time.perf_counter() - started))
                self.finished.wait(self.interval)

    def stop(self) -> None:
        self.finished.set()
        self.join()


def quantile(values: list[float], q: float) -> float:
    return values[min(len(values) - 1, int(q * len(values)))]


def line(label: str, samples: list[Sample], start: float, end: float) -> float:
    window = [s for s in samples if start <= s.at <= end]
    values = sorted(s.latency * 1000 for s in window)
    worst = max(window, key=lambda s: s.latency)
    print(
        f"{label:<26} n={len(values):>6}  p50={quantile(values, 0.5):>9.1f}  "
        f"p95={quantile(values, 0.95):>9.1f}  p99={quantile(values, 0.99):>9.1f}  "
        f"max={values[-1]:>9.1f} ms  "
        f"at +{worst.at - start:.1f} s of {end - start:.1f} s"
    )
    return values[-1] / 1000


def upload(demo: Path) -> str:
    with demo.open("rb") as file:
        response = requests.post(
            f"{BASE}/jobs/cs2",
            data=file,
            headers={"Content-Type": "application/octet-stream"},
            timeout=JOB_TIMEOUT_SEC,
        )
    response.raise_for_status()
    return response.json()["job_id"]


def wait_for_jobs(job_ids: list[str]) -> None:
    deadline = time.monotonic() + JOB_TIMEOUT_SEC
    remaining = set(job_ids)
    while remaining:
        if time.monotonic() > deadline:
            raise SystemExit(f"Jobs still unfinished: {remaining}")
        for job_id in sorted(remaining):
            job = requests.get(
                f"{BASE}/jobs/{job_id}", timeout=REQUEST_TIMEOUT_SEC
            ).json()
            if job["status"] == "failed":
                raise SystemExit(f"Job failed: {job['kind']}: {job['reason']}")
            if job["status"] == "done":
                remaining.discard(job_id)
        time.sleep(POLL_INTERVAL_SEC)


def wait_until_ready(server: subprocess.Popen, log: Path) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT_SEC
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit(log.read_text(encoding="utf-8", errors="replace"))
        try:
            requests.get(f"{BASE}/ping", timeout=1).raise_for_status()
            return
        except requests.RequestException:
            time.sleep(0.5)
    raise SystemExit("The server did not start in time.")


def measure(label: str, demos: list[Path], ping: Timer, status: Timer) -> float:
    upload_start = time.perf_counter()
    with ThreadPoolExecutor(len(demos)) as pool:
        job_ids = list(pool.map(upload, demos))
    parse_start = time.perf_counter()
    wait_for_jobs(job_ids)
    parse_end = time.perf_counter()
    during_upload = line(
        f"{label} upload ping", ping.samples, upload_start, parse_start
    )
    during_parse = line(f"{label} parse ping", ping.samples, parse_start, parse_end)
    line(f"{label} parse status", status.samples, parse_start, parse_end)
    return max(during_upload, during_parse)


def main() -> None:
    demos = sorted(DEMO_DIR.glob("*.dem"), key=lambda p: p.stat().st_size)[-2:]
    print("Demos:", [f"{d.name} ({d.stat().st_size / 1024**2:.0f} MB)" for d in demos])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
        log = Path(temporary) / "server.log"
        with log.open("w", encoding="utf-8") as output:
            server = subprocess.Popen(  # noqa: S603
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "winprob.api.app:create_app",
                    "--factory",
                    "--port",
                    str(PORT),
                ],
                env={**os.environ, "WINPROB_UPLOADS_DIR": temporary + "/uploads"},
                stdout=output,
                stderr=output,
            )
            try:
                started = time.perf_counter()
                wait_until_ready(server, log)
                print(f"Server ready after {time.perf_counter() - started:.1f} s")
                ping = Timer("/ping", PING_INTERVAL_SEC)
                status = Timer("/jobs/unknown", POLL_INTERVAL_SEC)
                ping.start()
                status.start()
                idle_start = time.perf_counter()
                time.sleep(IDLE_SEC)
                line("idle ping", ping.samples, idle_start, time.perf_counter())
                measure("one demo", demos[-1:], ping, status)
                worst = measure("two demos", demos, ping, status)
                ping.stop()
                status.stop()
                verdict = "threads stay" if worst < RESPONSIVE_LIMIT_SEC else "stalls"
                print(f"Worst ping with two parses: {worst:.3f} s -> {verdict}")
            finally:
                server.terminate()
                server.wait()


if __name__ == "__main__":
    main()
