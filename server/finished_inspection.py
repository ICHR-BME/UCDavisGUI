"""Create zero-shot inspection jobs when a capture printer finishes.

This module does not run AI. It watches printer summaries for a genuine
printing-state -> FINISH transition, copies the newest raw capture frame into a
job directory, and writes request.json last. The separate zero-shot worker owns
model loading and writes result.json back into the same directory.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import os
import pathlib
import re
import tempfile
import threading
import time
import uuid

from . import runs

log = logging.getLogger("server.finished_inspection")

BUSY_STATES = frozenset({"PREPARE", "RUNNING", "PAUSE", "PAUSED", "SLICING"})
FINISHED_STATE = "FINISH"
DEFAULT_TICK_S = 0.5
DEFAULT_SETTLE_S = 3.0
DEFAULT_FRAME_WAIT_S = 30.0
DEFAULT_MAX_SOURCE_AGE_S = 60.0
DEFAULT_PROMPT = "3D printed part . plastic object"
SOURCE_NAME = "source.jpg"
REQUEST_NAME = "request.json"
REPLACE_RETRIES = 5
REPLACE_RETRY_S = 0.05


@dataclass(frozen=True)
class PendingInspection:
    serial: str
    printer_name: str
    expected_part: str
    print_file: str | None
    finished_at: float
    due_at: float
    deadline: float


def _state(value) -> str:
    return str(value or "").strip().upper()


def _utc_iso(epoch_s: float) -> str:
    return datetime.fromtimestamp(epoch_s, timezone.utc).isoformat().replace(
        "+00:00", "Z")


def _safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value).strip())
    return cleaned.strip("-._") or "printer"


def _part_from_summary(summary: dict) -> str:
    """Best-effort part id when no explicit integration default is supplied."""
    raw = summary.get("subtask_name") or summary.get("gcode_file") or "unknown-part"
    name = str(raw).replace("\\", "/").rsplit("/", 1)[-1].strip()
    lower = name.lower()
    for suffix in (".gcode.3mf", ".gcode", ".3mf"):
        if lower.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name.strip() or "unknown-part"


def _atomic_write_bytes(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    temp = pathlib.Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        last_error: OSError | None = None
        for _ in range(REPLACE_RETRIES):
            try:
                os.replace(temp, path)
                return
            except PermissionError as exc:
                last_error = exc
                time.sleep(REPLACE_RETRY_S)
        if last_error is not None:
            raise last_error
    finally:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass


def _atomic_write_json(path: pathlib.Path, payload: dict) -> None:
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8")
    _atomic_write_bytes(path, encoded)


class FinishedInspectionCoordinator:
    """Watch the capture printer and enqueue one worker job per finished print.

    ``expected_part`` is deliberately a single integration-wide override in
    this first step. Later, the queue/profile integration can choose it per
    print. When omitted, the coordinator derives it from subtask_name or
    gcode_file.
    """

    def __init__(
        self,
        registry,
        runs_dir,
        *,
        jobs_dir=None,
        expected_part: str | None = None,
        prompt: str = DEFAULT_PROMPT,
        settle_s: float = DEFAULT_SETTLE_S,
        frame_wait_s: float = DEFAULT_FRAME_WAIT_S,
        max_source_age_s: float = DEFAULT_MAX_SOURCE_AGE_S,
        tick_s: float = DEFAULT_TICK_S,
        clock=time.time,
        frame_finder=runs.newest_frame,
        id_factory=lambda: uuid.uuid4().hex[:8],
    ):
        if settle_s < 0:
            raise ValueError("settle_s must be non-negative")
        if frame_wait_s <= 0:
            raise ValueError("frame_wait_s must be greater than zero")
        if max_source_age_s <= 0:
            raise ValueError("max_source_age_s must be greater than zero")
        if tick_s <= 0:
            raise ValueError("tick_s must be greater than zero")
        if expected_part is not None and not str(expected_part).strip():
            raise ValueError("expected_part must be non-empty when provided")
        if not str(prompt).strip():
            raise ValueError("prompt must be non-empty")

        self.registry = registry
        self.runs_dir = pathlib.Path(runs_dir)
        self.jobs_dir = pathlib.Path(
            jobs_dir or (self.runs_dir / "_inspection" / "jobs"))
        self.expected_part = (
            str(expected_part).strip() if expected_part is not None else None)
        self.prompt = str(prompt).strip()
        self.settle_s = float(settle_s)
        self.frame_wait_s = float(frame_wait_s)
        self.max_source_age_s = float(max_source_age_s)
        self.tick_s = float(tick_s)
        self._clock = clock
        self._frame_finder = frame_finder
        self._id_factory = id_factory
        self._previous: dict[str, str] = {}
        self._pending: dict[str, PendingInspection] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    def _schedule(self, summary: dict, now: float) -> None:
        serial = str(summary.get("serial") or "").strip()
        if not serial:
            return
        expected = self.expected_part or _part_from_summary(summary)
        self._pending[serial] = PendingInspection(
            serial=serial,
            printer_name=str(summary.get("name") or summary.get("host") or serial),
            expected_part=expected,
            print_file=(summary.get("gcode_file") or summary.get("subtask_name")),
            finished_at=now,
            due_at=now + self.settle_s,
            deadline=now + self.settle_s + self.frame_wait_s,
        )
        log.info(
            "finished print detected on %s; inspection frame due in %.1fs",
            serial,
            self.settle_s,
        )

    def _new_job_id(self, pending: PendingInspection) -> str:
        stamp = datetime.fromtimestamp(
            pending.finished_at, timezone.utc).strftime("%Y%m%dT%H%M%S")
        return (
            f"{_safe_component(pending.serial)}-{stamp}-{self._id_factory()}")

    def _create_job(self, pending: PendingInspection, frame_info: dict) -> pathlib.Path:
        frame_path = pathlib.Path(frame_info["path"])
        source = frame_path.read_bytes()
        job_id = self._new_job_id(pending)
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=False)

        # The worker treats request.json as the ready signal. Write the image
        # first, then publish the request atomically last.
        _atomic_write_bytes(job_dir / SOURCE_NAME, source)
        request = {
            "schema_version": 1,
            "inspection_id": job_id,
            "source_image": SOURCE_NAME,
            "expected_part": pending.expected_part,
            "prompt": self.prompt,
            "printer_serial": pending.serial,
            "printer_name": pending.printer_name,
            "print_file": pending.print_file,
            "finished_at": _utc_iso(pending.finished_at),
            "capture_run": frame_info.get("run"),
            "capture_layer": frame_info.get("layer"),
        }
        _atomic_write_json(job_dir / REQUEST_NAME, request)
        log.info("created finished-print inspection job %s", job_id)
        return job_dir

    def _try_pending(self, now: float) -> None:
        for serial, pending in list(self._pending.items()):
            if now < pending.due_at:
                continue
            info = self._frame_finder(self.runs_dir)
            if info is None:
                if now >= pending.deadline:
                    log.error(
                        "no capture frame arrived for finished print on %s; "
                        "inspection job not created",
                        serial,
                    )
                    del self._pending[serial]
                continue
            try:
                mtime = pathlib.Path(info["path"]).stat().st_mtime
            except (KeyError, OSError, TypeError):
                if now >= pending.deadline:
                    log.error("capture frame for %s could not be read", serial)
                    del self._pending[serial]
                continue
            if mtime < pending.finished_at - self.max_source_age_s:
                if now >= pending.deadline:
                    log.error("capture frame for %s is too old", serial)
                    del self._pending[serial]
                continue
            try:
                self._create_job(pending, info)
            except (OSError, ValueError, KeyError) as exc:
                if now >= pending.deadline:
                    log.error("inspection job creation failed for %s: %s", serial, exc)
                    del self._pending[serial]
                else:
                    log.warning("inspection job creation will retry for %s: %s", serial, exc)
                continue
            del self._pending[serial]

    def tick(self) -> None:
        now = self._clock()
        summaries = self.registry.summaries()
        seen: set[str] = set()
        for summary in summaries:
            serial = str(summary.get("serial") or "").strip()
            if not serial:
                continue
            seen.add(serial)
            current = _state(summary.get("gcode_state"))
            previous = self._previous.get(serial)
            # Only the capture printer owns the frame stream used below.
            if (summary.get("capture") and previous in BUSY_STATES
                    and current == FINISHED_STATE):
                self._schedule(summary, now)
            self._previous[serial] = current

        for serial in list(self._previous):
            if serial not in seen:
                self._previous.pop(serial, None)
                self._pending.pop(serial, None)

        self._try_pending(now)

    def _loop(self) -> None:
        while not self._stop.wait(self.tick_s):
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 - one bad tick must not kill it
                log.exception("finished-inspection tick failed: %s", exc)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2)
