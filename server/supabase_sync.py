"""Synchronize completed zero-shot inspection jobs to Supabase.

The zero-shot worker writes ``result.json`` atomically into a job directory.
This module watches those completed jobs, uploads their images to a private
Supabase Storage bucket, then upserts one traceability row into Postgres.

Supabase is downstream only: a network or credential failure never removes or
modifies the local inspection result. Failed deliveries are recorded in
``supabase_sync.json`` and retried with bounded exponential backoff.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import math
import mimetypes
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Protocol

log = logging.getLogger("server.supabase_sync")

REQUEST_FILE = "request.json"
RESULT_FILE = "result.json"
SYNC_FILE = "supabase_sync.json"
DEFAULT_POLL_S = 2.0
DEFAULT_RETRY_S = 10.0
DEFAULT_MAX_RETRY_S = 300.0
REPLACE_RETRIES = 5
REPLACE_RETRY_S = 0.05


class SupabaseGatewayProtocol(Protocol):
    def upload_file(
        self,
        local_path: Path,
        remote_path: str,
        *,
        content_type: str,
    ) -> None:
        ...

    def upsert_record(self, record: dict[str, Any]) -> None:
        ...


class SupabaseGateway:
    """Thin adapter around the official ``supabase-py`` client.

    The adapter exists so the coordinator can be unit-tested without importing
    the SDK or touching a network. Credentials are accepted only through the
    constructor/from_env and are never stored in sync files or logs.
    """

    def __init__(self, client, *, table: str, bucket: str):
        if not str(table).strip():
            raise ValueError("Supabase table name must not be empty")
        if not str(bucket).strip():
            raise ValueError("Supabase bucket name must not be empty")
        self.client = client
        self.table = str(table).strip()
        self.bucket = str(bucket).strip()

    @classmethod
    def from_env(
        cls,
        *,
        table: str = "inspection_records",
        bucket: str = "inspection-images",
    ) -> "SupabaseGateway":
        url = os.environ.get("SUPABASE_URL", "").strip()
        key = os.environ.get("SUPABASE_SECRET_KEY", "").strip()
        if not url:
            raise ValueError("SUPABASE_URL is required")
        if not key:
            raise ValueError("SUPABASE_SECRET_KEY is required")

        # Delayed import keeps the server's ordinary unit tests independent
        # from the optional cloud client until Supabase sync is enabled.
        from supabase import create_client

        return cls(create_client(url, key), table=table, bucket=bucket)

    def upload_file(
        self,
        local_path: Path,
        remote_path: str,
        *,
        content_type: str,
    ) -> None:
        with local_path.open("rb") as handle:
            (
                self.client.storage
                .from_(self.bucket)
                .upload(
                    path=remote_path,
                    file=handle,
                    file_options={
                        "content-type": content_type,
                        "cache-control": "3600",
                        "upsert": "true",
                    },
                )
            )

    def upsert_record(self, record: dict[str, Any]) -> None:
        # inspection_id is the table primary key, so retries update the same
        # record rather than creating duplicates.
        self.client.table(self.table).upsert(record).execute()


def _utc_now(epoch_s: float | None = None) -> str:
    when = time.time() if epoch_s is None else epoch_s
    return datetime.fromtimestamp(when, timezone.utc).isoformat().replace(
        "+00:00", "Z")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return payload


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    temp = Path(temp_name)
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


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8")
    _atomic_write_bytes(path, encoded)


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def _integer(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _resolve_inside(job_dir: Path, relative_name: str) -> Path:
    candidate_name = Path(str(relative_name))
    if candidate_name.is_absolute():
        raise ValueError("inspection image path must be relative")
    root = job_dir.resolve()
    candidate = (job_dir / candidate_name).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("inspection image path cannot leave the job directory") from exc
    return candidate


def build_record(
    request: dict[str, Any],
    result: dict[str, Any],
    *,
    storage_paths: dict[str, str | None],
    now_iso: str,
) -> dict[str, Any]:
    """Map the worker contract into the ``inspection_records`` schema."""
    inspection_id = str(
        result.get("inspection_id") or request.get("inspection_id") or ""
    ).strip()
    if not inspection_id:
        raise ValueError("inspection_id is required")
    printer_serial = str(request.get("printer_serial") or "").strip()
    if not printer_serial:
        raise ValueError("printer_serial is required for traceability")

    return {
        "inspection_id": inspection_id,
        "printer_serial": printer_serial,
        "printer_name": request.get("printer_name"),
        "print_file": request.get("print_file"),
        "print_finished_at": request.get("finished_at"),
        "inspection_completed_at": result.get("completed_at"),
        "status": str(result.get("status") or "ERROR"),
        "decision": result.get("decision"),
        "reason": result.get("reason"),
        "expected_part": result.get("expected_part") or request.get("expected_part"),
        "detected_part": result.get("detected_part"),
        "reference_id": result.get("reference_id"),
        "distance": _number(result.get("distance")),
        "quality_threshold": _number(result.get("quality_threshold")),
        "identity_threshold": _number(result.get("identity_threshold")),
        "inference_ms": _number(result.get("inference_ms")),
        "segmentation_found": (
            bool(result.get("segmentation_found"))
            if result.get("segmentation_found") is not None
            else None
        ),
        "error": result.get("error"),
        "capture_run": request.get("capture_run"),
        "capture_layer": _integer(request.get("capture_layer")),
        "source_image_path": storage_paths.get("source_image_path"),
        "mask_image_path": storage_paths.get("mask_image_path"),
        "annotated_image_path": storage_paths.get("annotated_image_path"),
        "raw_request": request,
        "raw_result": result,
        "updated_at": now_iso,
    }


class SupabaseSyncCoordinator:
    """Upload completed inspection jobs without blocking FastAPI."""

    def __init__(
        self,
        jobs_dir: str | Path,
        gateway: SupabaseGatewayProtocol,
        *,
        poll_s: float = DEFAULT_POLL_S,
        retry_s: float = DEFAULT_RETRY_S,
        max_retry_s: float = DEFAULT_MAX_RETRY_S,
        clock=time.time,
    ) -> None:
        if poll_s <= 0:
            raise ValueError("poll_s must be greater than zero")
        if retry_s <= 0:
            raise ValueError("retry_s must be greater than zero")
        if max_retry_s < retry_s:
            raise ValueError("max_retry_s must be at least retry_s")
        self.jobs_dir = Path(jobs_dir)
        self.gateway = gateway
        self.poll_s = float(poll_s)
        self.retry_s = float(retry_s)
        self.max_retry_s = float(max_retry_s)
        self._clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    def _sync_state(self, job_dir: Path) -> dict[str, Any]:
        path = job_dir / SYNC_FILE
        if not path.is_file():
            return {}
        try:
            return _read_json(path)
        except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError):
            return {}

    def pending_job_dirs(self) -> list[Path]:
        now = self._clock()
        pending: list[Path] = []
        for job_dir in sorted(self.jobs_dir.iterdir()):
            if not job_dir.is_dir():
                continue
            if not (job_dir / REQUEST_FILE).is_file():
                continue
            if not (job_dir / RESULT_FILE).is_file():
                continue
            state = self._sync_state(job_dir)
            if state.get("status") == "SYNCED":
                continue
            try:
                next_retry = float(state.get("next_retry_at_epoch") or 0)
            except (TypeError, ValueError):
                next_retry = 0
            if next_retry > now:
                continue
            pending.append(job_dir)
        return pending

    def run_pending(self) -> int:
        attempted = 0
        for job_dir in self.pending_job_dirs():
            self.process_job(job_dir)
            attempted += 1
        return attempted

    def _upload_images(
        self,
        job_dir: Path,
        request: dict[str, Any],
        result: dict[str, Any],
        inspection_id: str,
    ) -> dict[str, str | None]:
        fields = {
            "source_image_path": result.get("source_image") or request.get("source_image"),
            "mask_image_path": result.get("mask_image"),
            "annotated_image_path": result.get("annotated_image"),
        }
        uploaded: dict[str, str | None] = {}
        for database_field, relative_name in fields.items():
            if not relative_name:
                uploaded[database_field] = None
                continue
            local_path = _resolve_inside(job_dir, str(relative_name))
            if not local_path.is_file():
                raise FileNotFoundError(f"missing inspection image: {relative_name}")
            remote_path = f"{inspection_id}/{local_path.name}"
            content_type = mimetypes.guess_type(local_path.name)[0] or (
                "application/octet-stream")
            self.gateway.upload_file(
                local_path,
                remote_path,
                content_type=content_type,
            )
            uploaded[database_field] = remote_path
        return uploaded

    def process_job(self, job_dir: str | Path) -> bool:
        job_path = Path(job_dir)
        prior = self._sync_state(job_path)
        if prior.get("status") == "SYNCED":
            return False
        attempts = _integer(prior.get("attempts")) or 0
        now = self._clock()
        now_iso = _utc_now(now)
        try:
            request = _read_json(job_path / REQUEST_FILE)
            result = _read_json(job_path / RESULT_FILE)
            inspection_id = str(
                result.get("inspection_id")
                or request.get("inspection_id")
                or job_path.name
            ).strip()
            if inspection_id != job_path.name:
                raise ValueError(
                    "inspection_id must match the job directory name")

            storage_paths = self._upload_images(
                job_path, request, result, inspection_id)
            record = build_record(
                request,
                result,
                storage_paths=storage_paths,
                now_iso=now_iso,
            )
            self.gateway.upsert_record(record)
            _atomic_write_json(
                job_path / SYNC_FILE,
                {
                    "status": "SYNCED",
                    "inspection_id": inspection_id,
                    "attempts": attempts + 1,
                    "synced_at": now_iso,
                    "storage_paths": storage_paths,
                    "error": None,
                },
            )
            log.info("Supabase sync completed for %s", inspection_id)
            return True
        except Exception as exc:
            attempts += 1
            delay = min(self.max_retry_s, self.retry_s * (2 ** (attempts - 1)))
            _atomic_write_json(
                job_path / SYNC_FILE,
                {
                    "status": "PENDING_RETRY",
                    "inspection_id": job_path.name,
                    "attempts": attempts,
                    "last_attempt_at": now_iso,
                    "next_retry_at": _utc_now(now + delay),
                    "next_retry_at_epoch": now + delay,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            log.warning(
                "Supabase sync failed for %s; retry in %.1fs: %s",
                job_path.name,
                delay,
                exc,
            )
            return False

    def _loop(self) -> None:
        log.info("Supabase sync watching %s", self.jobs_dir.resolve())
        while not self._stop.wait(self.poll_s):
            try:
                self.run_pending()
            except Exception:
                log.exception("unexpected Supabase sync loop error")

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="supabase-inspection-sync",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(2.0, self.poll_s + 1.0))
        self._thread = None
