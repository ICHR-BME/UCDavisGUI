import json

from server.supabase_sync import (
    SupabaseSyncCoordinator,
    build_record,
)


class Clock:
    def __init__(self, value=100.0):
        self.value = value

    def __call__(self):
        return self.value


class Gateway:
    def __init__(self, fail=False):
        self.fail = fail
        self.uploads = []
        self.records = []

    def upload_file(self, local_path, remote_path, *, content_type):
        if self.fail:
            raise RuntimeError("network down")
        self.uploads.append((local_path.name, remote_path, content_type))

    def upsert_record(self, record):
        if self.fail:
            raise RuntimeError("database down")
        self.records.append(record)


def make_job(root, *, with_optional_images=True):
    job = root / "S1-20260722T120000-abc123"
    job.mkdir(parents=True)
    request = {
        "schema_version": 1,
        "inspection_id": job.name,
        "source_image": "source.jpg",
        "expected_part": "test-part",
        "printer_serial": "S1",
        "printer_name": "bench",
        "print_file": "test.gcode.3mf",
        "finished_at": "2026-07-22T12:00:00Z",
        "capture_run": "run-1",
        "capture_layer": 30,
    }
    result = {
        "schema_version": 1,
        "inspection_id": job.name,
        "status": "COMPLETE",
        "decision": "APPROVED",
        "reason": "WITHIN_QUALITY_THRESHOLD",
        "expected_part": "test-part",
        "detected_part": "test-part",
        "reference_id": "test-part:ref-1",
        "distance": 500.5,
        "quality_threshold": 750,
        "identity_threshold": 1000,
        "inference_ms": 580.2,
        "segmentation_found": True,
        "error": None,
        "source_image": "source.jpg",
        "mask_image": "mask.png" if with_optional_images else None,
        "annotated_image": "annotated.jpg" if with_optional_images else None,
        "completed_at": "2026-07-22T12:00:02Z",
    }
    (job / "request.json").write_text(json.dumps(request), encoding="utf-8")
    (job / "result.json").write_text(json.dumps(result), encoding="utf-8")
    (job / "source.jpg").write_bytes(b"source")
    if with_optional_images:
        (job / "mask.png").write_bytes(b"mask")
        (job / "annotated.jpg").write_bytes(b"annotated")
    return job, request, result


def test_build_record_maps_worker_contract():
    request = {
        "inspection_id": "I1",
        "printer_serial": "S1",
        "printer_name": "bench",
        "finished_at": "2026-07-22T12:00:00Z",
        "capture_layer": 30,
    }
    result = {
        "inspection_id": "I1",
        "status": "COMPLETE",
        "distance": "501.8",
        "segmentation_found": True,
    }
    row = build_record(
        request,
        result,
        storage_paths={
            "source_image_path": "I1/source.jpg",
            "mask_image_path": None,
            "annotated_image_path": None,
        },
        now_iso="2026-07-22T12:00:03Z",
    )
    assert row["inspection_id"] == "I1"
    assert row["printer_serial"] == "S1"
    assert row["distance"] == 501.8
    assert row["capture_layer"] == 30
    assert row["raw_result"] == result


def test_completed_job_uploads_images_then_upserts(tmp_path):
    job, _, _ = make_job(tmp_path)
    gateway = Gateway()
    sync = SupabaseSyncCoordinator(tmp_path, gateway)

    assert sync.process_job(job) is True
    assert [item[1] for item in gateway.uploads] == [
        f"{job.name}/source.jpg",
        f"{job.name}/mask.png",
        f"{job.name}/annotated.jpg",
    ]
    assert gateway.records[0]["inspection_id"] == job.name
    assert gateway.records[0]["source_image_path"] == f"{job.name}/source.jpg"
    state = json.loads((job / "supabase_sync.json").read_text())
    assert state["status"] == "SYNCED"


def test_synced_job_is_not_processed_twice(tmp_path):
    job, _, _ = make_job(tmp_path)
    gateway = Gateway()
    sync = SupabaseSyncCoordinator(tmp_path, gateway)
    assert sync.process_job(job) is True
    assert sync.process_job(job) is False
    assert len(gateway.records) == 1


def test_failure_is_recorded_and_respects_retry_time(tmp_path):
    job, _, _ = make_job(tmp_path)
    clock = Clock()
    gateway = Gateway(fail=True)
    sync = SupabaseSyncCoordinator(
        tmp_path, gateway, retry_s=10, max_retry_s=60, clock=clock)

    assert sync.process_job(job) is False
    state = json.loads((job / "supabase_sync.json").read_text())
    assert state["status"] == "PENDING_RETRY"
    assert state["attempts"] == 1
    assert sync.pending_job_dirs() == []

    clock.value = 111
    gateway.fail = False
    assert sync.pending_job_dirs() == [job]
    assert sync.run_pending() == 1
    assert json.loads((job / "supabase_sync.json").read_text())["status"] == "SYNCED"


def test_path_traversal_is_rejected_without_upload(tmp_path):
    job, _, result = make_job(tmp_path)
    result["source_image"] = "../secret.jpg"
    (job / "result.json").write_text(json.dumps(result), encoding="utf-8")
    gateway = Gateway()
    sync = SupabaseSyncCoordinator(tmp_path, gateway)

    assert sync.process_job(job) is False
    assert gateway.uploads == []
    state = json.loads((job / "supabase_sync.json").read_text())
    assert "cannot leave" in state["error"]


def test_missing_optional_worker_images_still_syncs(tmp_path):
    job, _, _ = make_job(tmp_path, with_optional_images=False)
    gateway = Gateway()
    sync = SupabaseSyncCoordinator(tmp_path, gateway)

    assert sync.process_job(job) is True
    assert len(gateway.uploads) == 1
    assert gateway.records[0]["mask_image_path"] is None
    assert gateway.records[0]["annotated_image_path"] is None
