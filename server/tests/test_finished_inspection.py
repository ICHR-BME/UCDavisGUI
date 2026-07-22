import json
import pathlib

from server.finished_inspection import FinishedInspectionCoordinator


class Clock:
    def __init__(self, value=100.0):
        self.value = value

    def __call__(self):
        return self.value


class Registry:
    def __init__(self, summaries):
        self.items = summaries

    def summaries(self):
        return [dict(item) for item in self.items]


def summary(state, *, capture=True, serial="S1"):
    return {
        "serial": serial,
        "name": "bench",
        "capture": capture,
        "gcode_state": state,
        "subtask_name": "test-part",
        "gcode_file": "test-part.gcode.3mf",
    }


def frame_finder(frame_path):
    return lambda _runs_dir: {
        "path": frame_path,
        "layer": 30,
        "run": "mock-run",
    }


def test_initial_finish_does_not_create_restart_duplicate(tmp_path):
    clk = Clock()
    reg = Registry([summary("FINISH")])
    c = FinishedInspectionCoordinator(
        reg, tmp_path, settle_s=0, clock=clk,
        frame_finder=lambda _path: None,
    )
    c.tick()
    assert list(c.jobs_dir.iterdir()) == []


def test_running_to_finish_creates_worker_contract(tmp_path):
    clk = Clock()
    source = tmp_path / "frame.jpg"
    source.write_bytes(b"jpeg-data")
    source.touch()
    reg = Registry([summary("RUNNING")])
    c = FinishedInspectionCoordinator(
        reg,
        tmp_path,
        expected_part="test-part",
        settle_s=2,
        clock=clk,
        frame_finder=frame_finder(source),
        id_factory=lambda: "abc123",
    )

    c.tick()
    reg.items = [summary("FINISH")]
    clk.value = 101.0
    c.tick()
    assert list(c.jobs_dir.iterdir()) == []

    clk.value = 103.0
    source.touch()
    c.tick()

    jobs = list(c.jobs_dir.iterdir())
    assert len(jobs) == 1
    job = jobs[0]
    assert (job / "source.jpg").read_bytes() == b"jpeg-data"
    request = json.loads((job / "request.json").read_text(encoding="utf-8"))
    assert request["inspection_id"] == job.name
    assert request["source_image"] == "source.jpg"
    assert request["expected_part"] == "test-part"
    assert request["printer_serial"] == "S1"
    assert request["capture_layer"] == 30
    # The zero-shot worker supplies its configured 750/1000 defaults.
    assert "quality_threshold" not in request
    assert "identity_threshold" not in request


def test_repeated_finish_reports_do_not_duplicate(tmp_path):
    clk = Clock()
    source = tmp_path / "frame.jpg"
    source.write_bytes(b"jpeg")
    source.touch()
    reg = Registry([summary("RUNNING")])
    c = FinishedInspectionCoordinator(
        reg, tmp_path, settle_s=0, clock=clk,
        frame_finder=frame_finder(source),
    )
    c.tick()
    reg.items = [summary("FINISH")]
    c.tick()
    c.tick()
    c.tick()
    assert len(list(c.jobs_dir.iterdir())) == 1


def test_non_capture_printer_never_creates_job(tmp_path):
    clk = Clock()
    source = tmp_path / "frame.jpg"
    source.write_bytes(b"jpeg")
    reg = Registry([summary("RUNNING", capture=False)])
    c = FinishedInspectionCoordinator(
        reg, tmp_path, settle_s=0, clock=clk,
        frame_finder=frame_finder(source),
    )
    c.tick()
    reg.items = [summary("FINISH", capture=False)]
    c.tick()
    assert list(c.jobs_dir.iterdir()) == []


def test_missing_frame_retries_until_available(tmp_path):
    clk = Clock()
    source = tmp_path / "frame.jpg"
    current = {"info": None}
    reg = Registry([summary("RUNNING")])
    c = FinishedInspectionCoordinator(
        reg,
        tmp_path,
        settle_s=0,
        frame_wait_s=10,
        clock=clk,
        frame_finder=lambda _path: current["info"],
    )
    c.tick()
    reg.items = [summary("FINISH")]
    c.tick()
    assert list(c.jobs_dir.iterdir()) == []

    source.write_bytes(b"jpeg")
    source.touch()
    current["info"] = {"path": source, "layer": 1, "run": "r"}
    clk.value = 105.0
    c.tick()
    assert len(list(c.jobs_dir.iterdir())) == 1


def test_expected_part_can_be_derived_from_print_name(tmp_path):
    clk = Clock()
    source = tmp_path / "frame.jpg"
    source.write_bytes(b"jpeg")
    source.touch()
    reg = Registry([summary("RUNNING")])
    c = FinishedInspectionCoordinator(
        reg, tmp_path, settle_s=0, clock=clk,
        frame_finder=frame_finder(source),
    )
    c.tick()
    reg.items = [summary("FINISH")]
    c.tick()
    job = next(c.jobs_dir.iterdir())
    request = json.loads((job / "request.json").read_text(encoding="utf-8"))
    assert request["expected_part"] == "test-part"
