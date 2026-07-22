# Step 6 — UCDavisGUI finished-print job creation

This step adds only the UCDavisGUI side of the file contract.

When the capture printer changes from a printing state to `FINISH`, the server:

1. waits the configured settle time;
2. finds the newest raw layer frame under the selected `runs` directory;
3. copies that JPEG to a new inspection job as `source.jpg`;
4. writes `request.json` last, which is the ready signal for the separate
   `zero-shot-robotic-pipeline` worker.

UCDavisGUI does **not** import Grounding DINO, SAM, DINOv2, FAISS, or Tulip.

## Job layout

```text
runs-mock/_inspection/jobs/<inspection_id>/
├── source.jpg
└── request.json
```

The zero-shot worker later adds:

```text
├── mask.png
├── annotated.jpg
└── result.json
```

## Mock test

Start UCDavisGUI from its repository root:

```powershell
python -m server --mock `
  --inspection-part test-part `
  --inspection-settle 1
```

The seeded mock capture printer finishes after roughly one minute. After the
`RUNNING -> FINISH` transition, inspect:

```powershell
Get-ChildItem .\runs-mock\_inspection\jobs -Recurse
```

The zero-shot worker must watch the exact same directory. From the
`zero-shot-robotic-pipeline` repository:

```powershell
python .\src\inspection_worker.py `
  --jobs-dir "$HOME\source\UCDavisGUI\runs-mock\_inspection\jobs" `
  --references ".\references"
```

`--inspection-part test-part` is intentionally a temporary global mapping for
this integration step. Every completed print is treated as `test-part`. A later
step will move that choice into the print queue/profile data so each file can
select its own reference set.
