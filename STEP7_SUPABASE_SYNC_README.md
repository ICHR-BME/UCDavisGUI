# Step 7 — Supabase traceability sync

This step adds the final downstream boundary:

```
result.json + inspection images
            ↓
server.supabase_sync
            ↓
private Supabase Storage + inspection_records
```

The zero-shot worker remains unaware of Supabase. UCDavisGUI owns production
traceability and retries. A Supabase outage never deletes or changes the local
inspection result.

## Local configuration

Create a local `.env` in the UCDavisGUI repository root. `.env` is already
ignored by Git.

```dotenv
SUPABASE_URL=https://YOUR_PROJECT_REF.supabase.co
SUPABASE_SECRET_KEY=sb_secret_YOUR_PRIVATE_BACKEND_KEY
SUPABASE_TABLE=inspection_records
SUPABASE_BUCKET=inspection-images
```

Never put the secret key in React, GitHub, screenshots, command-line arguments,
or an inspection job.

## Install

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run with the zero-shot integration

```powershell
python -m server --mock `
  --inspection-part test-part `
  --inspection-settle 1
```

When both `SUPABASE_URL` and `SUPABASE_SECRET_KEY` are present, sync enables
automatically. If neither is present, the server behaves exactly as before.

Each completed job receives a local `supabase_sync.json`:

- `SYNCED`: all available images uploaded and the database row upserted.
- `PENDING_RETRY`: the local result is safe and delivery will be retried.

Storage layout:

```
inspection-images/<inspection_id>/source.jpg
inspection-images/<inspection_id>/mask.png
inspection-images/<inspection_id>/annotated.jpg
```

The database primary key is `inspection_id`, so repeated delivery is idempotent.
