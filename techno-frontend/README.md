# FEEDER-24 control room (React + Vite)

Shows real output of the model in `../models/final/` through `../backend/server.py`. No simulation or stored results.

## Start (offline, from the repo root, two terminals)

```bash
uv run --no-sync python backend/server.py     # terminal 1: model API on :8000
cd techno-frontend && npm run dev             # terminal 2: UI on :5173
```

Open http://localhost:5173, **Load Test Folder**, **Local Server Path**, `data/test`, **Execute Inference** (about 4 s).
Folder upload also works. Then pick a station and window; the three CSV buttons download the model's submission files.
Clicking a shed cell is a what-if for the on-screen cost only.

First-time setup needs internet once: `npm ci` in this folder.
Checks: `npm run build`; `node replay.check.mjs` (backend running: UI cost equals `src/pipeline.py`).
