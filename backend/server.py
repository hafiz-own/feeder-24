"""Local API for the React app (techno-frontend). Standard library only, plus the uv env's pandas.

    uv run python backend/server.py            # http://localhost:8000, Vite proxies /api here
Endpoints: GET /api/health, POST /api/infer-path {folder_path}, POST /api/infer (multipart folder upload).
Every number comes from src/pipeline.py and models/final/. The trip cut-off is fixed in bundle.json (chosen on CV),
so the request's `cutoff` field is ignored.
"""
import json
import shutil
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pipeline import predict_folder, submissions  # noqa: E402
from predict import report  # noqa: E402

RUN = ROOT / "models/final"
STATIC = ROOT / "data"
BUNDLE = json.loads((RUN / "bundle.json").read_text())
METRICS = json.loads((RUN / "metrics.json").read_text())
MAX_UPLOAD = 200 * 2**20


def infer(folder):
    t0 = time.monotonic()
    folder = Path(folder)
    table = predict_folder(folder, RUN, STATIC)
    a, b, c = submissions(table)
    rows_a = pd.read_csv(folder / "task_a_rows.csv")
    rows_b = pd.read_csv(folder / "task_b_rows.csv")
    feeders = pd.read_csv(STATIC / "feeders.csv")
    cal = pd.read_csv(STATIC / "calendar.csv").set_index("date")
    gs = feeders.set_index("feeder_id").grid_station

    sup = pd.read_csv(folder / "station_supply.csv")
    w = pd.read_csv(folder / "weather.csv")
    w["date"], w["hour"] = w.ts_local.str[:10], pd.to_datetime(w.ts_local).dt.hour
    sup = sup.merge(w[["window_id", "date", "hour", "temp_c", "humidity"]], on=["window_id", "date", "hour"], how="left")
    table = table.merge(sup.drop(columns=["temp_c", "humidity"]).assign(date=lambda x: pd.to_datetime(x.date)),
                        on=["window_id", "grid_station", "date", "hour"], how="left")

    ta = rows_a.merge(a, on="row_id")
    tb = rows_b.merge(b, on="row_id").merge(c, on="row_id")
    wins = rows_b[["window_id", "date"]].drop_duplicates().sort_values("window_id")
    size = sum(p.stat().st_size for p in RUN.glob("model_*.txt"))
    cv = METRICS["cv"]
    return {
        "mode": "live-backend",
        "run_id": f"{RUN.name}-{datetime.now():%H%M%S}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "windows": [{"window_id": int(r.window_id), "target_date": r.date,
                     "is_ramadan": bool(cal.ramadan.get(r.date, 0)), "is_holiday": bool(cal.is_holiday.get(r.date, 0))}
                    for r in wins.itertuples()],
        "stations": sorted(feeders.grid_station.unique().tolist()),
        "feeders": [{"feeder_id": r.feeder_id, "grid_station": r.grid_station, "category": r.category.title(),
                     "critical": int(r.critical), "rated_capacity_mw": float(r.capacity_mw),
                     "transformer_age_yrs": int(r.transformer_age_years), "loss_band": r.loss_band,
                     "priority_weight": float(r.priority_weight), "commissioning_date": r.commissioned}
                    for r in feeders.itertuples()],
        "task_a": [{"row_id": str(r.row_id), "window_id": int(r.window_id), "target_date": r.date,
                    "feeder_id": r.feeder_id, "grid_station": gs[r.feeder_id], "block": int(r.block),
                    "complaints_24h": int(r.complaints_24h), "trip_prob": float(r.trip_prob),
                    "trip_flag": int(r.trip_flag)} for r in ta.itertuples()],
        "task_b": [{"row_id": str(r.row_id), "window_id": int(r.window_id), "target_date": r.date,
                    "feeder_id": r.feeder_id, "grid_station": gs[r.feeder_id], "hour": int(r.hour),
                    "demand_mw": float(r.demand_mw), "shed": int(r.shed)} for r in tb.itertuples()],
        "station_supply": [{"window_id": int(r.window_id), "target_date": r.date, "grid_station": r.grid_station,
                            "hour": int(r.hour), "available_mw": float(r.available_mw),
                            "temp_c": None if pd.isna(r.temp_c) else float(r.temp_c),
                            "humidity_pct": None if pd.isna(r.humidity) else round(float(r.humidity))}
                           for r in sup.itertuples()],
        # plan replayed on our own forecast by pipeline.replay_station_day (the official rule reading)
        "expected_cost": [{"window_id": s["window_id"], "grid_station": s["grid_station"], **s["expected_cost"]}
                          for s in report(table) if s["expected_cost"]],
        "csv": {k: f.to_csv(index=False) for k, f in zip("abc", (a, b, c))},
        "metrics": {"task_a_roc_auc": cv["auc_a"], "task_a_f1": cv["f1_a"], "task_a_cutoff": BUNDLE["threshold"],
                    "task_b_rmse_mw": cv["rmse_b"], "task_b_r2": cv["r2_b"],
                    "inference_time_ms": round(1000 * (time.monotonic() - t0)),
                    "model_size_mb": round(size / 2**20, 2), "model_name": "LightGBM A + LightGBM B ratio + greedy C"},
    }


def save_upload(handler, dest):
    """Write a multipart folder upload into dest, keeping relative paths (webkitRelativePath)."""
    n = int(handler.headers.get("Content-Length", 0))
    if n > MAX_UPLOAD:
        raise ValueError("upload larger than 200 MB")
    head = f"Content-Type: {handler.headers['Content-Type']}\r\n\r\n".encode()
    msg = BytesParser(policy=HTTP).parsebytes(head + handler.rfile.read(n))
    names = []
    for part in msg.iter_parts():
        name = part.get_filename()
        if not name:
            continue
        rel = Path(*[p for p in Path(name).parts if p not in ("..", "/", "\\")])
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(part.get_payload(decode=True))
        names.append(target)
    hit = [p.parent for p in names if p.name == "task_b_rows.csv"]
    if not hit:
        raise FileNotFoundError("task_b_rows.csv is not in the uploaded folder")
    return hit[0]


class Handler(BaseHTTPRequestHandler):
    def send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/health":
            self.send_json(200, {"status": "ok", "models_loaded": True, "model": RUN.name})
        else:
            self.send_json(404, {"error": f"unknown path {self.path}"})

    def do_POST(self):
        tmp = None
        try:
            if self.path == "/api/infer-path":
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                folder = Path(str(body.get("folder_path", "")).strip() or "data/test")
                folder = folder if folder.is_absolute() else ROOT / folder
                if not folder.is_dir():
                    raise FileNotFoundError(f"folder not found: {folder}")
            elif self.path == "/api/infer":
                tmp = Path(tempfile.mkdtemp(prefix="feeder24_"))
                folder = save_upload(self, tmp)
            else:
                return self.send_json(404, {"error": f"unknown path {self.path}"})
            self.send_json(200, infer(folder))
        except (FileNotFoundError, KeyError, ValueError) as e:  # bad input: readable message, no traceback
            self.send_json(400, {"error": f"Cannot read this folder: {e}"})
        except Exception as e:
            traceback.print_exc()
            self.send_json(500, {"error": f"Model run failed: {type(e).__name__}: {e}"})
        finally:
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    print("FEEDER-24 API on http://localhost:8000 (model:", RUN, ")")
    ThreadingHTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
