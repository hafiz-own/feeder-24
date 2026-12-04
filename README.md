# FEEDER-24

A Technoverse 5.0 ML hackathon project (6-hour build). For each grid station it forecasts hourly feeder demand, scores trip risk per feeder and block, and plans load shedding, using the 7 days of history before each target day.

- `src/feeder.py`: loads and cleans a data folder.
- `src/pipeline.py`: features per feeder and day, the shedding planner, and `predict_folder()`.
- `src/fit.py`: cross-validates on season folds and trains the models (LightGBM, CatBoost).
- `src/predict.py`: runs the frozen models on a test folder and writes the submission CSVs and a report.
- `backend/server.py` and `techno-frontend/`: a local API and a React control room that show the model's output.

## Run

```bash
uv run python src/predict.py data/test --out outputs/demo
uv run --no-sync python backend/server.py      # API on :8000
cd techno-frontend && npm ci && npm run dev    # UI on :5173
```
