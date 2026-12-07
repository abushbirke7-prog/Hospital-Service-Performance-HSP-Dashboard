# Hospital Service Performance Dashboard

This package preserves the original Group 1 Jupyter Notebook and its dataset, and includes a deployment entry point generated from the original notebook's Dash application code. The original dashboard layout, visualizations, callbacks, and analysis logic are retained.

## Files
- `Hospital_Service_Performance_Group_1.ipynb` — original notebook.
- `hospital_data_clean.csv` — supplied hospital dataset (100 records, 10 columns).
- `app.py` — runnable Dash application extracted from the original notebook for hosting.
- `requirements.txt` — Python dependencies.
- `Procfile` / `render.yaml` — Render deployment configuration.

## Run locally
```bash
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
py app.py
```
Open the local URL printed in the terminal.

## Deploy on Render
1. Upload all files in this folder to the root of a GitHub repository.
2. In Render choose **New + → Web Service** and connect that repository.
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn app:server`
5. Deploy, then open the public URL Render provides.

The dataset file must remain in the same root folder as `app.py`.
