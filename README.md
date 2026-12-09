# Analyzing and Predicting U.S. Flight Delays Using Machine Learning

BDA 600 individual capstone — Shashwat Bajaj, Fall 2026.

## Website

Static research dashboard based on the November 30 UTC analytical outputs from the 2025 BTS Reporting Carrier On-Time Performance data. No build, external JavaScript, credentials, or backend are required. Open `index.html` locally or serve this directory using `python3 -m http.server 8000`.

## Publish with GitHub Pages

1. Create a new public repository (suggested name: `bda600-flight-delays`).
2. Upload the contents of this folder, not the ZIP file or a containing folder. `index.html` must be at the repository root. Include `assets`, `results`, `scripts`, `tests`, and the remaining root files.
3. In repository Settings → Pages, choose Deploy from a branch, select `main` and `/(root)`, then Save.
4. Check the Pages deployment status and open the displayed URL in a private browser window.

Official instructions: https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site

## Contents and evidence

- `index.html`: dashboard with methodology, descriptive analysis, model evaluation, limitations, SWOT and sources.
- `assets/`: styles, browser interaction and six original analysis charts.
- `results/`: original aggregate CSV outputs and JSON run manifests. The two analysis manifests have descriptive filename prefixes to avoid collisions. Values are unchanged.
- `scripts/`, `tests/`, `requirements.txt`: original analysis workflow for reproducibility (not required for publishing).

The original BTS archives and full processed data are intentionally omitted. The study includes eligible flights from ten selected origins, not all U.S. flights. The initial models were assessed at a fixed threshold of 0.5; low recall limits their operational use. No subsequent model optimization is claimed.

## Reproduce locally (optional; not needed for website)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/prepare_bts.py --months all
python scripts/explore_and_model.py --stage eda
python scripts/explore_and_model.py --stage models
```

These commands download the large monthly data archives and generate new outputs under `outputs/`. Do not commit the raw or processed data files.

## Academic use

Review the website and use AI-assisted materials only within the instructor's approved guidelines. The package presents the existing analytical outputs, not new experiments.
