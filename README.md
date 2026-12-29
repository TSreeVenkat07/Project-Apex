# Project Apex

This repository contains both the **Minor Project** and **Major Project**, organized in separate directories so each can be set up and run independently.

## Repository Structure
```text
Project-Apex/
├── minor-project/   # FairGhar: Bengaluru House Asking-Price Fairness Checker
└── major-project/   # (Upcoming) Major Project
```

## Quick Start

### Minor Project — FairGhar
See [minor-project/README.md](minor-project/README.md) for full details, metrics, and limitations.

```bash
cd minor-project/backend
python -m venv venv
# Windows: .\venv\Scripts\pip install -r requirements.txt
# macOS/Linux: ./venv/bin/pip install -r requirements.txt
# Train & generate data/models/reports:
# .\venv\Scripts\python -m src.train
# Run API:
# .\venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
cd minor-project/frontend
npm install
npm run dev
```

### Major Project
*(To be added in major-project/)*
