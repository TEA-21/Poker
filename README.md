# Poker Arena (v1)

Mobile-first 6-max No-Limit Texas Hold'em private room web app with optional local-CPU AI bots (`CFRBot`, `TAGBot`, `LAGBot`) and a headless self-play MCCFR training and benchmarking harness sharing the exact same Python poker engine.

## Quickstart (Local — Windows PowerShell)

### 1. Backend (FastAPI + WebSockets)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend (React + Vite + TypeScript)
Open a second terminal:
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` (or your laptop's LAN IP on your phone, e.g., `http://192.168.x.x:5173`) to play.

### 3. Run Engine & Bot Tests
```powershell
cd backend
.\.venv\Scripts\Activate.ps1
pytest -v
```

### 4. Train & Benchmark the Bot (Local CPU)
```powershell
cd backend
.\.venv\Scripts\Activate.ps1

# Train / resume MCCFR self-play checkpoint
python -m bot.trainer --iterations 10000 --burn-in 1000 --rollouts 16 --output checkpoints/cfr_policy.json
python -m bot.trainer --iterations 20000 --resume checkpoints/cfr_policy.json --output checkpoints/cfr_policy.json

# Benchmark in headless 6-max cash arena
python -m bot.arena --hands 1000 --lineup cfr,tag,tag,lag,lag,random --checkpoint checkpoints/cfr_policy.json
```

## Quickstart (macOS / Linux)
Replace `.\.venv\Scripts\Activate.ps1` with `source .venv/bin/activate`.

## Continuing Development in Google AI Studio
See `PROJECT_CONTEXT.md` for the complete architecture, API contracts, invariants, bot upgrade roadmap, and a ready-to-paste continuation prompt for Google AI Studio.
