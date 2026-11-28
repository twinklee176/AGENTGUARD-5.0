# AGENTGUARD 5.0
## The Industrial AI Trust & Security Gateway
**Tagline:** *Trust every command. Secure every machine.*

> **Simulation Notice:** AGENTGUARD 5.0 is a simulated Industry 5.0 cybersecurity prototype for hackathon and research demonstration. It must **never** be connected to a real PLC, SCADA system, or production machinery, and its risk scores are configurable simulation policies—not certified industrial safety assessments.

---

## Overview

Traditional industrial access control checks *who* an agent is and *what* it is allowed to touch, but an authenticated, authorized AI agent can still be manipulated (via prompt injection, replay, or compromised logic) into issuing physically dangerous commands.

**AGENTGUARD 5.0** sits as a mandatory security checkpoint between autonomous industrial AI agents and factory machines, evaluating every command across:
1. **Identity & Authentication** — Server-side API key verification, anti-replay nonces, and rate limiting.
2. **Role-Based Machine & Operation Permissions** — Strict per-agent, per-machine operation allowlists.
3. **Agent Behavior & Prompt Guard** — Rule-based prompt-injection, instruction-override, and suspicious tool-call detection.
4. **Cyber-Physical Context & Sensor Anomaly** — Live virtual machine state (temperature, pressure, vibration, anomaly score).
5. **Weighted Risk Scoring & Policy Enforcement** — Produces `ALLOW`, `BLOCK`, or `HUMAN_APPROVAL` with explainable forensic evidence.
6. **Human-in-the-Loop Approval** — Pending commands never execute without backend-verified operator approval.

---

## Architecture

```
AI AGENTS (Production, Maintenance, Inspection)
   ↓
AGENTGUARD 5.0 SECURITY GATEWAY (Auth, RBAC, Prompt Guard, Risk Engine, Policy, Audit)
   ↓
SIMULATED INDUSTRIAL FACTORY (Boiler Unit, Hydraulic Press, Conveyor, Inspection Station)
   ↓
CENTRALIZED REACT DASHBOARD (11 Pages + Real-Time WebSockets)
```

### Project Structure

```
AGENTGUARD-5.0/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app, lifespan, WebSocket /ws/events
│   │   ├── config.py            # Configurable simulation policies & paths
│   │   ├── database.py          # SQLAlchemy + SQLite (PostgreSQL-compatible)
│   │   ├── models/              # ORM models (12 tables)
│   │   ├── schemas/             # Pydantic request/response schemas
│   │   ├── routes/api.py        # REST API endpoints (/api/*)
│   │   ├── security/            # Auth, Prompt Guard, Risk Engine, Gateway
│   │   ├── simulation/          # Virtual Factory, Agents, 8 Attack Scenarios & Demo
│   │   ├── services/            # Seeder, WebSocket manager
│   │   └── ml/                  # 5 separate ML pipelines (MVTec AD, VisA, MVTec LOCO, HAI, SWaT)
│   ├── tests/test_agentguard.py # Automated backend test suite
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── layouts/DashboardLayout.jsx
│   │   ├── pages/               # 11 dashboard pages
│   │   ├── components/          # KpiCard, RiskGauge, StatusBadge, EvidencePanel
│   │   ├── hooks/useAgentGuard.js
│   │   └── services/            # REST & WebSocket clients
│   └── package.json
├── ml_training/                 # Standalone training & evaluation scripts
├── scripts/demo_scenario.py     # Repeatable CLI demonstration script
├── data/                        # Dataset root (mvtec_ad, visa, mvtec_loco, hai, swat)
├── models/                      # Saved Joblib/PyTorch model artifacts
└── docs/                        # Architecture & documentation
```

---

## Five Separate Industrial ML Pipelines

Each dataset has its own preprocessing, training, evaluation, and inference pipeline (never combined, and metrics are never fabricated—unavailable datasets report `NOT AVAILABLE` / `NOT EVALUATED`):

1. **MVTec AD** (`data/mvtec_ad/`) — Surface defect detection (PatchCore-style patch memory bank, heatmaps, bounding-box localization).
2. **VisA** (`data/visa/`) — Multi-category visual anomaly detection.
3. **MVTec LOCO AD** (`data/mvtec_loco/`) — Logical and structural assembly anomaly detection (missing/misplaced components).
4. **HAI** (`data/hai/`) — Industrial sensor/actuator time-series anomaly detection (chronological split, Isolation Forest / Random Forest / Autoencoder).
5. **SWaT** (`data/swat/`) — Independent ICS time-series validation pipeline.

---

## Running the Application

### 1. Backend (FastAPI)

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

- API Base: `http://127.0.0.1:8000`
- Swagger Docs: `http://127.0.0.1:8000/docs`
- WebSocket: `ws://127.0.0.1:8000/ws/events`

### 2. Frontend (React + Vite)

```powershell
cd frontend
npm install
npm run dev
```

- Dashboard URL: `http://localhost:5173` (proxies `/api` and `/ws` to `127.0.0.1:8000`)

---

## Running Automated Tests

### Backend Tests

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

### Frontend Tests & Production Build

```powershell
cd frontend
npm test
npm run build
```

### Repeatable CLI Demo

```powershell
cd scripts
..\backend\.venv\Scripts\python.exe demo_scenario.py
```
