# Astra AI - Spacecraft Telemetry LLM

> Autonomous spacecraft operational assistant that understands, explains, and reasons over telemetry in natural language.

[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Built for ISRO and aerospace organizations** — Astra AI ingests real-time spacecraft telemetry, detects anomalies using statistical + ML methods, explains complex parameters in natural language, and generates executive mission briefs.

---

## 🚀 Overview

Astra AI provides:
- **📡 Real-time telemetry ingestion** — Process 60+ spacecraft parameters (ISRO-standard: attitude, power, thermal, comms, propulsion, etc.)
- **🔍 Multi-layer anomaly detection** — Statistical (z-score, drift), ML-based (Isolation Forest), and failure mode correlation
- **🤖 LLM-powered reasoning** — Natural language explanations, root cause analysis, cascading failure prediction
- **📊 Mission control dashboard** — Real-time visualization, trend analysis, anomaly alerts
- **💬 Natural language interface** — Chat with the system about spacecraft state

---

## 🏗 Architecture

```
Telemetry Data (ISRO Simulation)
        │
        ▼
┌─────────────────────────────┐
│  Telemetry Ingestion Layer  │  FastAPI, Async Processing
│  (Validation, Buffer, DB)   │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│  Anomaly Detection Engine   │  Statistical + ML + Correlation
│  (3-layer detection)        │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│  LLM Reasoning Engine       │  OpenAI-compatible API (GenSpark)
│  (Explain, Analyze, Brief)  │
└──────────┬──────────────────┘
           │
           ▼
┌─────────────────────────────┐
│  Web Dashboard & API        │  Next.js + Recharts
│  (Real-time, Chat, Alerts)  │
└─────────────────────────────┘
```

---

## 📋 Key Features

### 🛰 Spacecraft Ontology (60+ Parameters)
| Subsystem | Parameters | Example |
|-----------|-----------|---------|
| ⚡ Power | BATTERY_SOC, SOLAR_ARRAY_CURRENT, BUS_LOAD | Battery at 85% SOC |
| 🌡 Thermal | SPACECRAFT_TEMP, RADIATOR_TEMP, HEATER_POWER | Temp 22°C nominal |
| 📡 Communication | ANTENNA_SIGNAL_STRENGTH, DATA_RATE, SNR | Signal -100 dBm |
| 🚀 Propulsion | THRUSTER_PRESSURE, FUEL_LEVEL | Pressure 40 bar |
| 🧭 ADCS | ATTITUDE_ROLL, REACTION_WHEEL_SPEED | Roll 0.5° |
| 💻 Data Handling | CPU_USAGE, MEMORY_USAGE, FAULT_COUNTER | CPU 40% |
| 🎯 Payload | PAYLOAD_TEMP, PAYLOAD_POWER | Payload operating |

### 🔍 Anomaly Detection (3-Layer)
1. **Statistical** — Z-score, range validation, drift detection (t-test)
2. **ML** — Isolation Forest for multivariate outlier detection
3. **Failure Mode Correlation** — Match symptoms to 16 known failure modes with cascading analysis

### 🤖 LLM Reasoning (OpenAI-compatible)
- Parameter explanation in natural language
- Anomaly analysis with root cause + recommended actions
- Cascading failure risk assessment
- Executive mission health briefs
- Chat interface for natural language queries

### ⚡ Performance
- Process 1000+ telemetry parameters/second
- Detect anomalies in <30 seconds
- LLM analysis in <5 seconds
- 16 known failure modes with cascading risk analysis

---

## 🏁 Quick Start

### Prerequisites
- Python 3.11+
- Docker & Docker Compose (for database)
- OpenAI-compatible API key (GenSpark or any OpenAI proxy)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Homosapien9/AstraAi.git
cd AstraAi

# 2. Backend setup
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Start databases (PostgreSQL + Redis)
docker-compose up -d postgres redis

# 4. Configure environment
cp .env.example .env
# Edit .env with your API key

# 5. Start the backend server
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 6. Open the API
open http://localhost:8000/docs
```

### Using the API

```bash
# Health check
curl http://localhost:8000/health

# Get spacecraft ontology
curl http://localhost:8000/api/ontology

# Analyze telemetry
curl -X POST http://localhost:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "timestamp": "2024-01-15T10:30:00Z",
    "spacecraft_id": "CHANDRAYAAN-3",
    "parameters": {
      "BATTERY_SOC": {"value": 85, "unit": "%", "status": "NOMINAL"}
    }
  }'

# Anomaly detection
curl -X POST http://localhost:8000/api/anomalies/detect \
  -H "Content-Type: application/json" \
  -d '{
    "timestamp": "2024-01-15T10:30:00Z",
    "spacecraft_id": "CHANDRAYAAN-3",
    "parameters": {
      "SPACECRAFT_TEMP": {"value": 75, "unit": "C", "status": "CRITICAL"}
    }
  }'

# Explain a parameter
curl "http://localhost:8000/api/parameter/BATTERY_SOC/explain?value=85"

# Get failure modes
curl http://localhost:8000/api/failure-modes

# Natural language chat
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is the current spacecraft health status?"}'

# Get stats
curl http://localhost:8000/api/stats
```

---

## 🧪 Running Tests

```bash
cd backend
python -m pytest tests/ -v --tb=short
```

---

## 🐳 Docker Deployment

### Production

```bash
# Build and start all services
docker-compose -f docker-compose.prod.yml up -d

# View logs
docker-compose -f docker-compose.prod.yml logs -f backend
```

---

## 🔌 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | System health check |
| GET | `/` | API information |
| POST | `/api/analyze` | LLM telemetry analysis |
| GET | `/api/parameter/{name}/explain` | Parameter explanation |
| GET | `/api/mission-brief` | Executive mission brief |
| POST | `/api/anomalies/detect` | Run anomaly detection |
| GET | `/api/anomalies/history` | Anomaly detection history |
| GET | `/api/anomalies/stats` | Detection engine stats |
| GET | `/api/failure-modes` | List known failure modes |
| GET | `/api/failure-modes/{id}` | Failure mode details |
| GET | `/api/telemetry/latest` | Latest telemetry snapshot |
| GET | `/api/telemetry/trend/{param}` | Parameter trend data |
| GET | `/api/ontology` | Spacecraft parameter ontology |
| POST | `/api/scenario/anomaly` | Inject test anomaly |
| POST | `/api/chat` | Natural language chat |
| WS | `/ws/telemetry` | Real-time telemetry WebSocket |
| GET | `/api/stats` | System statistics |

---

## 🛰 ISRO Mission Support

Astra AI is designed for ISRO's mission operations:

| Mission | Key Application |
|---------|----------------|
| **Chandrayaan-3** | Lunar orbit telemetry, descent monitoring |
| **Mangalyaan** | Mars orbit operations, thermal management |
| **Aditya-L1** | Solar instrument management at Lagrange point |
| **INSAT/NAVIC** | Geostationary satellite health monitoring |

---

## 📚 Project Structure

```
AstraAi/
├── backend/
│   ├── app/
│   │   └── main.py              # FastAPI application
│   ├── schemas/
│   │   └── spacecraft_ontology.py  # 60+ parameters, 16 failure modes
│   ├── services/
│   │   ├── llm_service.py       # LLM reasoning engine
│   │   ├── anomaly_detector.py   # 3-layer anomaly detection
│   │   ├── telemetry_processor.py# Data ingestion pipeline
│   │   └── telemetry_query.py   # Query service
│   ├── utils/
│   │   └── mock_telemetry.py    # Realistic data generator
│   ├── models/
│   │   └── database.py          # Database models
│   ├── tests/
│   │   ├── test_anomaly_detector.py
│   │   └── test_integration.py
│   └── requirements.txt
├── frontend/
│   └── app/
│       └── page.tsx             # React dashboard
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 🧰 Technology Stack

| Component | Technology |
|-----------|-----------|
| **Backend Framework** | FastAPI (async) |
| **LLM API** | OpenAI-compatible (gpt-5-mini/codex) |
| **ML/Statistics** | scikit-learn, scipy, numpy |
| **Database** | PostgreSQL + Redis |
| **Frontend** | Next.js 15, React, Recharts |
| **Deployment** | Docker, Docker Compose |

---

## 🤝 Contributing

Contributions welcome! Please see our [Contributing Guide](CONTRIBUTING.md).

1. Fork the repository
2. Create a feature branch
3. Commit changes
4. Open a Pull Request

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

---

## ⭐ Support

If you find this project useful, please consider:
- Starring the repository
- Sharing with aerospace/AI communities
- Contributing to the codebase
- Applying to ISRO with this project!

---

> **Built for ISRO interns and aerospace AI enthusiasts** 🚀
