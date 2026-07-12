# Astra AI - Technical Documentation

## Architecture Overview

### System Design

Astra AI uses a microservices architecture with four key layers:

1. **Telemetry Ingestion Layer** - Handles real-time spacecraft data parsing, validation, and storage
2. **Anomaly Detection Engine** - Multi-layered detection combining statistical, ML, and pattern matching
3. **LLM Reasoning Engine** - Natural language understanding and analysis using OpenAI-compatible API
4. **Web Dashboard** - Real-time visualization and monitoring interface

### Data Flow

```
Mock Telemetry Generator (1Hz)
        │
        ▼
TelemetryProcessor.ingest_packet()
        │
        ├── Validation ────┐
        │                   │
        ▼                   ▼
  Buffer (200 rec)    AnomalyDetectionEngine
        │                   │
        ▼                   ├── StatisticalDetector (z-score, ranges, drift)
  Database (async)          ├── IsolationForest (multivariate ML)
                            ├── FailureModeAnalyzer (pattern matching)
                            └── AnomalyCorrelationEngine (time-based)
                                    │
                                    ▼
                            LLM Analysis (every 10th packet)
                                    │
                                    ▼
                            WebSocket Broadcast
```

### Spacecraft Ontology

- **61 telemetry parameters** across 9 subsystems
- **16 known failure modes** with cascading failure analysis
- Subsystems: POWER, THERMAL, COMM, PROP, ADCS, DH, GNC, PAYLOAD, STRUCT

### Anomaly Detection

Three complementary detection methods:

1. **Statistical (z-score)**: 
   - Running window of 50 samples
   - Flags values > 3σ from baseline
   - Also checks against ontology min/max ranges
   - Drift detection using t-test on first/second half of window

2. **ML (Isolation Forest)**:
   - Multivariate anomaly detection
   - 8-dimensional feature space
   - Trained on nominal data
   - 5% contamination assumption

3. **Failure Mode Correlation**:
   - Matches detected symptoms to 16 failure modes
   - Cascading failure risk analysis
   - Time-based anomaly correlation across subsystems

### LLM Integration

- Uses OpenAI-compatible API via GenSpark proxy
- Supports gpt-5, gpt-5-mini, gpt-5-codex models
- System prompt encodes full spacecraft domain knowledge
- Response caching to avoid redundant API calls
- JSON-only response format for structured data
