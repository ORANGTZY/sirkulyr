# Sirkulyr: GPU Rack Liquid-Cooling & Thermal-Throttling Console

Direct-to-chip liquid-cooling telemetry, hybrid C++17/ML anomaly scoring, `pgvector` SOP retrieval, and Go 1.23 ingestion gateway for AI GPU data halls.

Sirkulyr monitors **Coolant Distribution Units (CDUs)** on liquid-cooled GPU racks (`NVIDIA GB200 NVL72`, `HGX B200`, `HGX H100`) across four stages:
1. **15-minute thermal-throttling prediction** via `XGBoost`, `TreeSHAP` feature attribution, and cost-minimizing probability thresholding.
2. **Hydraulic leak, pump bearing wear, and cold-plate fouling detection** via a **C++17 (`pybind11`)** thermodynamic pre-filter, an unsupervised **PyTorch LSTM Autoencoder**, and **KS / PSI / Tabular CUSUM** statistical guardrails.
3. **Citation-verified SOP RAG and LangGraph Agentic SRE workflows** via **PostgreSQL `pgvector`**, **LangGraph (`StateGraph` + 4 operational tools)**, **Human-in-the-Loop (HITL) ticket gating**, pre-LLM security filters, and **MLflow Tracing + RAGAS** evaluation.
4. **Bounded-concurrency telemetry ingestion** through a **Go 1.23 Gateway** (16-worker goroutine pool, Token Bucket rate limiter, asynchronous alert dispatcher) and a **React 18 + TypeScript + Tailwind** operations console.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Edge["NOC & Telemetry Edge"]
        UI["React 18 + Tailwind SPA\n(nginx-unprivileged :3000)"]
        LT["Go CLI Load Tester\n(/app/loadtest)"]
    end

    subgraph GW["Go 1.23 Ingestion Gateway (:8080)"]
        AUTH["Timing-Safe X-API-Key\n+ Strict CORS + 64KB Cap"]
        TB["Token Bucket Limiter\n(50 RPS / 100 Burst -> 429)"]
        WP["Goroutine Worker Pool\n(16 Persistent Workers)"]
        AD["Async Alert Dispatcher\n(JSON slog + DB + Webhook)"]
    end

    subgraph AI["FastAPI Inference, RAG & LangGraph Service (:8000)"]
        SHA["SHA-256 Artifact Verifier\n+ X-Internal-Token Guard"]
        CPP["C++17 sirkulyr_core\n(pybind11, GIL-free)"]
        ML["XGBoost + TreeSHAP\n& PyTorch LSTM-AE"]
        STAT["KS-Test, PSI &\nTabular CUSUM"]
        RAG["Linear SirkulyrCopilot\n& LangGraph SirkulyrAgent"]
        TOOLS["4 Agent Tools + HITL Gate\n(Telemetry, Stats, SOP, Ticket)"]
    end

    subgraph Data["Data, Vector & MLOps Plane"]
        PG[("PostgreSQL 16 + pgvector\n(readonly + agent_writer Roles)")]
        MLF["MLflow Server (:5000)\n(Registry, Runs & Agent Traces)"]
        GEM["Google Gemini API\n(Tool Calling & RAGAS Judge)"]
        WH["Automation Webhook\n(n8n / Power Automate)"]
    end

    UI -->|"X-API-Key /api/*"| AUTH
    LT -->|"Concurrent HTTP"| AUTH
    AUTH --> TB --> WP
    WP -->|"X-Internal-Token"| SHA
    WP -.->|"Non-blocking chan"| AD
    AD -.->|"/internal/alerts"| PG
    SHA --> CPP & ML & STAT & RAG
    RAG --> TOOLS
    STAT & RAG & TOOLS -->|"SELECT (readonly)"| PG
    TOOLS -->|"INSERT/UPDATE tickets\n(agent_writer)"| PG
    TOOLS -.->|"Ticket events"| WH
    RAG --> GEM
    ML & RAG -.->|"Metrics & Spans"| MLF
```

---

## Verified Benchmarks & Empirical Results

### 1. C++17 `sirkulyr_core` (`pybind11`, GIL-Released, 1,000,000 Rows)
| Kernel | Pure Python | Vectorised NumPy | **C++17 `sirkulyr_core`** | Speedup vs Python | Speedup vs NumPy |
|---|---:|---:|---:|---:|---:|
| `heat_load_kw` ($Q = \dot{m} c_p \Delta T$) | `286.0 ms` | `13.8 ms` | **`3.3 ms`** | **88x** | **4.2x** |
| `hard_rule_flags` (7 bit-flag interlocks) | `1,864.0 ms` | `58.4 ms` | **`5.1 ms`** | **363x** | **11.4x** |
| `rolling_slope(w=15)` (`O(1)` sliding OLS) | `2,659.0 ms` | `17.0 ms` | **`3.9 ms`** | **683x** | **4.4x** |

### 2. ML/DL & Statistical Guardrails (201,600 1-Min Telemetry Rows, 60-Min Purged Chronological Split)
| Model / Detector | Metric | Score / Outcome |
|---|---|---|
| **XGBoost Early-Warning (`label_throttle_15m`)** | PR-AUC (Overall / Non-Throttling Onset) | **0.9603** / **0.6415** (vs Persistence `0.7504` / `0.0111`, McNemar $p = 5.84 \times 10^{-8}$) |
| **Cost-Benefit Threshold (`0.5362` on Val)** | Test Precision / Recall / Expected Cost | **0.754** / **0.958** (`95% CI: 0.947 to 0.967`) / Cost **1,256** (vs Persistence `4,308`, No-Model `17,160`) |
| **PyTorch LSTM Autoencoder (`seq_len=30`)** | Unsupervised Test AUROC / PR-AUC / FAR | **0.8111** / **0.6490** / **0.88%** false-alarm rate (`89.1%` pump wear & `80.6%` leak peak recall) |
| **Tabular CUSUM (`k=0.5σ, h=8.0σ`)** | Episode Detection & False Alarms | **12/12** pump wear (median 14 min), **11/11** leaks (median 12 min), **0** pre-onset false alarms |

### 3. GenAI RAG Copilot (`pgvector` HNSW + Prompt `v1` vs `v2`) & Go Gateway Load Test
- **RAG & Security (`sirkulyr-llmops-eval`, 8 Golden Scenarios):** Retrieval `HitRate@6 = 100%`, Anti-Hallucination `Citation Precision = 100%`, Adversarial `Prompt-Injection Pre-LLM Block Rate = 100%`, `Secret Redaction = 100%`. Prompt `v2` lifts `exact_chunk_action_rate` (`0% -> 100%`), `safety_interlock_recall` (`0% -> 100%`), and `action_keyword_recall` (`68.8% -> 100%`).
- **Go Gateway Concurrency (`/app/loadtest`):** Sustains **46.7 req/s** under **150 concurrent goroutines**, allowing `200=103` within burst capacity and shedding `429=47` excess burst requests in `3.28 ms` with **0** `5xx` or network errors.

---

## Defense-in-Depth Security Baseline

| Layer | Control Implemented |
|---|---|
| **Network & Containers** | All Docker Compose ports bound strictly to `127.0.0.1`; multi-stage non-root images (`UID 10001` on Backend/Gateway, `UID 101` on `nginx-unprivileged` Frontend); `no-new-privileges:true`; `.dockerignore` excludes `.env`. |
| **Database Least Privilege** | PostgreSQL role `sirkulyr_readonly` holds `SELECT`-only grants; `sirkulyr_agent_writer` holds `SELECT, INSERT, UPDATE` exclusively on `agent_action_logs` (plus `SELECT` on `gpu_racks`) with zero write access to telemetry or SOP vectors; 100% parameterized SQL. |
| **Model Supply Chain** | Startup **SHA-256 manifest verification** (`ml/artifacts/sha256_manifest.json`) prior to weight loading; PyTorch loaded strictly with `weights_only=True`. |
| **API Edge & Gateway** | Constant-time `X-API-Key` (`crypto/subtle.ConstantTimeCompare`) at Go Gateway + `X-Internal-Token` (`secrets.compare_digest`) at FastAPI; 64 KB `MaxBytesReader` (`413`); explicit-origin CORS (`403`); sanitized errors (`X-Request-ID`); UI stores API key only in browser `sessionStorage`. |
| **LLM & RAG Security** | Regex + structural prompt-injection circuit breaker (short-circuits **before** calling Gemini API), API-key/DB-URI/Bearer redaction prior to LLM & MLflow trace export, XML tag fencing (`<`/`>` escaped), and deterministic chunk/section/page citation verifier. |
| **Kubernetes & DevSecOps** | K8s default-deny `NetworkPolicy` microsegmentation + `PodSecurity` non-root/dropped-capabilities; GitHub Actions pipeline running **Gitleaks**, **Trivy** (IaC + container images), **`pip-audit`**, **`govulncheck`**, `go test -race`, and `pytest`. |

---

## Agentic Workflow (LangGraph, Operational Tools & HITL Guardrails)

Alongside the single-pass `SirkulyrCopilot` (`/api/v1/investigate`), Phase 5.5 adds **`SirkulyrAgent`** (`rag/agent.py`, `/api/v1/agent/investigate`) built on a bounded **LangGraph `StateGraph`** (`recursion_limit = AGENT_MAX_ITERATIONS * 2 + 2`) with MLflow span tracing (`sirkulyr-agentic-copilot`) and four Pydantic-validated tools (`rag/tools.py`):

1. `query_rack_telemetry_history(rack_id, window_minutes)` (`5..120` min via `sirkulyr_readonly`): computes min/max/avg/slope and warning-breach row counts to separate persistent degradation from single-sample spikes.
2. `check_statistical_health(rack_id)`: runs two-sample KS, quantile PSI, and `8-sigma` tabular CUSUM to distinguish acute hydraulic faults from gradual cold-plate fouling or sensor drift.
3. `search_sop_manual(query, top_k)`: performs multi-hop `pgvector` retrieval so co-occurring faults (such as manifold pressure loss plus elevated GPU temperature) cite separate SOP clauses verified post-run by `verify_citations`.
4. `dispatch_mitigation_ticket(rack_id, action, severity, rationale)`: enforces a deterministic **Human-in-the-Loop (HITL)** safety rule. Any `CRITICAL` ticket or high-impact physical action (`ISOLATE_MANIFOLD`, `MIGRATE_GPU_WORKLOAD`, `FAILOVER_REDUNDANT_PUMP`) is forced into `PENDING_APPROVAL` until an operator approves or rejects it via `POST /api/v1/agent/tickets/{ticket_id}/decision`, persisted through `sirkulyr_agent_writer` and optionally forwarded to `AUTOMATION_WEBHOOK_URL` (n8n / Power Automate JSON envelope).

---

## Repository Structure

```text
sirkulyr/
├── .github/workflows/ci-cd.yml   # DevSecOps CI/CD (Gitleaks, Trivy, pip-audit, govulncheck, pytest, go test -race)
├── notebooks/
│   └── 01_eda_and_business_impact.ipynb
├── data/
│   ├── raw/                      # DVC-tracked CSV snapshots (*.dvc)
│   ├── schema.sql                # PostgreSQL + pgvector + least-privilege sirkulyr_readonly role
│   ├── feature_engineering.sql   # Leak-free rolling thermal/hydraulic features & future-only labels
│   └── generate_dummy_data.py    # Physics-informed synthetic CDU telemetry generator & DB loader
├── cpp_core/                     # C++17 pybind11 thermodynamics & hard-rule pre-filter (`sirkulyr_core`)
├── ml/                           # XGBoost+SHAP, PyTorch LSTM Autoencoder, KS/PSI/CUSUM guardrails, SHA-256 manifest
├── rag/                          # SOP PDF generator, pgvector ingestion, YAML prompts v1/v2, security, RAGAS eval
├── backend/                      # FastAPI service + multi-stage non-root Dockerfile
├── go_gateway/                   # Go 1.23 worker-pool gateway, Token Bucket, async alerter & CLI load tester
├── frontend/                     # React 18 + Vite + TypeScript + Tailwind + Recharts + unprivileged Nginx
├── k8s/                          # Namespace, ConfigMap, Secret template, Deployments, HPA, default-deny NetworkPolicy
├── deploy/
│   ├── gcp/                      # GCP Cloud Run service manifests & Artifact Registry deploy script
│   └── aws/                      # AWS ECS Fargate task definitions, deploy script & KMS/ECR/ALB Terraform IaC
├── tests/                        # Phase 3, Phase 4 & Phase 5 automated unit/integration test suites
├── docker-compose.yml            # Full 5-container localhost stack (postgres, mlflow, backend, go_gateway, frontend)
├── .env.example                  # Safe environment variable template (zero hardcoded secrets)
└── requirements.txt
```

---

## Quick Start (Full 5-Container Local Stack)

### 1. Configure Environment & Launch Stack
```powershell
copy .env.example .env
# Edit .env and replace every CHANGE_ME / placeholder with strong random secrets (+ optional GEMINI_API_KEY)
docker compose up -d --build
```

| Service | Localhost URL | Notes |
|---|---|---|
| **React Operations Console** | `http://127.0.0.1:3000` | Click **Set X-API-Key** in header and paste `GATEWAY_API_KEY` from `.env` |
| **Go Ingestion Gateway** | `http://127.0.0.1:8080/health` | Requires `X-API-Key` on `/api/v1/*` |
| **FastAPI Inference & RAG Docs** | `http://127.0.0.1:8000/docs` | Requires `X-Internal-Token` |
| **MLflow Tracking & Registry UI** | `http://127.0.0.1:5000` | Experiments, Model Registry & GenAI Traces |
| **PostgreSQL 16 + `pgvector`** | `127.0.0.1:5432` | Admin loader + `sirkulyr_readonly` role |

### 2. Seed Data, SOP Vectors & Run High-Concurrency Load Test
```powershell
pip install -r requirements.txt
pip install ./cpp_core
python data/generate_dummy_data.py --load
python rag/ingest_sops.py --regenerate

# Run Go CLI high-concurrency load tester inside the gateway container
docker exec sirkulyr-gateway /app/loadtest -requests 100 -concurrency 16
```

### 3. Run Local ML/RAG Pipelines & Automated Tests
```powershell
python cpp_core/benchmark_cpp_vs_python.py
python ml/train_xgb.py
python ml/train_lstm_ae.py
python ml/run_guardrails.py
python data/migrate_phase5_5.py
python -m rag.copilot --scenario pump micro_leak fouling   # add --offline if GEMINI_API_KEY is unset
python -m rag.agent --offline                              # omit --offline for live Gemini LangGraph agent
python rag/eval/evaluate_rag.py --offline                  # omit --offline for live Gemini RAGAS judge
pytest -m "not live_llm" -v
```

---

## Kubernetes & Multi-Cloud Deployment

### Kubernetes (Kind / Minikube / Managed K8s)
```bash
# Load locally built images into Kind (example)
kind load docker-image sirkulyr-backend:phase4 sirkulyr-go-gateway:phase4 sirkulyr-frontend:phase5

# Create namespace & runtime Secret from .env (never commit real secrets)
kubectl apply -f k8s/00-namespace.yaml
kubectl create secret generic sirkulyr-secrets -n sirkulyr --from-env-file=.env

# Apply ConfigMap, StatefulSet/Deployments, Services, HPA & default-deny NetworkPolicies
kubectl apply -k k8s/
kubectl get pods,svc,hpa,networkpolicy -n sirkulyr
```

### Cloud Deployment (GCP Cloud Run & AWS ECS Fargate + Terraform)
- **GCP Cloud Run:** Configure `GCP_PROJECT_ID`, `GCP_REGION`, and `CLOUD_SQL_PRIVATE_IP` (plus Secret Manager entries), then run `bash deploy/gcp/deploy_cloud_run.sh`. `sirkulyr-backend` deploys with `run.googleapis.com/ingress: internal` so external traffic must traverse `sirkulyr-go-gateway`.
- **AWS ECS Fargate & Terraform:** Provision KMS-encrypted immutable ECR repositories, TLS 1.3 ALB, least-privilege Security Groups, ECS Fargate service, and CPU Target-Tracking Auto Scaling via `cd deploy/aws/terraform && terraform init && terraform plan`, then roll out images with `bash deploy/aws/deploy_ecs.sh`.
