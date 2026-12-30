# RICE — DPDP-Ready Privacy Gateway

A local-first privacy and data-protection gateway built for **Digital Personal Data Protection (DPDP)** workflows. It detects, tokenizes, redacts, encrypts, and governs Personal Identifiable Information (PII) across **text, documents, and identity/document images** before data leaves the boundary to external or local Large Language Models (LLMs).

---

## Key Features

- **Structured & Indian PII Detection (`Microsoft Presidio` + `spaCy`)**
  - Custom India-specific recognizers with format/checksum validation: **AADHAAR** (Verhoeff & context validation), **PAN**, **GSTIN**, **VOTER_ID**, and **PASSPORT**.
  - Standard PII entities: **EMAIL**, **PHONE**, **CREDIT_CARD**, **IP_ADDRESS**, **URL**, and **IBAN**, plus business fields (**LOAN_AMOUNT**, **ANNUAL_INCOME**).
- **Local CPU NER (`GLiNER`) + Deterministic Entity Merging**
  - Local **`urchade/gliner_small-v2.1`** NER for unstructured **PERSON**, **ADDRESS**, and **LOCATION** entities with chunking and exact character-offset mapping for long documents.
  - Unified `EntityMerger` for canonical entity normalization and priority-based overlap resolution.
- **Secure Tokenization & Fernet-Encrypted Token Vault**
  - Typed request-scoped placeholders (`<PERSON_1>`, `<AADHAAR_1>`, `<PAN_1>`, etc.) with deterministic intra-request deduplication.
  - Symmetric **Fernet** encryption (`cryptography.fernet.Fernet`) storing **ciphertext only** inside a TTL-expiring vault (`InMemoryTokenVault`) with sanitized-only outbound prompts and local reinsertion.
- **Multi-Modal Image Privacy Scanner (`OpenCV YuNet`, `YOLOv8n`, `EasyOCR`)**
  - Multi-scale face detection using **OpenCV YuNet** (with orientation passes & Haar fallback) covering portrait photos on Aadhaar cards, PAN cards, passports, and general photos.
  - Person detection powered by **YOLOv8n** (`ultralytics`).
  - Enhanced **English + Hindi (`devanagari`) EasyOCR** pipeline with upscaling, denoising/CLAHE contrast enhancement, orientation/skew handling, visual line merging, and split-token bounding-box combination.
  - Three selectable privacy modes: **Face Blur** (`face_blur`), **Person Blur** (`person_blur`), and **Complete Privacy** (`complete_privacy`), verified with pixel-level Gaussian blur checks, OCR confidence, category counts, and model/protection status warnings.
- **Document Upload, Review & PDF Compliance Reports**
  - Multi-format parsing (**PDF**, **DOCX**, **XLSX**, **CSV**, **JSON**, **TXT**), encrypted text storage, LLM-assisted risk/trust scoring, human review workflows, and downloadable compliance PDF reports.
- **LLM Gateway (`Gemini` & Local `Ollama`)**
  - Supports **Google Gemini** (`google-genai`) and local **Ollama** models with explicit provider selection and leakage checks before transmission.
- **Dynamic Privacy Policy Engine & Access Governance**
  - Purpose-based rule sets (`GENERAL`, `KYC`, `LOAN_PROCESSING`, `CUSTOMER_SUPPORT`, `INSURANCE`), custom regex entity definitions with ReDoS safety checks, policy rollback history, and access request workflows.
- **SQLite Audit Logging**
  - Persistent local SQLite audit trail storing sanitized prompts, compliance metadata, and latency metrics, protected by optional `X-Audit-Key` or localhost checks.
- **Direct Local/Demo Workspace (No Login Required)**
  - Opens directly on the unified dashboard at `http://localhost:5173/` without login, registration, or JWT barriers.

> **Verification Disclaimer:** Format and checksum checks (e.g., Aadhaar Verhoeff or GSTIN check-digit validation) confirm structural syntax only — they do not verify whether an identifier is officially issued or active. Automated OCR and visual PII redaction also provide confidence and partial-protection indicators when manual review is recommended.

> **Local/Demo Security Notice:** Authentication (login/registration/JWT) is intentionally disabled for local demo evaluation. Do not expose this unauthenticated backend directly to untrusted public networks. Never commit `.env` files, `TOKEN_VAULT_KEY`, API keys, or local `.db` / uploaded files.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend API** | Python 3.10–3.12, FastAPI, Uvicorn, Pydantic v2 |
| **Structured & NER PII** | Microsoft Presidio (`presidio-analyzer`), spaCy (`en_core_web_sm`), GLiNER (`urchade/gliner_small-v2.1`), PyTorch (CPU), Hugging Face Transformers |
| **Image Privacy & OCR** | OpenCV (`FaceDetectorYN` / YuNet + Haar), Ultralytics YOLOv8n, EasyOCR (English + Devanagari Hindi), Pillow, scikit-image |
| **Document Parsing** | `pypdf`, `pdfplumber`, `python-docx`, `openpyxl` |
| **Security & Storage** | `cryptography` (Fernet), SQLite (`audit_logs.db`, `access_control.db`, `documents.db`, `images.db`, `policies.db`) |
| **LLM Providers** | Google Gemini (`google-genai`), Ollama (local HTTP API) |
| **Frontend UI** | React 19, TypeScript, Vite, Tailwind CSS, React Router, Axios, Framer Motion, Lucide Icons |
| **Testing** | Pytest, HTTPX |

---

## Project Structure

```text
RICE-main/
├── backend/
│   ├── access/          # Access request & permission governance services/routers
│   ├── audit/           # SQLite audit repository, service & audit API router
│   ├── detection/       # Presidio, GLiNER, EntityMerger, Indian recognizers & evaluator
│   ├── documents/       # Document parsers, trust validator, service & PDF report generator
│   ├── images/          # Image privacy scanner (YuNet, YOLO, EasyOCR, PII blur & history)
│   ├── llm/             # Gemini & Ollama clients and provider factory
│   ├── policy/          # Dynamic privacy policy engine, JSON rules & admin router
│   ├── schemas/         # Pydantic request & response schemas
│   ├── security/        # Fernet encryption, KeyManager & InMemoryTokenVault
│   ├── tokenization/    # PIITokenizer, MappingManager & PlaceholderReinserter
│   ├── utils/           # Aadhaar/PAN/GSTIN/Voter ID/Passport structural validators
│   ├── tests/           # Automated Pytest suite
│   ├── config.py        # Central settings loader
│   ├── main.py          # FastAPI application entrypoint & lifespan initialization
│   └── requirements.txt # Python dependencies
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── components/  # Reusable UI components
│   │   ├── context/     # Toast notification context
│   │   ├── layouts/     # Main AppLayout & consolidated navigation sidebar
│   │   ├── pages/
│   │   │   ├── admin/       # Admin dashboard, access approvals, enterprises & policy config
│   │   │   └── enterprise/  # Main dashboard, document processing, image scanner & requests
│   │   ├── services/    # Typed Axios API clients
│   │   ├── types/       # TypeScript API contracts
│   │   └── App.tsx      # Direct-access application router
│   ├── .env.example
│   ├── package.json
│   ├── tailwind.config.js
│   └── tsconfig.json
├── .env.example         # Root environment template
├── .gitignore
└── README.md
```

---

## Installation & Setup

### Prerequisites
- **Python 3.10+** (3.10–3.12 recommended)
- **Node.js 18+** and **npm**
- Windows PowerShell (or compatible shell)

### 1. Backend Setup

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

#### Pre-download GLiNER Model (One-Time)
```powershell
$env:HF_HUB_OFFLINE = "0"
.\venv\Scripts\python.exe -c "from gliner import GLiNER; GLiNER.from_pretrained('urchade/gliner_small-v2.1')"
```

#### Image Scanner Model Weights
Large binary model files (`backend/data/models/`) and local SQLite files (`backend/data/*.db`) are excluded from version control via `.gitignore`:
- **OpenCV YuNet face detector**: Place `face_detection_yunet_2023mar.onnx` at `backend/data/models/yunet/face_detection_yunet_2023mar.onnx` (official OpenCV Zoo release).
- **YOLOv8n & EasyOCR**: Automatically downloaded/cached into `backend/data/models/yolo/` (`yolov8n.pt`) and `backend/data/models/easyocr/` (`craft_mlt_25k.pth`, `english_g2.pth`, `devanagari.pth`) on first scan if internet access is available.

### 2. Environment Configuration

Generate a Fernet encryption key:
```powershell
.\venv\Scripts\python.exe -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Create `backend\.env` from `.env.example` (never commit `.env` files):
```ini
TOKEN_VAULT_KEY=<generated-fernet-key>
TOKEN_VAULT_TTL_SECONDS=900
GLINER_LOCAL_FILES_ONLY=true

# Optional LLM settings
LLM_PROVIDER=gemini
GEMINI_API_KEY=<your-gemini-api-key>
GEMINI_MODEL=gemini-3.8-flash
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=qwen2.5:1.5b

# Local storage paths (ignored by Git)
AUDIT_DB_PATH=data/audit_logs.db
ACCESS_DB_PATH=data/access_control.db
AUDIT_API_KEY=
```

Create `frontend\.env` from `frontend\.env.example` and point it to the backend port (`8000` by default):
```ini
VITE_API_BASE_URL=http://127.0.0.1:8000
```

### 3. Frontend Setup

```powershell
cd frontend
npm install
```

---

## Running the Application

### Start Backend (`http://127.0.0.1:8000`)
```powershell
cd backend
$env:GLINER_LOCAL_FILES_ONLY = "true"
.\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```
- Health check: `http://127.0.0.1:8000/health`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

### Start Frontend (`http://localhost:5173`)
In a separate terminal:
```powershell
cd frontend
npm run dev
```
Open **`http://localhost:5173/`** — the dashboard loads directly without login or registration.

---

## Automated Tests & Build Checks

### Backend Test Suite
```powershell
cd backend
$env:GLINER_LOCAL_FILES_ONLY = "true"
.\venv\Scripts\python.exe -m pytest -v
```

### Frontend TypeScript Check & Production Build
```powershell
cd frontend
npm run build
```

---

## Core API Endpoints

- `GET /health` — Engine, Presidio, and GLiNER health status
- `POST /api/detect` — Detect PII entities in text
- `POST /api/tokenize` — Policy-based tokenization with encrypted vault storage
- `POST /api/generate` — Sanitized prompt dispatch to Gemini/Ollama with local token restoration
- `POST /api/documents/upload` / `GET /api/documents` — Document parsing, PII redaction, and PDF compliance reports
- `POST /api/images/scan` — Image privacy scanning (`face_blur`, `person_blur`, `complete_privacy`)
- `GET /api/admin/privacy-config` — Policy inspection and dynamic entity rule management
- `GET /api/audit` — Sanitized SQLite audit log inspection
