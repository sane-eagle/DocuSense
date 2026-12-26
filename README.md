# DocuSense

DocuSense currently implements the first two document-intelligence features with a split deployment in mind:

1. **OCR and page layout:** extracts embedded PDF text and its page coordinates; renders scanned PDF pages and runs RapidOCR; runs RapidOCR on uploaded images. Results are returned as page-numbered text blocks with bounding boxes, confidence, and a lightweight heading/table-value/text-line label.
2. **Automatic document classification:** runs a quantized zero-shot DeBERTa model in the visitor's browser and returns ranked document type predictions. The OCR service returns text only; it does not load PyTorch or the classification model.

The static frontend is in `frontend/` (`index.html`, `styles.css`, `app.js`, `config.js`). `processor.py` provides the FastAPI OCR service and serves the frontend locally from that folder. `processor_backup.py` preserves the prior all-in-one implementation for rollback. The dashboard metrics begin at zero and are calculated from successful processing results in the current browser session.

## Run locally on Windows

Use Python 3.10 or newer. From this folder, run:

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn processor:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). RapidOCR weights download on first OCR use. Browser classification downloads the Transformers.js runtime and `Xenova/nli-deberta-v3-xsmall` model once per browser cache. The UI supports PDF, PNG, JPG, TIFF, BMP, and WEBP files up to 25 MB; PDFs are limited to 40 pages per file.

## Deploy as Vercel + Render

1. Deploy the repository root as a Render web service using the included `Dockerfile` (the existing backend service can remain in place).
2. In Vercel, import this GitHub repository and set **Framework Preset: Other**, **Root Directory: `frontend`**, **Build Command: blank**, **Output Directory: `.`**, and **Install Command: blank**.
3. Set `window.DOCUSENSE_API_URL` in `frontend/config.js` to the actual Render service URL (for example, `https://your-service.onrender.com`). The browser downloads and runs the quantized classifier locally; Render handles only file OCR and layout extraction. If the frontend and processor are deployed together on Render, leave this setting blank so the frontend automatically uses its current origin.
4. After Vercel gives you the production domain, set Render's `DOCUSENSE_FRONTEND_ORIGIN` environment variable to that exact origin (for example, `https://docusense.vercel.app`), then redeploy the backend.

On page load, the frontend calls `/api/health` and retries while Render wakes up. The UI shows the wake-up state and keeps processing disabled until the backend responds. This moves the Render cold-start wait to the start of the visit; it does not prevent the free backend from sleeping.

Render Free can sleep while idle, so the first API request after inactivity may take time or time out. The browser model also has an initial download cost and requires a modern browser with WebAssembly support. Benchmark peak memory and cold-start behavior on the actual free instance before relying on production traffic; this split reduces backend model memory but does not guarantee a specific Render memory footprint.

## API

- `GET /api/health` — OCR service status and upload limits.
- `POST /api/process` — multipart form upload with a `file` field; returns recognized text, per-block layout coordinates, and OCR confidence. The frontend classifies that text locally in the browser.

The OCR service does not persist uploaded documents. Classification runs in the browser, so extracted document text is not sent back to Render for classification. Zero-shot scores are model confidence estimates rather than calibrated probabilities; review low-confidence predictions before relying on them.

## Current scope

This step covers OCR/layout and document classification. Structured field extraction and cross-document comparison are intentionally left for the next development step.
