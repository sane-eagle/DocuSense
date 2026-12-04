"""Local OCR, page-layout extraction, and zero-shot document classification API."""

from __future__ import annotations

import io
import logging
import re
import threading
from pathlib import Path
from typing import Any

import fitz
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parent
MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_PAGES = 40
ALLOWED_IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
DOCUMENT_TYPES = [
    "invoice",
    "receipt",
    "contract or legal agreement",
    "business form",
    "business report",
    "letter or business correspondence",
    "identity document",
    "bank or financial statement",
    "purchase order",
    "resume or curriculum vitae",
    "other document",
]

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("docusense")
app = FastAPI(title="DocuSense Document Processor", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_ocr_engine: Any = None
_classifier: Any = None
_ocr_lock = threading.Lock()
_classifier_lock = threading.Lock()


def get_ocr_engine() -> Any:
    """Load RapidOCR once. Its ONNX weights are downloaded on first OCR use."""
    global _ocr_engine
    if _ocr_engine is None:
        with _ocr_lock:
            if _ocr_engine is None:
                from rapidocr import RapidOCR

                _ocr_engine = RapidOCR()
    return _ocr_engine


def get_classifier() -> Any:
    """Load the text-classification model once, on the first processed document."""
    global _classifier
    if _classifier is None:
        with _classifier_lock:
            if _classifier is None:
                import torch
                from transformers import pipeline

                torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
                _classifier = pipeline(
                    "zero-shot-classification",
                    model="cross-encoder/nli-deberta-v3-xsmall",
                    device=-1,
                )
    return _classifier


def classify_text(text: str) -> dict[str, Any]:
    text = " ".join(text.split())[:12000]
    if not text:
        return {"label": "Unclassified", "score": 0.0, "alternatives": []}
    result = get_classifier()(
        text,
        candidate_labels=DOCUMENT_TYPES,
        hypothesis_template="This document is a {}.",
        multi_label=False,
    )
    alternatives = [
        {"label": label.title(), "score": round(float(score), 4)}
        for label, score in zip(result["labels"][:5], result["scores"][:5])
    ]
    return {
        "label": alternatives[0]["label"],
        "score": alternatives[0]["score"],
        "alternatives": alternatives,
    }


def _box_tuple(box: Any) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    return float(x0), float(y0), float(x1), float(y1)


def _layout_kind(text: str, box: tuple[float, float, float, float], page_height: float) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""
    if re.search(r"\$\s?\d|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b(?:total|subtotal|tax|qty|amount due)\b", cleaned, re.I):
        return "Table / value"
    upper = sum(char.isalpha() and char.isupper() for char in cleaned)
    letters = sum(char.isalpha() for char in cleaned)
    if (letters and upper / letters > 0.82 and len(cleaned) < 110) or (box[1] < page_height * 0.18 and len(cleaned) < 90 and not cleaned.endswith(".")):
        return "Heading"
    return "Text line"


def _native_pdf_page(page: fitz.Page, page_number: int) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    page_rect = page.rect
    raw = page.get_text("dict", sort=True)
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            text = "".join(span.get("text", "") for span in spans).strip()
            if not text:
                continue
            bbox = _box_tuple(line.get("bbox", (0, 0, 0, 0)))
            max_size = max((float(span.get("size", 0)) for span in spans), default=0)
            kind = _layout_kind(text, bbox, page_rect.height)
            if max_size > 0 and max_size >= 15:
                kind = "Heading"
            blocks.append({
                "text": text,
                "kind": kind,
                "confidence": 1.0,
                "bbox": [round(v, 1) for v in bbox],
                "page_width": round(page_rect.width, 1),
                "page_height": round(page_rect.height, 1),
                "source": "embedded text",
                "page": page_number,
            })
    return blocks


def _ocr_image(image: Image.Image, page_number: int, source: str) -> list[dict[str, Any]]:
    rgb = image.convert("RGB")
    pixels = np.asarray(rgb)
    output = get_ocr_engine()(pixels)
    if output is None or not getattr(output, "txts", None):
        return []
    width, height = rgb.size
    blocks: list[dict[str, Any]] = []
    for points, text, confidence in zip(output.boxes, output.txts, output.scores):
        text = str(text).strip()
        if not text:
            continue
        coords = np.asarray(points, dtype=float).reshape(-1, 2)
        x0, y0 = coords.min(axis=0)
        x1, y1 = coords.max(axis=0)
        bbox = (float(x0), float(y0), float(x1), float(y1))
        blocks.append({
            "text": text,
            "kind": _layout_kind(text, bbox, height),
            "confidence": round(float(confidence), 4),
            "bbox": [round(v, 1) for v in bbox],
            "page_width": width,
            "page_height": height,
            "source": source,
            "page": page_number,
        })
    blocks.sort(key=lambda block: (block["bbox"][1], block["bbox"][0]))
    return blocks


def _document_pages(filename: str, data: bytes) -> tuple[list[dict[str, Any]], int]:
    extension = Path(filename).suffix.lower()
    all_blocks: list[dict[str, Any]] = []
    if extension == ".pdf":
        try:
            document = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise ValueError("This PDF could not be opened. It may be damaged or password-protected.") from exc
        with document:
            if document.is_encrypted:
                raise ValueError("Password-protected PDFs are not supported yet.")
            page_count = len(document)
            if page_count == 0:
                raise ValueError("The PDF contains no pages.")
            if page_count > MAX_PAGES:
                raise ValueError(f"This PDF has {page_count} pages. The current limit is {MAX_PAGES} pages per file.")
            for index, page in enumerate(document):
                page_number = index + 1
                blocks = _native_pdf_page(page, page_number)
                # Empty or image-only PDF pages are rendered and passed through OCR.
                if not blocks:
                    pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                    blocks = _ocr_image(image, page_number, "OCR")
                    scale = 2.0
                    for block in blocks:
                        block["bbox"] = [round(v / scale, 1) for v in block["bbox"]]
                        block["page_width"] = round(page.rect.width, 1)
                        block["page_height"] = round(page.rect.height, 1)
                all_blocks.extend(blocks)
        return all_blocks, page_count

    if extension not in ALLOWED_IMAGE_TYPES:
        raise ValueError("Use a PDF or an image file (PNG, JPG, TIFF, BMP, or WEBP).")
    try:
        image = Image.open(io.BytesIO(data))
        image.verify()
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("This image could not be opened. Check that the file is a valid image.") from exc
    if getattr(image, "n_frames", 1) > MAX_PAGES:
        raise ValueError(f"This image has more than {MAX_PAGES} frames.")
    for index in range(getattr(image, "n_frames", 1)):
        image.seek(index)
        all_blocks.extend(_ocr_image(image.copy(), index + 1, "OCR"))
    return all_blocks, max(1, getattr(image, "n_frames", 1))


def analyze_document(filename: str, data: bytes) -> dict[str, Any]:
    blocks, page_count = _document_pages(filename, data)
    text = "\n".join(block["text"] for block in blocks)
    classification = classify_text(text)
    confidences = [block["confidence"] for block in blocks if block["source"] == "OCR"]
    ocr_confidence = round(sum(confidences) / len(confidences), 4) if confidences else None
    return {
        "filename": Path(filename).name,
        "page_count": page_count,
        "text_block_count": len(blocks),
        "ocr_confidence": ocr_confidence,
        "classification": classification,
        "text": text,
        "layout": blocks,
    }


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "ocr_ready": _ocr_engine is not None,
        "classifier_ready": _classifier is not None,
        "max_file_bytes": MAX_FILE_BYTES,
        "max_pages": MAX_PAGES,
    }


@app.post("/api/process")
async def process_document(file: UploadFile = File(...)) -> JSONResponse:
    filename = Path(file.filename or "document").name
    extension = Path(filename).suffix.lower()
    if extension != ".pdf" and extension not in ALLOWED_IMAGE_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported file type. Upload a PDF or supported image.")
    data = await file.read(MAX_FILE_BYTES + 1)
    await file.close()
    if not data:
        raise HTTPException(status_code=400, detail="The selected file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Files must be 25 MB or smaller.")
    try:
        result = await run_in_threadpool(analyze_document, filename, data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Document processing failed for %s", filename)
        message = "The processor could not analyze this file. Check that model dependencies are installed and try again."
        if "huggingface" in str(exc).lower() or "model" in str(exc).lower():
            message = "The classification model could not be loaded. Check the internet connection for the first model download, then retry."
        raise HTTPException(status_code=503, detail=message) from exc
    return JSONResponse(result)


@app.get("/api/labels")
async def labels() -> dict[str, list[str]]:
    return {"document_types": [label.title() for label in DOCUMENT_TYPES]}


# Serve the UI from the same local app so the browser and processor share an origin.
app.mount("/", StaticFiles(directory=ROOT, html=True), name="web")

