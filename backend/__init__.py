"""Expose the root backend package so the API and tracking modules share one import path."""

from pathlib import Path


_OCR_BACKEND = Path(__file__).resolve().parent / "ocr" / "backend"
if _OCR_BACKEND.is_dir():
    __path__.append(str(_OCR_BACKEND))
