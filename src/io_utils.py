"""IO helper functions for downloading PDFs and extracting text."""

from pathlib import Path

import requests
from pypdf import PdfReader


def download_pdf(url, raw_dir):
    # Download a PDF from URL into the raw data directory.
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    filename = url.split("/")[-1].split("?")[0] or "transcript.pdf"
    out_path = Path(raw_dir) / filename
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    out_path.write_bytes(response.content)
    return out_path


def extract_text(pdf_path):
    # Extract all text from a PDF file using PyPDF.
    reader = PdfReader(str(pdf_path))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages_text)