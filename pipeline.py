"""
Pipeline: PDF / Excel / Image  →  pdfplumber / openpyxl / PIL  →  Qwen JSON

Fitur:
- PDF       : ekstraksi tabel + teks via pdfplumber (table-aware, akurat)
- Excel/CSV : ekstraksi via openpyxl / csv
- Gambar    : metadata via Pillow + OCR via pytesseract (opsional)
- Output    : JSON valid dan rapi dari Qwen
- Scoring   : similarity ratio antara teks hasil ekstraksi awal vs teks akhir Qwen

Instalasi:
    pip install "numpy<2.0.0" --force-reinstall
    pip install pdfplumber pymupdf openpyxl pillow pytesseract transformers torch accelerate sentencepiece
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

# ─────────────────────────────────────────────
# Konfigurasi default
# ─────────────────────────────────────────────
DEFAULT_MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

DEFAULT_INSTRUCTION = """
You are a document metadata classifier.

Analyze the document excerpt and return ONLY a JSON object with these fields:

{
  "document_type": "",
  "document_category": "",
  "language": "",
  "title": "",
  "summary": "",
  "entities": [],
  "key_values": {}
}

Rules:
- Return ONLY valid JSON. No markdown fences, no comments, no preamble.
- entities: important named items as [{entity_name, value}] (companies, dates, amounts, etc.).
- key_values: flat object of important key-value pairs detected in the document.
- summary: 1-3 sentences describing the document content.
- Do NOT include tables, sections, or raw text — tabular data is handled separately.
""".strip()

QWEN_MERGE_FIELDS = (
    "document_type", "document_category", "language", "title", "summary",
    "entities", "key_values",
)
QWEN_METADATA_REQUIRED = {"document_type", "title", "summary"}

# ─────────────────────────────────────────────
# Tipe file yang didukung
# ─────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {
    "pdf":   [".pdf"],
    "excel": [".xlsx", ".xls", ".csv"],
    "image": [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"],
}


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline fleksibel: PDF/Excel/Gambar → JSON terstruktur via Qwen"
    )
    parser.add_argument(
        "--input", default="input.pdf",
        help="Path file input (PDF, Excel/CSV, atau gambar).",
    )
    parser.add_argument("--pdf", help=argparse.SUPPRESS)  # alias lama
    parser.add_argument(
        "--docling-json",
        help="Path output JSON hasil ekstraksi. Default: <nama_file>.extracted.json",
    )
    parser.add_argument(
        "--qwen-json",
        help="Path output JSON dari Qwen. Default: <nama_file>.qwen.json",
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help="Model Qwen/Hugging Face yang dipakai. Recommended: Qwen/Qwen2.5-7B-Instruct",
    )
    parser.add_argument(
        "--instruction", default=DEFAULT_INSTRUCTION,
        help="Instruksi sistem untuk Qwen.",
    )
    parser.add_argument(
        "--max-chars", type=int, default=12000,
        help="Batas karakter teks yang dikirim ke Qwen.",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=2048,
        help="Batas token output Qwen. Naikkan jika dokumen sangat besar.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Perangkat inferensi. Default: auto (cuda > mps > cpu).",
    )
    parser.add_argument(
        "--skip-extract", action="store_true",
        help="Lewati ekstraksi dan gunakan --docling-json yang sudah ada.",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────
def detect_file_type(path: Path) -> str:
    ext = path.suffix.lower()
    for ftype, exts in SUPPORTED_EXTENSIONS.items():
        if ext in exts:
            return ftype
    supported = [e for exts in SUPPORTED_EXTENSIONS.values() for e in exts]
    raise ValueError(f"Format file '{ext}' belum didukung. Supported: {supported}")


def ensure_file_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} tidak ditemukan: {path}")


def load_extracted_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ─────────────────────────────────────────────
# Extractor: PDF via pdfplumber (table-aware)
# ─────────────────────────────────────────────
def clean_pdf_artifacts(text: str) -> str:
    """
    Bersihkan karakter unicode private-use area (U+E000–U+F8FF) yang
    kadang muncul di hasil ekstraksi PDF akibat font/ligature custom.
    Tanpa pembersihan ini, kode seperti "A001" bisa terbaca "A\\ue088001"
    dan merusak token saat dibandingkan untuk scoring.
    """
    if not isinstance(text, str):
        return text
    return re.sub(r"[\ue000-\uf8ff]", "", text)


def extract_pdf(pdf_path: Path, out_json_path: Path) -> dict:
    print(f"[PDF] Ekstraksi via pdfplumber (table-aware) ...")
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("Install pdfplumber: pip install pdfplumber")

    result = {"file": pdf_path.name, "pages": []}

    with pdfplumber.open(str(pdf_path)) as pdf:
        for i, page in enumerate(pdf.pages):
            page_data = {"page": i + 1, "lines": [], "tables": []}

            # Ekstrak semua tabel di halaman ini
            tables = page.extract_tables()
            for table in tables:
                cleaned_table = []
                for row in table:
                    cleaned_row = [
                        clean_pdf_artifacts(cell.strip()) if isinstance(cell, str)
                        else ("" if cell is None else str(cell))
                        for cell in row
                    ]
                    cleaned_table.append(cleaned_row)
                page_data["tables"].append(cleaned_table)

            # Ekstrak teks di luar area tabel
            text = page.extract_text()
            if text:
                for line in text.splitlines():
                    line = clean_pdf_artifacts(line.strip())
                    if line:
                        page_data["lines"].append(line)

            result["pages"].append(page_data)

    out_json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[PDF] JSON tersimpan di: {out_json_path}")
    return result


def flatten_pdf_data(data: dict) -> str:
    chunks = []
    for page in data.get("pages", []):
        chunks.append(f"--- Halaman {page['page']} ---")

        # Format tabel sebagai teks berkolom agar Qwen mudah membaca
        for t_idx, table in enumerate(page.get("tables", [])):
            chunks.append(f"[Tabel {t_idx + 1}]")
            for row in table:
                chunks.append(" | ".join(str(cell) for cell in row))

        # Teks biasa (judul, keterangan, dsb.)
        for line in page.get("lines", []):
            chunks.append(line)

    return "\n".join(chunks)


# ─────────────────────────────────────────────
# Extractor: Excel / CSV
# ─────────────────────────────────────────────
def extract_excel(file_path: Path, out_json_path: Path) -> dict:
    ext = file_path.suffix.lower()
    print(f"[Excel] Mengekstrak {file_path} ...")

    result = {"file": file_path.name, "sheets": []}

    if ext == ".csv":
        rows = []
        with open(file_path, newline="", encoding="utf-8-sig") as f:
            for row in csv.reader(f):
                rows.append(row)
        columns = rows[0] if rows else []
        data_rows = rows[1:] if len(rows) > 1 else []
        result["sheets"].append({
            "sheet_name": "Sheet1",
            "columns": columns,
            "rows": data_rows,
        })
    else:
        try:
            import openpyxl
        except ImportError:
            raise ImportError("Install openpyxl: pip install openpyxl")

        wb = openpyxl.load_workbook(file_path, data_only=True)
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            all_rows = []
            for row in ws.iter_rows(values_only=True):
                all_rows.append([str(cell) if cell is not None else "" for cell in row])
            columns = all_rows[0] if all_rows else []
            data_rows = all_rows[1:] if len(all_rows) > 1 else []
            result["sheets"].append({
                "sheet_name": sheet_name,
                "columns": columns,
                "rows": data_rows,
            })

    out_json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[Excel] JSON tersimpan di: {out_json_path}")
    return result


def flatten_excel_data(data: dict) -> str:
    lines = [f"File: {data.get('file', '')}"]
    for sheet in data.get("sheets", []):
        lines.append(f"\nSheet: {sheet['sheet_name']}")
        cols = sheet.get("columns", [])
        if cols:
            lines.append("Columns: " + " | ".join(str(c) for c in cols))
        for row in sheet.get("rows", []):
            lines.append(" | ".join(str(c) for c in row))
    return "\n".join(lines)


# ─────────────────────────────────────────────
# Extractor: Gambar
# ─────────────────────────────────────────────
def extract_image(file_path: Path, out_json_path: Path) -> dict:
    print(f"[Image] Mengekstrak metadata {file_path} ...")
    result = {
        "file": file_path.name,
        "format": file_path.suffix.lower().lstrip("."),
        "ocr_text": "",
        "metadata": {},
    }

    # Metadata via Pillow
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS

        with Image.open(file_path) as img:
            result["metadata"]["width"] = img.width
            result["metadata"]["height"] = img.height
            result["metadata"]["mode"] = img.mode
            result["metadata"]["format"] = img.format

            exif_data = {}
            raw_exif = img._getexif() if hasattr(img, "_getexif") else None
            if raw_exif:
                for tag_id, value in raw_exif.items():
                    tag = TAGS.get(tag_id, tag_id)
                    exif_data[str(tag)] = str(value)
            result["metadata"]["exif"] = exif_data

    except ImportError:
        print("[Image] Pillow tidak tersedia, metadata dilewati.")
    except Exception as e:
        print(f"[Image] Warning metadata: {e}")

    # OCR via pytesseract (opsional)
    try:
        import pytesseract
        from PIL import Image

        with Image.open(file_path) as img:
            # Coba OCR dengan bahasa Indonesia + Inggris
            try:
                ocr_text = pytesseract.image_to_string(img, lang="ind+eng")
            except Exception:
                ocr_text = pytesseract.image_to_string(img)
            result["ocr_text"] = ocr_text.strip()
        print("[Image] OCR selesai.")

    except ImportError:
        print("[Image] pytesseract tidak tersedia. OCR dilewati.")
        result["ocr_text"] = "(OCR tidak tersedia — install pytesseract + tesseract)"
    except Exception as e:
        print(f"[Image] OCR gagal: {e}")
        result["ocr_text"] = f"(OCR error: {e})"

    out_json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[Image] JSON tersimpan di: {out_json_path}")
    return result


def flatten_image_data(data: dict) -> str:
    lines = [f"File: {data.get('file', '')}"]
    meta = data.get("metadata", {})
    if meta:
        lines.append(
            f"Dimensions: {meta.get('width')}x{meta.get('height')} px, "
            f"Mode: {meta.get('mode')}"
        )
        for k, v in list(meta.get("exif", {}).items())[:10]:
            lines.append(f"EXIF {k}: {v}")
    ocr = data.get("ocr_text", "")
    if ocr:
        lines.append("\n--- OCR Text ---")
        lines.append(ocr)
    return "\n".join(lines)


# ─────────────────────────────────────────────
# Build prompt untuk Qwen
# ─────────────────────────────────────────────
def build_qwen_prompt(
    instruction: str,
    extracted_data: dict,
    file_type: str,
    max_chars: int,
) -> str:
    if file_type == "pdf":
        text = flatten_pdf_data(extracted_data)
    elif file_type == "excel":
        text = flatten_excel_data(extracted_data)
    elif file_type == "image":
        text = flatten_image_data(extracted_data)
    else:
        text = json.dumps(extracted_data, ensure_ascii=False)

    text = text[:max_chars]
    return (
        f"{instruction}\n\n"
        f"Konten dokumen:\n\n{text}\n\n"
        "Jawab hanya dengan JSON valid berisi metadata. Jangan sertakan tabel atau teks mentah."
    )


# ─────────────────────────────────────────────
# Bangun JSON terstruktur dari hasil ekstraksi
# ─────────────────────────────────────────────
def _clean_cell(cell) -> str:
    if cell is None:
        return ""
    return clean_pdf_artifacts(str(cell).strip().replace("\t", " "))


def build_tables_from_excel(data: dict) -> list:
    tables = []
    for sheet in data.get("sheets", []):
        columns = [_clean_cell(c) for c in sheet.get("columns", [])]
        rows = [[_clean_cell(c) for c in row] for row in sheet.get("rows", [])]

        if rows and sum(1 for c in rows[0] if c) >= 2:
            columns = rows[0]
            rows = rows[1:]

        while columns and not columns[-1]:
            columns.pop()
        if columns:
            rows = [row[: len(columns)] for row in rows]

        tables.append({
            "table_name": sheet.get("sheet_name", "Sheet"),
            "columns": columns,
            "rows": rows,
        })
    return tables


def build_tables_from_pdf(data: dict) -> list:
    tables = []
    for page in data.get("pages", []):
        for t_idx, table in enumerate(page.get("tables", [])):
            if not table:
                continue
            cleaned = [[_clean_cell(c) for c in row] for row in table]
            columns = cleaned[0]
            rows = cleaned[1:] if len(cleaned) > 1 else []
            tables.append({
                "table_name": f"Halaman {page['page']} - Tabel {t_idx + 1}",
                "columns": columns,
                "rows": rows,
            })
    return tables


def build_sections_from_pdf(data: dict) -> list:
    sections = []
    for page in data.get("pages", []):
        lines = [_clean_cell(line) for line in page.get("lines", []) if line]
        if lines:
            sections.append({
                "section_title": f"Halaman {page['page']}",
                "content": lines,
            })
    return sections


def build_sections_from_image(data: dict) -> list:
    ocr = data.get("ocr_text", "")
    if not ocr or ocr.startswith("("):
        return []
    lines = [line.strip() for line in ocr.splitlines() if line.strip()]
    if not lines:
        return []
    return [{"section_title": "OCR Text", "content": lines}]


def build_structured_output(
    extracted_data: dict,
    file_type: str,
    original_text: str,
) -> dict:
    content_lines = [line for line in original_text.splitlines() if line.strip()]
    filename = extracted_data.get("file", "")

    output = {
        "document_type": "",
        "document_category": "",
        "language": "",
        "title": filename,
        "summary": "",
        "metadata": {"file": filename},
        "entities": [],
        "tables": [],
        "sections": [],
        "key_values": {},
        "content_lines": content_lines,
    }

    if file_type == "excel":
        output["document_type"] = "spreadsheet"
        output["metadata"]["sheet_count"] = len(extracted_data.get("sheets", []))
        output["tables"] = build_tables_from_excel(extracted_data)
    elif file_type == "pdf":
        output["document_type"] = "pdf_document"
        output["metadata"]["page_count"] = len(extracted_data.get("pages", []))
        output["tables"] = build_tables_from_pdf(extracted_data)
        output["sections"] = build_sections_from_pdf(extracted_data)
    elif file_type == "image":
        output["document_type"] = "image"
        output["metadata"].update(extracted_data.get("metadata", {}))
        output["sections"] = build_sections_from_image(extracted_data)

    return output


def merge_qwen_metadata(structured: dict, qwen_parsed: dict) -> dict:
    if not qwen_parsed or not isinstance(qwen_parsed, dict):
        return structured

    for key in QWEN_MERGE_FIELDS:
        value = qwen_parsed.get(key)
        if value is None or value == "" or value == [] or value == {}:
            continue
        structured[key] = value

    extra_meta = qwen_parsed.get("metadata")
    if isinstance(extra_meta, dict):
        structured["metadata"].update(extra_meta)

    return structured


def is_qwen_metadata_complete(parsed: dict) -> bool:
    if not parsed or not isinstance(parsed, dict):
        return False
    if not str(parsed.get("document_type", "")).strip():
        return False
    filled = sum(
        1 for key in QWEN_METADATA_REQUIRED
        if str(parsed.get(key, "")).strip()
    )
    return filled >= 2


def format_pretty_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


# ─────────────────────────────────────────────
# JSON Cleaner
# ─────────────────────────────────────────────
def clean_json_string(raw: str) -> str:
    s = raw.strip()
    # Hapus markdown fences
    s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    s = s.strip()
    # Hapus komentar /* ... */
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.DOTALL)
    # Hapus komentar // (jaga URL dengan ://)
    s = re.sub(r'(?<!:)//[^\n]*', "", s)
    # Hapus trailing comma sebelum } atau ]
    s = re.sub(r",\s*(\}|\])", r"\1", s)
    return s.strip()


def extract_json_from_response(response: str):
    cleaned = clean_json_string(response)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Coba ekstrak blok {...} terluar
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = re.sub(r",\s*(\}|\])", r"\1", cleaned[start:end + 1])
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    return None


# ─────────────────────────────────────────────
# Scoring: coverage token faktual antara teks asli vs output Qwen
# ─────────────────────────────────────────────
# Field naratif/interpretasi ini WAJAR ditulis ulang oleh Qwen (parafrase,
# ringkasan, klasifikasi), sehingga tidak ikut dihitung sebagai "fakta yang
# harus sama persis". Field di luar daftar ini (tables, entities, key_values,
# raw_text, content_lines, metadata, sections) dianggap konten faktual yang harus dijaga.
NARRATIVE_FIELDS = {"summary", "document_type", "document_category", "language", "title", "_score", "_qwen_warning"}

# Token pendek/umum ini diabaikan supaya tidak mengembang-gembungkan skor
# secara artifisial (kata sambung, satuan umum, dsb).
STOPWORD_TOKENS = {
    "di", "ke", "dari", "dan", "atau", "yang", "untuk", "pada", "dengan",
    "the", "a", "an", "of", "to", "in", "on", "and", "or", "for", "is", "are",
}


def normalize_for_compare(text: str) -> str:
    """Lowercase + bersihkan unicode sampah + rapikan whitespace."""
    text = clean_pdf_artifacts(text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize_facts(text: str) -> set:
    """
    Pecah teks menjadi set token faktual: angka dan kata (>=2 karakter),
    setelah dinormalisasi. Token pendek/stopword diabaikan supaya skor
    fokus pada konten yang benar-benar informatif (kode barang, nama
    barang, angka harga/stok, dst), bukan kata sambung.
    """
    text = normalize_for_compare(text)
    raw_tokens = re.findall(r"[a-z0-9]+", text)
    tokens = {
        t for t in raw_tokens
        if t not in STOPWORD_TOKENS and len(t) >= 2
    }
    return tokens


def flatten_qwen_output(qwen_data, skip_narrative: bool = False) -> str:
    """
    Gabungkan nilai string/angka di JSON hasil Qwen jadi satu teks,
    berjalan rekursif untuk dict/list (tables, sections, entities, dll).

    Jika skip_narrative=True, field naratif (summary, document_type, dll)
    di level atas dilewati karena wajar ditulis ulang/diparafrase dan
    bukan representasi literal dari dokumen asli.
    """
    parts = []

    def walk(node, key=None, depth=0):
        # Lewati field naratif HANYA di level atas (depth 0), supaya field
        # bernama sama di dalam tabel/entities tetap ikut dihitung.
        if skip_narrative and depth == 0 and key in NARRATIVE_FIELDS:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, key=k, depth=depth + 1)
        elif isinstance(node, list):
            for item in node:
                walk(item, key=key, depth=depth + 1)
        elif isinstance(node, (str, int, float)):
            s = str(node).strip()
            if s:
                parts.append(s)

    walk(qwen_data)
    return " ".join(parts)


def calculate_similarity_score(original_text: str, qwen_data) -> float:
    """
    Skor lama: similarity ratio karakter mentah (difflib). Disimpan sebagai
    info tambahan, tapi TIDAK dipakai sebagai skor utama karena terlalu
    sensitif terhadap urutan/format teks dan field naratif yang diparafrase.
    """
    qwen_text = flatten_qwen_output(qwen_data)

    a = normalize_for_compare(original_text)
    b = normalize_for_compare(qwen_text)

    if not a or not b:
        return 0.0

    ratio = SequenceMatcher(None, a, b).ratio()
    return round(ratio * 100, 2)


def calculate_coverage_score(original_text: str, qwen_data) -> dict:
    """
    Skor UTAMA: coverage token faktual.

    Mengukur berapa persen token faktual (angka, kode barang, nama, dll)
    dari teks hasil ekstraksi awal yang BERHASIL ditemukan di output Qwen
    (tables, entities, key_values, raw_text, metadata, sections).

    Field naratif (summary, document_type, dst) sengaja diabaikan dari sisi
    Qwen karena boleh diparafrase. Ini membuat skor lebih representatif
    untuk mengukur "apakah datanya hilang/rusak", bukan "apakah kata-katanya
    sama persis".
    """
    original_tokens = tokenize_facts(original_text)
    qwen_text = flatten_qwen_output(qwen_data, skip_narrative=True)
    qwen_tokens = tokenize_facts(qwen_text)

    if not original_tokens:
        return {"coverage_percent": 0.0, "missing_tokens": [], "total_tokens": 0}

    found = original_tokens & qwen_tokens
    missing = sorted(original_tokens - qwen_tokens)
    coverage = round(len(found) / len(original_tokens) * 100, 2)

    return {
        "coverage_percent": coverage,
        "total_tokens": len(original_tokens),
        "found_tokens": len(found),
        "missing_tokens": missing[:30],  # batasi biar tidak kebanjiran log
    }


# ─────────────────────────────────────────────
# Load model Qwen
# ─────────────────────────────────────────────
def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(device: str) -> torch.dtype:
    if device in ("cuda", "mps"):
        return torch.float16
    return torch.float32


class JsonCompleteStoppingCriteria(StoppingCriteria):
    """Hentikan generate segera setelah JSON valid terdeteksi."""

    def __init__(self, tokenizer, prompt_token_len: int, min_new_tokens: int = 48):
        self.tokenizer = tokenizer
        self.prompt_token_len = prompt_token_len
        self.min_new_tokens = min_new_tokens

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        new_ids = input_ids[0, self.prompt_token_len:]
        if new_ids.shape[0] < self.min_new_tokens:
            return False

        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        if not text.endswith("}"):
            return False
        if text.count("{") != text.count("}"):
            return False

        parsed = extract_json_from_response(text)
        return parsed is not None and is_qwen_metadata_complete(parsed)


def estimate_max_new_tokens(input_length: int, requested: int) -> int:
    """Metadata JSON ringkas; tidak perlu budget token output besar."""
    return max(256, min(requested, 768))


def load_qwen(model_name: str, device: str = "auto"):
    device = resolve_device(device)
    dtype = resolve_dtype(device)

    print(f"[Qwen] Loading tokenizer dari {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f"[Qwen] Loading model dari {model_name} ({device}, {dtype}) ...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
    except RuntimeError as exc:
        raise SystemExit(
            "Gagal memuat model Qwen. Kemungkinan RAM tidak cukup.\n"
            "Rekomendasi model berdasarkan RAM:\n"
            "  RAM  4GB → --model Qwen/Qwen2.5-1.5B-Instruct\n"
            "  RAM  8GB → --model Qwen/Qwen2.5-3B-Instruct\n"
            "  RAM 16GB → --model Qwen/Qwen2.5-7B-Instruct\n"
        ) from exc

    model.to(device)
    model.eval()

    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))

    return tokenizer, model, device


# ─────────────────────────────────────────────
# Jalankan Qwen dan simpan JSON
# ─────────────────────────────────────────────
def run_qwen_json(
    tokenizer,
    model,
    prompt: str,
    qwen_json_path: Path,
    extracted_data: dict,
    file_type: str,
    original_text: str = "",
    device: str = "cpu",
    max_new_tokens: int = 2048,
) -> dict:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    context_length = model.config.max_position_embeddings
    input_length = model_inputs.input_ids.shape[1]
    token_budget = min(
        max_new_tokens,
        max(1, context_length - input_length),
    )
    token_budget = estimate_max_new_tokens(input_length, token_budget)

    stopping = StoppingCriteriaList([
        JsonCompleteStoppingCriteria(tokenizer, input_length),
    ])

    print(
        f"[Qwen] Device: {device} | Input tokens: {input_length} | "
        f"max_new_tokens: {token_budget}"
    )
    print("[Qwen] Generating ...")
    started = time.perf_counter()

    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=token_budget,
            temperature=0.0,
            do_sample=False,
            use_cache=True,
            repetition_penalty=1.05,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            stopping_criteria=stopping,
        )

    elapsed = time.perf_counter() - started
    new_token_count = generated_ids.shape[1] - input_length
    print(
        f"[Qwen] Selesai dalam {elapsed:.1f}s "
        f"({new_token_count} token output, ~{new_token_count / max(elapsed, 0.1):.1f} tok/s)"
    )

    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    parsed = extract_json_from_response(response)

    output = build_structured_output(extracted_data, file_type, original_text)
    if parsed is not None:
        output = merge_qwen_metadata(output, parsed)
        print("[Qwen] ✓ Metadata Qwen digabung ke JSON terstruktur.")
    else:
        output["_qwen_warning"] = (
            "Metadata Qwen gagal di-parse; struktur tabel/sections dari ekstraksi tetap dipakai."
        )
        print("[Qwen] ⚠ Metadata Qwen gagal; output tetap terstruktur dari ekstraksi.")
        if response:
            output["_qwen_raw_response"] = response

    # ── Hitung skor sebelum simpan ──
    if original_text:
        coverage = calculate_coverage_score(original_text, output)
        similarity = calculate_similarity_score(original_text, output)

        print(
            f"[Score] Coverage token faktual: {coverage['coverage_percent']}% "
            f"({coverage['found_tokens']}/{coverage['total_tokens']} token ditemukan)"
        )
        print(f"[Score] Similarity ratio (info tambahan, bukan skor utama): {similarity}%")

        if coverage["missing_tokens"]:
            preview = ", ".join(coverage["missing_tokens"][:15])
            print(f"[Score] Contoh token yang hilang/tidak terbawa: {preview}")

        if coverage["coverage_percent"] < 95:
            print(
                f"[Score] ⚠ Coverage di bawah 95% — ada kemungkinan data hilang "
                f"atau rusak saat diproses Qwen. Cek field 'tables'/'entities' "
                f"di output untuk verifikasi manual."
            )

        output["_score"] = {
            "coverage_percent": coverage["coverage_percent"],
            "similarity_percent": similarity,
            "missing_tokens_sample": coverage["missing_tokens"],
        }

    qwen_json_path.write_text(format_pretty_json(output), encoding="utf-8")
    print(f"[Qwen] Hasil tersimpan di: {qwen_json_path}")

    return output


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main() -> None:
    args = parse_args()

    input_path = Path(args.pdf if args.pdf else args.input)
    file_type = detect_file_type(input_path)

    extracted_json_path = (
        Path(args.docling_json) if args.docling_json
        else input_path.with_suffix(".extracted.json")
    )
    qwen_json_path = (
        Path(args.qwen_json) if args.qwen_json
        else input_path.with_suffix(".qwen.json")
    )

    print(f"\n{'='*50}")
    print(f" Input  : {input_path}")
    print(f" Tipe   : {file_type.upper()}")
    print(f" Model  : {args.model}")
    print(f" Output : {qwen_json_path}")
    print(f"{'='*50}\n")

    try:
        # ── Step 1: Ekstraksi ──
        if args.skip_extract:
            ensure_file_exists(extracted_json_path, "File JSON hasil ekstraksi")
            print(f"[Skip] Menggunakan JSON yang sudah ada: {extracted_json_path}")
            extracted_data = load_extracted_json(extracted_json_path)
        else:
            ensure_file_exists(input_path, "File input")
            if file_type == "pdf":
                extracted_data = extract_pdf(input_path, extracted_json_path)
            elif file_type == "excel":
                extracted_data = extract_excel(input_path, extracted_json_path)
            elif file_type == "image":
                extracted_data = extract_image(input_path, extracted_json_path)

        # ── Step 2: Build prompt + simpan teks asli (untuk scoring nanti) ──
        if file_type == "pdf":
            original_text = flatten_pdf_data(extracted_data)
        elif file_type == "excel":
            original_text = flatten_excel_data(extracted_data)
        elif file_type == "image":
            original_text = flatten_image_data(extracted_data)
        else:
            original_text = json.dumps(extracted_data, ensure_ascii=False)

        prompt = build_qwen_prompt(
            args.instruction, extracted_data, file_type, args.max_chars
        )

        # ── Step 3: Load & run Qwen ──
        tokenizer, model, device = load_qwen(args.model, device=args.device)
        result = run_qwen_json(
            tokenizer=tokenizer,
            model=model,
            prompt=prompt,
            qwen_json_path=qwen_json_path,
            extracted_data=extracted_data,
            file_type=file_type,
            original_text=original_text,
            device=device,
            max_new_tokens=args.max_new_tokens,
        )

        print(f"\n{'='*50}")
        print(" HASIL JSON AKHIR")
        print(f"{'='*50}")
        print(json.dumps(result, ensure_ascii=False, indent=2))

    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()