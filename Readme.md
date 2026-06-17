# Document Extraction API

API untuk ekstraksi dokumen **PDF, Excel, CSV, dan Gambar** menjadi **JSON terstruktur** menggunakan kombinasi ekstraksi data dan model **Qwen**.

## Fitur

* Mendukung file:

  * PDF
  * Excel (`.xlsx`, `.xls`)
  * CSV
  * Gambar (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tiff`)
* Ekstraksi tabel dan teks dari PDF menggunakan `pdfplumber`
* Ekstraksi spreadsheet menggunakan `openpyxl`
* OCR gambar menggunakan `pytesseract`
* Analisis metadata dokumen menggunakan model **Qwen**
* Output berupa JSON terstruktur
* Menghitung skor coverage dan similarity hasil ekstraksi

---

# Struktur Project

```text
.
├── app.py
├── pipeline.py
├── run.sh
├── requirements.txt
└── README.md
```

---

# Instalasi

## 1. Clone Repository

```bash
git clone <repository-url>

cd Kemenkeu
```

---

## 2. Buat Virtual Environment

```bash
python3 -m venv venv
```

Mac/Linux

```bash
source venv/bin/activate
```

Windows

```cmd
venv\Scripts\activate
```

---

## 3. Install Dependency

```bash
pip install -r requirements.txt
```

---

## 4. Install Tesseract (Opsional untuk OCR)

### macOS

```bash
brew install tesseract
```

### Ubuntu

```bash
sudo apt install tesseract-ocr
```

---

# Menjalankan API

```bash
./run.sh
```

atau

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

---

# Endpoint

## GET /

Health Check

### Request

```http
GET /
```

### Response

```json
{
    "status": "OK",
    "message": "Document Extraction API Running"
}
```

---

## POST /extract

Melakukan ekstraksi dokumen menjadi JSON terstruktur.

### Request

```
POST /extract
Content-Type: multipart/form-data
```

Parameter:

| Nama | Tipe       | Keterangan               |
| ---- | ---------- | ------------------------ |
| file | UploadFile | File PDF/Excel/CSV/Image |

---

## Contoh menggunakan curl

```bash
curl -X POST \
-F "file=@sample.pdf" \
http://localhost:8000/extract
```

---

## Contoh menggunakan Python

```python
import requests

url = "http://localhost:8000/extract"

files = {
    "file": open("sample.pdf","rb")
}

response = requests.post(url, files=files)

print(response.json())
```

---

# Response

API akan mengembalikan JSON hasil ekstraksi dan analisis Qwen.

Contoh:

```json
{
  "document_type": "pdf_document",
  "document_category": "Financial",
  "language": "ID",
  "title": "Cost Sheet",
  "summary": "Dokumen berisi rincian biaya proyek.",
  "metadata": {
    "file": "CostSheet.pdf",
    "page_count": 2
  },
  "entities": [
    {
      "entity_name": "Project Number",
      "value": "OGY/2026/PERMATA"
    }
  ],
  "tables": [],
  "sections": [],
  "key_values": {},
  "content_lines": [],
  "_score": {
    "coverage_percent": 100.0,
    "similarity_percent": 94.85,
    "missing_tokens_sample": []
  }
}
```

---

# Supported File Types

| Format | Status |
| ------ | ------ |
| PDF    | ✅      |
| XLSX   | ✅      |
| XLS    | ✅      |
| CSV    | ✅      |
| PNG    | ✅      |
| JPG    | ✅      |
| JPEG   | ✅      |
| WEBP   | ✅      |
| BMP    | ✅      |
| TIFF   | ✅      |

---

# Teknologi

* FastAPI
* Transformers
* Qwen
* PyTorch
* pdfplumber
* openpyxl
* Pillow
* pytesseract

---

# Cara Kerja

```text
Upload File
      │
      ▼
Deteksi Tipe File
      │
      ▼
Ekstraksi Konten
(PDF / Excel / Image)
      │
      ▼
Build Prompt
      │
      ▼
Qwen Model
      │
      ▼
Merge Metadata
      │
      ▼
Hitung Coverage Score
      │
      ▼
Return JSON Response
```

---

# Catatan

* Model Qwen hanya dimuat sekali saat aplikasi startup untuk meningkatkan performa.
* Response API langsung berupa JSON dan tidak mengembalikan path file.
* Seluruh proses berjalan secara lokal tanpa ketergantungan layanan eksternal apabila model sudah tersedia di mesin.
