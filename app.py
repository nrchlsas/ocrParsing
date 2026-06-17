from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pathlib import Path
import shutil
import tempfile

from pipeline import (
    detect_file_type,
    extract_pdf,
    extract_excel,
    extract_image,
    flatten_pdf_data,
    flatten_excel_data,
    flatten_image_data,
    build_qwen_prompt,
    load_qwen,
    run_qwen_json,
    DEFAULT_MODEL,
    DEFAULT_INSTRUCTION,
)

app = FastAPI(
    title="Document Extraction API",
    version="1.0.0",
)

# -------------------------------------------------
# Global model (load sekali saat startup)
# -------------------------------------------------

tokenizer = None
model = None
device = None


@app.on_event("startup")
async def startup():

    global tokenizer, model, device

    print("=" * 60)
    print("Loading Qwen model...")
    print("=" * 60)

    tokenizer, model, device = load_qwen(DEFAULT_MODEL)

    print("=" * 60)
    print("Qwen model loaded successfully")
    print("=" * 60)


@app.get("/")
def root():
    return {
        "status": "OK",
        "message": "Document Extraction API Running"
    }


@app.post("/extract")
async def extract_document(file: UploadFile = File(...)):

    with tempfile.TemporaryDirectory() as tmpdir:

        input_path = Path(tmpdir) / file.filename

        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        extracted_json = input_path.with_suffix(".extracted.json")
        qwen_json = input_path.with_suffix(".qwen.json")

        try:

            file_type = detect_file_type(input_path)

            # ---------------------------------
            # Extract
            # ---------------------------------

            if file_type == "pdf":

                extracted_data = extract_pdf(
                    input_path,
                    extracted_json,
                )

                original_text = flatten_pdf_data(
                    extracted_data
                )

            elif file_type == "excel":

                extracted_data = extract_excel(
                    input_path,
                    extracted_json,
                )

                original_text = flatten_excel_data(
                    extracted_data
                )

            elif file_type == "image":

                extracted_data = extract_image(
                    input_path,
                    extracted_json,
                )

                original_text = flatten_image_data(
                    extracted_data
                )

            else:

                raise HTTPException(
                    status_code=400,
                    detail="Format file tidak didukung",
                )

            # ---------------------------------
            # Build Prompt
            # ---------------------------------

            prompt = build_qwen_prompt(
                instruction=DEFAULT_INSTRUCTION,
                extracted_data=extracted_data,
                file_type=file_type,
                max_chars=12000,
            )

            # ---------------------------------
            # Run Qwen
            # (tanpa load ulang model)
            # ---------------------------------

            result = run_qwen_json(
                tokenizer=tokenizer,
                model=model,
                prompt=prompt,
                qwen_json_path=qwen_json,
                extracted_data=extracted_data,
                file_type=file_type,
                original_text=original_text,
                device=device,
            )

            return result

        except Exception as e:

            raise HTTPException(
                status_code=500,
                detail=str(e),
            )