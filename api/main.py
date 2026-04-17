# api/main.py

from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import sys
import os

sys.path.insert(0, '.')

from src.parser import parse_resume, parse_jd
from src.pipeline import load_pipeline, run_complete_pipeline

# ── Initialize app ────────────────────────────────────────────────────
app = FastAPI(
    title="ATS Score Predictor API",
    description="Predicts ATS score and gives verified improvement suggestions",
    version="1.0.0"
)

# Allow Streamlit to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load pipeline once at startup ─────────────────────────────────────
print("Loading ATS pipeline...")
pipeline = load_pipeline()
print("✅ Pipeline ready")

# ── Health check endpoint ─────────────────────────────────────────────
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "ATS API is running"
    }

# ── Main analyze endpoint (PDF + JD) ─────────────────────────────────
@app.post("/analyze")
async def analyze_resume(
    jd_text:     str            = Form(...),
    resume_file: Optional[UploadFile] = File(default=None),
    resume_text: Optional[str]  = Form(default=None)
):
    """
    Analyzes resume against job description.
    Accepts PDF upload or plain text resume + JD text.
    """
    # Step 1: Parse resume
    if resume_file and resume_file.filename:
        print(f"📄 Processing uploaded PDF: {resume_file.filename}")
        pdf_bytes     = await resume_file.read()
        parsed_resume = parse_resume(pdf_bytes=pdf_bytes)
    elif resume_text:
        print("📄 Processing text resume")
        parsed_resume = parse_resume(resume_text=resume_text)
    else:
        return {"error": "Please provide either a PDF file or resume text"}

    # Step 2: Parse JD
    parsed_jd = parse_jd(jd_text)

    # Step 3: Run pipeline
    print("🔄 Running ATS pipeline...")
    result = run_complete_pipeline(parsed_resume, parsed_jd, pipeline)

    print(f"✅ Done — ATS Score: {result['ats_score']}/100")
    return result


# ── Text only endpoint (simpler for testing) ──────────────────────────
class TextRequest(BaseModel):
    resume_text: str
    jd_text:     str

@app.post("/analyze/text")
def analyze_text(request: TextRequest):
    """
    Simpler endpoint — accepts plain text for both resume and JD.
    Good for testing without PDF upload.
    """
    parsed_resume = parse_resume(resume_text=request.resume_text)
    parsed_jd     = parse_jd(request.jd_text)
    result        = run_complete_pipeline(parsed_resume, parsed_jd, pipeline)
    return result