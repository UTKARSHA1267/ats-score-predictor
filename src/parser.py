# src/parser.py

import pdfplumber
import json
import re
import os
import io
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        print(f"✅ Extracted {len(text)} characters from PDF")
    except Exception as e:
        print(f"❌ PDF extraction error: {e}")
        return ""
    return text.strip()

def extract_text_from_bytes(pdf_bytes):
    text = ""
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        print(f"✅ Extracted {len(text)} characters from PDF bytes")
    except Exception as e:
        print(f"❌ PDF bytes extraction error: {e}")
        return ""
    return text.strip()

def get_empty_resume():
    return {
        'skills':           [],
        'positions':        [],
        'degree_names':     [],
        'career_objective': '',
        'start_dates':      [],
        'end_dates':        []
    }

def get_empty_jd():
    return {
        'job_position_name':        '',
        'skills_required':          [],
        'educationaL_requirements': '',
        'experiencere_requirement': ''
    }

def parse_resume_with_llm(resume_text):
    prompt = f"""You are a resume parser. Extract information from the resume below.
Return ONLY a valid JSON object. No explanation. No markdown. No code blocks.
Just raw JSON.

Extract these exact fields:
- skills: list of ALL technical skills including:
  * Skills explicitly listed in SKILLS section
  * Technologies mentioned in project descriptions
  * Programming languages, frameworks, tools, hardware
  * Any technical keywords like model names, platforms, sensors
- positions: list of job titles, internship titles, or project names
- degree_names: list of degrees
- career_objective: brief summary of candidate profile
- start_dates: list of start years as strings
- end_dates: list of end years as strings or "Present"

IMPORTANT: Extract skills from BOTH the skills section AND project descriptions.
Do not miss any technical tool, language, library, hardware, or platform mentioned.

Resume text:
{resume_text}

Return only JSON like this:
{{"skills": ["Python", "SQL"], "positions": ["Data Scientist"], "degree_names": ["B.Tech CS"], "career_objective": "...", "start_dates": ["2021"], "end_dates": ["Present"]}}"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise resume parser. Always return valid JSON only. Never add explanation or markdown."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=1000,
            temperature=0.1
        )
        raw = response.choices[0].message.content.strip()
        raw = re.sub(r'```json', '', raw)
        raw = re.sub(r'```', '', raw)
        raw = raw.strip()
        parsed = json.loads(raw)
        parsed.setdefault('skills', [])
        parsed.setdefault('positions', [])
        parsed.setdefault('degree_names', [])
        parsed.setdefault('career_objective', '')
        parsed.setdefault('start_dates', [])
        parsed.setdefault('end_dates', [])
        return parsed

    except json.JSONDecodeError as e:
        print(f"❌ JSON parse error: {e}")
        return get_empty_resume()
    except Exception as e:
        print(f"❌ LLM error: {e}")
        return get_empty_resume()

def parse_jd_with_llm(jd_text):
    prompt = f"""You are a job description parser. Extract information from the JD below.
Return ONLY a valid JSON object. No explanation. No markdown. No code blocks.

Extract these exact fields:
- job_position_name: the job title as a string
- skills_required: list of all required technical skills
- educationaL_requirements: education requirement as a string
- experiencere_requirement: experience requirement as a string

Job Description:
{jd_text}

Return only JSON like this:
{{"job_position_name": "ML Engineer", "skills_required": ["Python", "TensorFlow"], "educationaL_requirements": "Bachelor in CS", "experiencere_requirement": "0 to 2 years"}}"""

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise JD parser. Always return valid JSON only."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=500,
            temperature=0.1
        )
        raw = response.choices[0].message.content.strip()
        raw = re.sub(r'```json', '', raw)
        raw = re.sub(r'```', '', raw)
        raw = raw.strip()
        parsed = json.loads(raw)
        parsed.setdefault('job_position_name', '')
        parsed.setdefault('skills_required', [])
        parsed.setdefault('educationaL_requirements', '')
        parsed.setdefault('experiencere_requirement', '')
        return parsed

    except Exception as e:
        print(f"❌ JD parse error: {e}")
        return get_empty_jd()

def parse_resume(pdf_path=None, pdf_bytes=None, resume_text=None):
    if pdf_path:
        print("📄 Extracting text from PDF file...")
        raw_text = extract_text_from_pdf(pdf_path)
    elif pdf_bytes:
        print("📄 Extracting text from PDF bytes...")
        raw_text = extract_text_from_bytes(pdf_bytes)
    elif resume_text:
        print("📄 Using provided text...")
        raw_text = resume_text.strip()
    else:
        print("❌ No input provided")
        return get_empty_resume()

    if not raw_text:
        print("❌ Could not extract text")
        return get_empty_resume()

    print("🤖 Parsing resume with LLM...")
    parsed = parse_resume_with_llm(raw_text)
    print(f"✅ Parsed: {len(parsed['skills'])} skills, {len(parsed['positions'])} positions")
    return parsed

def parse_jd(jd_text):
    if not jd_text or not jd_text.strip():
        print("❌ No JD text provided")
        return get_empty_jd()
    print("🤖 Parsing JD with LLM...")
    parsed = parse_jd_with_llm(jd_text)
    print(f"✅ Parsed JD: {parsed['job_position_name']}")
    return parsed