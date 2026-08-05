import os
import json
import time
import shutil
import zipfile
import pdfplumber
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# --- Gemini Setup ---
try:
    API_KEY = "Enter_Your_API"   # <-- Replace with your valid API key
    client = genai.Client(api_key=API_KEY.strip())
except Exception:
    print("⚠️ WARNING: 'GEMINI_API_KEY' not properly initialized.")

class ExtractedInfo(BaseModel):
    extracted_degree: str = Field(description="Summary of fit (e.g., 'Meets all key requirements')")
    extracted_qualification: str = Field(description="List of requirements that were met")
    extracted_experience: float = Field(description="Overall certainty score (0-100)")
    certainty_score: int = Field(description="Same as extracted_experience, as int (0-100)", ge=0, le=100)
    reason: str = Field(description="Short justification (2‑3 words)")

def pdf_text(path):
    txt = ""
    try:
        with pdfplumber.open(path) as pdf:
            for p in pdf.pages:
                t = p.extract_text(layout=True)
                if t:
                    txt += t + "\n"
    except Exception as e:
        print(f"File read error on {os.path.basename(path)}: {e}")
    return txt

def analyze_cv_with_llm(resume_text, requirements):
    if not requirements:
        return {"decision": "Rejected", "reason": "No requirements.", "confidence": 0}

    req_list = "\n".join([f"- {r}" for r in requirements])
    # Clean, concise prompt – asks for overall certainty
    prompt = f"""
Requirements:
{req_list}

Resume:
{resume_text}

Evaluate how confidently the candidate meets ALL requirements.
 Consider: accept higher degrees, close fields (CS≈SE). 
 Exception: specific professional degrees (MBBS, MD) must match exactly. 
Score 0‑100 confidence that candidate meets ALL requirements.
Also summarise what the CV has (degree, field, experience, key skills) and what it misses.
Return JSON: certainty_score (int), reason (string).
"""
    max_retries = 5
    delay = 15
    for attempt in range(max_retries):
        try:
            time.sleep(6)
            response = client.models.generate_content(
                model='gemini-3.1-flash-lite',
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ExtractedInfo,
                    temperature=0.0
                ),
            )
            result = json.loads(response.text)
            confidence = result.get("certainty_score", 0)
            decision = "Accepted" if confidence >= 80 else "Manual Review" if confidence >= 50 else "Rejected"
            reason = result.get("reason", "No summary provided.")
            return {"decision": decision, "reason": reason, "confidence": confidence}
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg.upper():
                print(f"\n⚠️ Rate limit. Wait {delay}s (Attempt {attempt+1}/{max_retries})...")
                time.sleep(delay)
                delay *= 2
            else:
                return {"decision": "Rejected", "reason": f"Error: {error_msg}", "confidence": 0}
    return {"decision": "Rejected", "reason": "Exceeded retries", "confidence": 0}

# ---------- process_cvs_stream (unchanged) ----------
def process_cvs_stream(cvs_root, requirements):
    accepted_dir = os.path.join(cvs_root, "accepted")
    manual_dir = os.path.join(cvs_root, "manual")
    rejected_dir = os.path.join(cvs_root, "rejected")
    os.makedirs(accepted_dir, exist_ok=True)
    os.makedirs(manual_dir, exist_ok=True)
    os.makedirs(rejected_dir, exist_ok=True)

    candidate_files = []
    for root, dirs, files_list in os.walk(cvs_root):
        for f in files_list:
            if f.lower().endswith(".pdf"):
                if "accepted" in root or "manual" in root or "rejected" in root:
                    continue
                candidate_files.append((os.path.join(root, f), f))

    total = len(candidate_files)
    success_count = 0
    manual_count = 0
    fail_count = 0

    for idx, (path, filename) in enumerate(candidate_files):
        if idx > 0 and idx % 5 == 0:
            time.sleep(30)

        try:
            text = pdf_text(path)
            if not text.strip():
                dest = rejected_dir
                fail_count += 1
                decision = "Rejected"
                reason = "Empty file."
                confidence = 0
            else:
                result = analyze_cv_with_llm(text, requirements)
                decision = result.get("decision", "Rejected")
                reason = result.get("reason", "Unknown")
                confidence = result.get("confidence", 0)

                if confidence >= 80:
                    decision = "Accepted"
                    dest = accepted_dir
                    success_count += 1
                elif confidence >= 50:
                    decision = "Manual Review"
                    dest = manual_dir
                    manual_count += 1
                else:
                    decision = "Rejected"
                    dest = rejected_dir
                    fail_count += 1

            shutil.copy(path, os.path.join(dest, filename))
            yield {
                "type": "result",
                "filename": filename,
                "decision": decision,
                "reason": reason,
                "confidence": confidence,
                "processed": idx + 1,
                "total": total,
                "accepted": success_count,
                "manual": manual_count,
                "rejected": fail_count
            }

        except Exception as e:
            shutil.copy(path, os.path.join(rejected_dir, filename))
            fail_count += 1
            yield {
                "type": "result",
                "filename": filename,
                "decision": "Rejected",
                "reason": f"Pipeline error: {str(e)}",
                "confidence": 0,
                "processed": idx + 1,
                "total": total,
                "accepted": success_count,
                "manual": manual_count,
                "rejected": fail_count
            }

    yield {
        "type": "done",
        "total": total,
        "accepted": success_count,
        "manual": manual_count,
        "rejected": fail_count
    } 