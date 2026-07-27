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
    API_KEY = "YOUR_ACTUAL_API_KEY_HERE"   # <-- Replace with your valid API key
    client = genai.Client(api_key=API_KEY.strip())
except Exception:
    print("⚠️ WARNING: 'GEMINI_API_KEY' not properly initialized.")

# ------------------- ULTRA-COMPACT PROMPT WITH SHORT REASON -------------------
def generate_criteria_prompt(degree_level, qualification, experience_years):
    return f"""
HR evaluator. Extract from resume: degree (extracted_degree), field (extracted_qualification), total experience years (extracted_experience, float). 
Criteria: degree={degree_level}, qual={qualification}, exp={experience_years}yrs.
Certainty (0-100) that candidate meets all three. Guidelines: accept higher degrees; accept close fields, reject unrelated; overlapping jobs count once. 
Return JSON: extracted_degree, extracted_qualification, extracted_experience, certainty_score(int 0-100), reason(short 2-3 word justification).
"""
# ---------------------------------------------------

class ExtractedInfo(BaseModel):
    extracted_degree: str = Field(description="The degree level found in the resume.")
    extracted_qualification: str = Field(description="The field of study found in the resume.")
    extracted_experience: float = Field(description="Total years of experience calculated.")
    certainty_score: int = Field(description="Certainty score 0-100.", ge=0, le=100)
    reason: str = Field(description="Brief justification of the extraction and scoring.")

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

def analyze_cv_with_llm(resume_text, degree, qual, exp_years):
    prompt = generate_criteria_prompt(degree, qual, exp_years)
    full_prompt = f"""
    {prompt}
    
    **RESUME TEXT**:
    {resume_text}
    """
    max_retries = 5
    delay = 15
    for attempt in range(max_retries):
        try:
            time.sleep(6)
            response = client.models.generate_content(
                model='gemini-3.1-flash-lite',
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ExtractedInfo,
                    temperature=0.0
                ),
            )
            result = json.loads(response.text)
            certainty = result.get("certainty_score", 0)
            if certainty >= 80:
                decision = "Accepted"
            elif certainty >= 50:
                decision = "Manual Review"
            else:
                decision = "Rejected"
            reason = result.get("reason", "")
            extracted_degree = result.get("extracted_degree", "Unknown")
            extracted_qual = result.get("extracted_qualification", "Unknown")
            extracted_exp = result.get("extracted_experience", 0)
            full_reason = f"Extracted: Degree='{extracted_degree}', Field='{extracted_qual}', Exp={extracted_exp:.1f}yrs. {reason}"
            return {
                "decision": decision,
                "reason": full_reason,
                "confidence": certainty
            }
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg.upper():
                print(f"\n⚠️ Rate limit hit. Waiting {delay} seconds (Attempt {attempt+1}/{max_retries})...")
                time.sleep(delay)
                delay *= 2
            else:
                return {"decision": "Rejected", "reason": f"Pipeline execution failure: {error_msg}", "confidence": 0}
    return {"decision": "Rejected", "reason": "Pipeline failed: Exceeded maximum retries due to rate limits.", "confidence": 0}

# ----- Process functions (unchanged) -----
def process_cvs_stream(cvs_root, degree_level, qualification, experience_years):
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
                reason = "Empty file structure."
                confidence = 0
            else:
                result = analyze_cv_with_llm(text, degree_level, qualification, experience_years)
                decision = result.get("decision", "Rejected")
                reason = result.get("reason", "Unknown evaluation matrix flag.")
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

def process_cvs(cvs_root, degree_level, qualification, experience_years):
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
    file_results = []

    for idx, (path, filename) in enumerate(candidate_files):
        if idx > 0 and idx % 5 == 0:
            print(f"\n⏳ [COOL-OFF] Processed {idx}/{total}. Sleeping 30s...")
            time.sleep(30)

        try:
            text = pdf_text(path)
            if not text.strip():
                shutil.copy(path, os.path.join(rejected_dir, filename))
                fail_count += 1
                file_results.append({
                    "filename": filename,
                    "decision": "Rejected",
                    "reason": "Empty file structure.",
                    "confidence": 0
                })
                continue

            result = analyze_cv_with_llm(text, degree_level, qualification, experience_years)
            decision = result.get("decision", "Rejected")
            reason = result.get("reason", "Unknown evaluation matrix flag.")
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
            file_results.append({
                "filename": filename,
                "decision": decision,
                "reason": reason,
                "confidence": confidence
            })

        except Exception as e:
            shutil.copy(path, os.path.join(rejected_dir, filename))
            fail_count += 1
            file_results.append({
                "filename": filename,
                "decision": "Rejected",
                "reason": f"Pipeline error: {str(e)}",
                "confidence": 0
            })

    summary = {
        "total_processed": total,
        "accepted": success_count,
        "manual": manual_count,
        "rejected": fail_count,
        "file_results": file_results
    }
    return summary

def main(degree_level, qualification, experience_years):
    if not os.path.exists("cvs"):
        print("\033[91m[ERROR]\033[0m Base directory 'cvs' not found.")
        return
    summary = process_cvs("cvs", degree_level, qualification, experience_years)
    print("\n" + "="*70)
    print("📊 BATCH ROUTING ASSESSMENT SUMMARY")
    print("="*70)
    print(f"  ▪ Total Applications Scanned : {summary['total_processed']}")
    print(f"  ▪ Profiles Routed to \033[92mACCEPTED\033[0m    : {summary['accepted']}")
    print(f"  ▪ Profiles Routed to \033[93mMANUAL REVIEW\033[0m : {summary['manual']}")
    print(f"  ▪ Profiles Routed to \033[91mREJECTED\033[0m    : {summary['rejected']}")
    print("="*70 + "\n")

if __name__ == "__main__":
    for folder in ["accepted", "manual", "rejected"]:
        if os.path.exists(folder):
            shutil.rmtree(folder)
    if os.path.exists("cvs"):
        shutil.rmtree("cvs")
    os.makedirs("cvs")

    zip_found = False
    for file in os.listdir('.'):
        if file.lower().endswith('.zip'):
            print(f"📦 Found archive: {file}. Extracting to 'cvs'...")
            with zipfile.ZipFile(file, 'r') as zip_ref:
                zip_ref.extractall("cvs")
            zip_found = True
            break
    if not zip_found:
        print("❌ No ZIP file found in the project folder. Please place it in the same directory as this script.")
        exit()

    print("\n=== RECRUITER SETUP: ENTER HIRING CRITERIA ===")
    degree_input = input("1. Enter required level of degree (or 'any'): ").strip()
    qualification_input = input("2. Enter required qualification/major (or 'any'): ").strip()
    while True:
        try:
            experience_input = int(input("3. Enter target experience years (e.g., 2, 5, 8): ").strip())
            break
        except ValueError:
            print("❌ Invalid input. Please enter a whole number.")
    main(degree_input, qualification_input, experience_input)