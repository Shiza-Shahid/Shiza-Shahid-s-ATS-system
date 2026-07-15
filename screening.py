import os
import json
import time
import shutil
import zipfile
import pdfplumber
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from datetime import datetime
import re

# ==========================================
# 1. SETUP AND CONFIGURATION
# ==========================================
try:
    API_KEY = os.environ.get("GEMINI_API_KEY")   # read from environment variable
    client = genai.Client(api_key=API_KEY.strip())
except Exception:
    print("⚠️ WARNING: 'GEMINI_API_KEY' not properly initialized.")

# ==========================================
# 2. DYNAMIC PROMPT GENERATION
# ==========================================
def generate_criteria_prompt(degree_level, qualification, experience_years):
    return f"""
ROLE PROFILE: Candidate Evaluation

[HIRING CRITERIA VARIABLES]
- Required Level of Degree: {degree_level}
- Required Qualification/Major: {qualification}
- Target Experience: {experience_years} years

[STRICT SEMANTIC MATCHING RULES]
1. DEGREE LEVEL: The candidate must possess the exact degree level or a higher academic tier. If the degree is not at least the required level, Reject.
2. QUALIFICATION (STRICT SEMANTIC MATCH):
   - You must evaluate the candidate's field of study strictly against the required qualification: "{qualification}".
   - A match is "Accepted" ONLY if the candidate's degree is semantically identical or a direct specialization of the required qualification.
   - REJECT if the degree is in a DIFFERENT field, even if it is "related" or "adjacent" (e.g., if "{qualification}" is required, do not accept degrees from unrelated fields like 'Medicine', 'Agriculture', or 'Arts' just because they are engineering-based).
   - If there is any doubt or lack of a clear, direct academic link, classify as "Rejected".

3. EXPERIENCE CALCULATION:
   - Calculate total years from the timeline.
   - Treat overlapping job dates as a single unified timeline.
   - If the calculated years < {experience_years}, decision is "Rejected".

[DECISION RULE]
- Decision is "Accepted" ONLY if all three criteria (Level, Qualification, Experience) are met.
- You are an automated system; do not try to be "helpful" by accepting near-matches. Stick to strict academic and professional standards.
"""

class ClassificationResult(BaseModel):
    decision: str = Field(description="Must be exactly 'Accepted' or 'Rejected'")
    reason: str = Field(description="A single-sentence justification detailing the degree, qualification, and calculated years of experience compared to the criteria.")

# ==========================================
# 3. QUICK RULE-BASED FILTERS
# ==========================================
def quick_degree_check(text, required_level, required_field):
    """
    Returns (pass_bool, extracted_degree_keyword, fail_reason)
    fail_reason is 'level', 'field', or None if passed.
    """
    if required_level.lower() == "any":
        return True, "Any", None
    text_lower = text.lower()
    level_map = {
        "bachelor's": ["bachelor", "bsc", "bs", "ba", "b.a.", "baccalaureate"],
        "master's": ["master", "msc", "ms", "ma", "m.a.", "mba", "m.sc."],
        "phd": ["phd", "doctor", "d.phil", "dphil", "doctoral"]
    }
    req = required_level.lower()
    if req == "bachelor's":
        acceptable = level_map["bachelor's"] + level_map["master's"] + level_map["phd"]
    elif req == "master's":
        acceptable = level_map["master's"] + level_map["phd"]
    elif req == "phd":
        acceptable = level_map["phd"]
    else:
        acceptable = []
    level_ok = False
    extracted = None
    for term in acceptable:
        if term in text_lower:
            level_ok = True
            extracted = term
            break
    if not level_ok:
        return False, extracted, "level"
    # ---- Field check with word overlap ----
    if required_field and required_field.lower() != "any":
        req_words = set(required_field.lower().split())
        text_words = set(text.lower().split())
        overlap = len(req_words.intersection(text_words))
        if overlap / len(req_words) < 0.5:
            return False, extracted, "field"
    return True, extracted, None

def quick_experience_check(text, min_experience):
    """
    Returns (pass_bool, extracted_years) where extracted_years is the maximum
    number of years found (float) or None.
    """
    if min_experience == 0:
        return True, None

    text_lower = text.lower()
    years_found = []

    # ---- 1. Explicit year numbers ----
    explicit_patterns = [
        r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)?',
        r'experience\s*:\s*(\d+)\+?\s*(?:years?|yrs?)?',
        r'(\d+)\s*(?:years?|yrs?)\s*experience',
        r'\b(\d+)\+?\s*(?:year|yr)s?\b',
        r'(?:over|more than|approximately|around|nearly)\s+(\d+)\s+years'
    ]
    for pattern in explicit_patterns:
        matches = re.findall(pattern, text_lower)
        if matches:
            years_found.extend(float(m) for m in matches)

    # ---- 2. Date ranges ----
    def parse_month_abbr(abbr):
        months = {
            'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
            'jul': 7, 'aug': 8, 'sep': 9, 'sept': 9, 'oct': 10, 'nov': 11, 'dec': 12
        }
        return months.get(abbr[:3].lower())

    date_range_patterns = [
        r'(\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*)\s+(\d{4})\s*[-–to]+\s*(\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*)\s+(\d{4})',
        r'(\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\s+to\s+(Current|Present))',
        r'\b(\d{4})\s*[-–]\s*(\d{4}|Current|Present)\b'
    ]

    for pattern in date_range_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            try:
                if len(match) == 4:
                    sm, sy, em, ey = match
                    sm = parse_month_abbr(sm); em = parse_month_abbr(em)
                    sy, ey = int(sy), int(ey)
                    if sm and em:
                        months_diff = (ey - sy)*12 + (em - sm)
                        if months_diff > 0: years_found.append(months_diff/12.0)
                elif len(match) == 3:
                    full, _, _ = match
                    y = re.search(r'\b(\d{4})\b', full)
                    if y:
                        sy = int(y.group(1))
                        ey = datetime.now().year
                        m = re.search(r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\b', full, re.I)
                        if m:
                            mn = parse_month_abbr(m.group(1)[:3])
                            if mn:
                                months_diff = (ey - sy)*12 + (12 - mn)
                                if months_diff > 0: years_found.append(months_diff/12.0)
                elif len(match) == 2:
                    s, e = match
                    sy = int(s)
                    ey = datetime.now().year if e.lower() in ('current','present') else int(e)
                    if ey > sy: years_found.append(ey - sy)
            except:
                continue

    if years_found:
        max_years = max(years_found)
        return max_years >= min_experience, max_years
    else:
        return False, None

# ==========================================
# 4. PDF EXTRACTION & LLM
# ==========================================
def pdf_text(path):
    """Extracts raw text from a PDF file."""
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
    """Sends the resume text along with dynamic criteria to the model, handling rate limits with exponential backoff."""
    dynamic_criteria = generate_criteria_prompt(degree, qual, exp_years)
    
    prompt = f"""
    You are an expert HR automated applicant routing system.
    Analyze the following resume text based strictly on the dynamic criteria provided.
    
    [DYNAMIC CRITERIA]
    {dynamic_criteria}
    
    [RESUME TEXT]
    {resume_text}
    """
    
    max_retries = 5
    delay = 15
    
    for attempt in range(max_retries):
        try:
            time.sleep(6) 
            response = client.models.generate_content(
                model='gemini-3.1-flash-lite',  # <--- Change this line
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ClassificationResult,
                    temperature=0.0 
                ),
            )
            return json.loads(response.text)
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg.upper():
                print(f"\n⚠️ Rate limit hit. Waiting {delay} seconds before retrying (Attempt {attempt + 1}/{max_retries})...")
                time.sleep(delay)
                delay *= 2
            else:
                return {"decision": "Rejected", "reason": f"Pipeline execution failure: {error_msg}"}
                
    return {"decision": "Rejected", "reason": "Pipeline failed: Exceeded maximum retries due to rate limits."}

# ==========================================
# 5. MAIN WORKFLOW
# ==========================================
def main(degree_level, qualification, experience_years):
    os.makedirs("accepted", exist_ok=True)
    os.makedirs("rejected", exist_ok=True)

    if not os.path.exists("cvs"):
        print("\033[91m[ERROR]\033[0m Base directory 'cvs' not found.")
        return

    print("\n" + "="*70)
    print("🚀 INITIALIZING ENTERPRISE TALENT ROUTING PIPELINE")
    print(f"   Using Recruiter-Defined Criteria:")
    print(f"   • Degree Level Required: {degree_level}")
    print(f"   • Qualification/Major  : {qualification}")
    print(f"   • Experience Required  : {experience_years} Years")
    print("="*70 + "\n")
    
    candidate_files = []
    for root, dirs, files_list in os.walk("cvs"):
        for f in files_list:
            if f.lower().endswith(".pdf"):
                candidate_files.append((os.path.join(root, f), f))
                
    total_files = len(candidate_files)
    success_count = 0
    fail_count = 0
    rule_reject_count = 0
    llm_reject_count = 0
    
    for idx, (path, filename) in enumerate(candidate_files):
        if idx > 0 and idx % 5 == 0:
            print(f"\n⏳ [COOL-OFF] Processed {idx}/{total_files} files. Sleeping for 30 seconds...")
            time.sleep(30)
            print("🟢 Resuming...\n")

        try:
            text = pdf_text(path)
            
            if not text.strip():
                print(f"📦 \033[93m[SKIPPED]\033[0m {filename:<50} | Empty file structure.")
                shutil.copy(path, os.path.join("rejected", filename))
                fail_count += 1
                continue
            
            # ---- Quick rule-based checks ----
            degree_ok, ext_degree, fail_reason = quick_degree_check(text, degree_level, qualification)
            exp_ok, ext_years = quick_experience_check(text, experience_years)

            if not degree_ok:
                if fail_reason == "level":
                    reason = f"Degree level insufficient (quick check). Required: {degree_level}"
                elif fail_reason == "field":
                    reason = f"Degree field mismatch (quick check). Required: {qualification}"
                else:
                    reason = "Degree mismatch (quick check)"
                print(f"📄 File ({idx + 1}/{total_files}): {filename}")
                print(f"⚖️  Status: \033[91m[REJECTED]\033[0m (Rule-based)")
                print(f"📝 Matrix Reason: {reason}")
                print("-" * 70)
                shutil.copy(path, os.path.join("rejected", filename))
                fail_count += 1
                rule_reject_count += 1
                continue

            if not exp_ok:
                print(f"📄 File ({idx + 1}/{total_files}): {filename}")
                print(f"⚖️  Status: \033[91m[REJECTED]\033[0m (Rule-based)")
                print(f"📝 Matrix Reason: Experience < {experience_years} yrs (quick check)")
                print("-" * 70)
                shutil.copy(path, os.path.join("rejected", filename))
                fail_count += 1
                rule_reject_count += 1
                continue

            # ---- LLM evaluation ----
            result = analyze_cv_with_llm(text, degree_level, qualification, experience_years)
            decision = result.get("decision", "Rejected")
            reason = result.get("reason", "Unknown evaluation matrix flag.")

            if decision == "Accepted":
                status_tag = "\033[92m[ACCEPTED]\033[0m (LLM)"
                success_count += 1
                dest = "accepted"
            else:
                status_tag = "\033[91m[REJECTED]\033[0m (LLM)"
                fail_count += 1
                llm_reject_count += 1
                dest = "rejected"
            
            print(f"📄 File ({idx + 1}/{total_files}): {filename}")
            print(f"⚖️  Status: {status_tag}")
            print(f"📝 Matrix Reason: {reason}")
            print("-" * 70)

            shutil.copy(path, os.path.join(dest, filename))

        except Exception as e:
            print(f"🚨 \033[91m[CRITICAL FAILURE]\033[0m Could not evaluate file {filename}. Pipeline error: {e}")

    total_processed = success_count + fail_count
    print("\n" + "="*70)
    print("📊 BATCH ROUTING ASSESSMENT SUMMARY")
    print("="*70)
    print(f"  ▪ Total Applications Scanned : {total_processed}")
    print(f"  ▪ Profiles Routed to \033[92mACCEPTED\033[0m  : {success_count}")
    print(f"  ▪ Profiles Routed to \033[91mREJECTED\033[0m  : {fail_count}")
    print(f"     ➜ Rejected by Rule (quick) : {rule_reject_count}")
    print(f"     ➜ Rejected by LLM          : {llm_reject_count}")
    print("="*70 + "\n")

# ==========================================
# 6. ENTRY POINT
# ==========================================
if __name__ == "__main__":
    # Clean old result folders
    for folder in ["accepted", "rejected"]:
        if os.path.exists(folder):
            try:
                shutil.rmtree(folder)
            except PermissionError:
                print(f"⚠️ Could not delete {folder} – folder might be in use. Skipping.")

    # Create fresh 'cvs' folder
    if os.path.exists("cvs"):
        try:
            shutil.rmtree("cvs")
        except PermissionError:
            print("⚠️ Could not delete cvs folder – it may be open in another program.")
            print("   Please close any program using 'cvs' and try again.")
            exit(1)
    os.makedirs("cvs")

    # Find and extract the first ZIP file in the current directory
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

    # Get recruiter inputs
    print("\n=== RECRUITER SETUP: ENTER HIRING CRITERIA ===")
    degree_input = input("1. Enter required level of degree: ").strip()
    qualification_input = input("2. Enter required qualification/major: ").strip()

    while True:
        try:
            experience_input = int(input("3. Enter target experience years (e.g., 2, 5, 8): ").strip())
            break
        except ValueError:
            print("❌ Invalid input. Please enter a whole number.")

    print(f"\n✅ Environment Initialized. Starting analysis...")
    main(degree_input, qualification_input, experience_input)