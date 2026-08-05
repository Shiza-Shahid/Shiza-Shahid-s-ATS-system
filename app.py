import os
import re
import shutil
import zipfile
import tempfile
import json
import csv
import io
import pdfplumber
from flask import Flask, render_template, request, send_file, stream_with_context, Response, jsonify
from werkzeug.utils import secure_filename
from screening import process_cvs_stream, client, analyze_cv_with_llm
from docx import Document
from google.genai import types
from openai import OpenAI

app = Flask(__name__)
app.secret_key = 'supersecretkey'
app.config['WORK_DIR'] = None
app.config['CVS_DIR'] = None
app.config['ROLES_DICT'] = None

results = []

# ---------- Helper: Sanitize folder names ----------
def sanitize_folder_name(name):
    return re.sub(r'[\\/*?:"<>|]', '_', name)

# ---------- OpenAI TTS Client ----------
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "YOUR_OPENAI_API_KEY_HERE"))

# ---------- Helper: Extract Roles & Requirements ----------
def extract_roles_and_requirements(text):
    prompt = f"""
Analyse the following hiring document. It may describe one or more job roles, each with a list of requirements.
For each role, extract the role title and a list of clear requirements (e.g., "Master's degree", "5+ years of experience", "Python proficiency").

If multiple roles are present, return a JSON object with keys as role titles and values as arrays of requirement strings.
If only one role is present, use "Single Role" as the key.
If no clear roles are identified, return {{ "Single Role": [] }}.

Document text:
{text}
"""
    try:
        response = client.models.generate_content(
            model='gemini-3.1-flash-lite',
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0
            ),
        )
        data = json.loads(response.text)
        if isinstance(data, dict) and data:
            return data
        else:
            return {"Single Role": []}
    except Exception as e:
        raise Exception(f"Failed to extract roles: {str(e)}")

# ---------- Helper: Classify CV (short prompt) ----------
def classify_cv_to_role(cv_text, selected_roles, roles_dict):
    if not selected_roles:
        return "None"

    role_descriptions = []
    for role in selected_roles:
        reqs = roles_dict.get(role, [])
        req_summary = ", ".join(reqs) if reqs else "No requirements."
        role_descriptions.append(f"Role: {role}\nRequirements: {req_summary}")
    roles_desc = "\n".join(role_descriptions)

    prompt = f"""
Roles and requirements:
{roles_desc}

CV:
{cv_text}

Match the candidate to the role whose degree requirement is met. 
If no degree matches, return "None". 
Return only the exact role name or "None".
"""
    try:
        response = client.models.generate_content(
            model='gemini-3.1-flash-lite',
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.0)
        )
        role = response.text.strip()
        if role in selected_roles:
            return role
        for r in selected_roles:
            if r.lower() == role.lower():
                return r
        for r in selected_roles:
            if role.lower() in r.lower() or r.lower() in role.lower():
                return r
        return "None"
    except Exception as e:
        print(f"Classification error: {e}")
        return "None"

# ---------- Helper: Get list of PDF CVs ----------
def get_candidate_files(cvs_root):
    files = []
    skip_dirs = ['accepted', 'manual', 'rejected', 'others']
    for root, dirs, names in os.walk(cvs_root):
        if any(skip in root for skip in skip_dirs):
            continue
        for f in names:
            if f.lower().endswith('.pdf'):
                files.append((os.path.join(root, f), f))
    return files

def extract_pdf_text(path):
    try:
        with pdfplumber.open(path) as pdf:
            txt = "\n".join(p.extract_text(layout=True) or "" for p in pdf.pages)
            return txt
    except Exception as e:
        print(f"Error reading {path}: {e}")
        return ""

# ---------- Routes ----------
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process():
    global results
    if 'zipfile' not in request.files:
        return Response("No ZIP file uploaded", status=400)
    zip_file = request.files['zipfile']
    if zip_file.filename == '':
        return Response("No ZIP file selected", status=400)

    if 'reqfile' not in request.files:
        return Response("No requirements document uploaded", status=400)
    req_file = request.files['reqfile']
    if req_file.filename == '':
        return Response("No requirements document selected", status=400)
    if not req_file.filename.lower().endswith('.docx'):
        return Response("Requirements file must be a .docx document", status=400)

    req_path = os.path.join(tempfile.gettempdir(), secure_filename(req_file.filename))
    req_file.save(req_path)
    try:
        doc = Document(req_path)
        req_text = ""
        for p in doc.paragraphs:
            if p.text.strip():
                req_text += p.text + "\n"
        for table in doc.tables:
            for row in table.rows:
                row_text = []
                for cell in row.cells:
                    if cell.text.strip():
                        row_text.append(cell.text.strip())
                if row_text:
                    req_text += " | ".join(row_text) + "\n"
    except Exception as e:
        os.remove(req_path)
        return Response(f"Error reading Word document: {str(e)}", status=400)
    os.remove(req_path)

    if not req_text.strip():
        return Response("Requirements document is empty", status=400)

    try:
        roles_dict = extract_roles_and_requirements(req_text)
        if not roles_dict or all(len(v) == 0 for v in roles_dict.values()):
            return Response("No requirements found. Please ensure the document contains clear role descriptions.", status=400)
    except Exception as e:
        return Response(str(e), status=400)

    app.config['ROLES_DICT'] = roles_dict
    all_roles = list(roles_dict.keys())

    selected_roles = request.form.getlist('selected_roles')
    if not selected_roles or 'extract_only' in request.form:
        return Response(stream_with_context(
            generate_roles_only(all_roles, roles_dict)
        ), mimetype="text/event-stream")

    selected_roles = [r for r in selected_roles if r in all_roles]
    if not selected_roles:
        selected_roles = [all_roles[0]]

    zip_path = os.path.join(tempfile.gettempdir(), secure_filename(zip_file.filename))
    zip_file.save(zip_path)

    work_dir = tempfile.mkdtemp(prefix='cv_screening_')
    cvs_dir = os.path.join(work_dir, 'cvs')
    os.makedirs(cvs_dir, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(cvs_dir)
    except Exception as e:
        shutil.rmtree(work_dir, ignore_errors=True)
        return Response(f"Error extracting ZIP: {str(e)}", status=400)
    finally:
        os.remove(zip_path)

    app.config['WORK_DIR'] = work_dir
    app.config['CVS_DIR'] = cvs_dir
    results.clear()

    role_folder_map = {role: sanitize_folder_name(role) for role in all_roles}
    role_folder_map["Others"] = "others"

    def generate():
        yield f"data: {json.dumps({'type': 'roles', 'all_roles': all_roles, 'selected_roles': selected_roles})}\n\n"
        yield f"data: {json.dumps({'type': 'requirements', 'requirements': roles_dict})}\n\n"

        cv_files = get_candidate_files(cvs_dir)
        total_cvs = len(cv_files)

        all_relevant_roles = selected_roles + ["Others"]
        for role in all_relevant_roles:
            safe_name = role_folder_map[role]
            for folder in ['accepted', 'manual', 'rejected']:
                os.makedirs(os.path.join(cvs_dir, safe_name, folder), exist_ok=True)

        processed_count = 0

        for cv_path, filename in cv_files:
            cv_text = extract_pdf_text(cv_path)
            if not cv_text.strip():
                processed_count += 1
                event = {
                    'type': 'result',
                    'filename': filename,
                    'role': 'Others',
                    'decision': 'Rejected',
                    'reason': 'Empty file structure.',
                    'confidence': 0,
                    'processed': processed_count,
                    'total': total_cvs
                }
                safe_name = role_folder_map["Others"]
                dest = os.path.join(cvs_dir, safe_name, 'rejected', filename)
                shutil.copy(cv_path, dest)
                results.append({**event, 'filename': filename, 'role': 'Others'})
                yield f"data: {json.dumps(event)}\n\n"
                continue

            assigned_role = classify_cv_to_role(cv_text, selected_roles, roles_dict)
            if assigned_role == "None":
                processed_count += 1
                event = {
                    'type': 'result',
                    'filename': filename,
                    'role': 'Others',
                    'decision': 'Rejected',
                    'reason': 'No matching role found in this CV.',
                    'confidence': 0,
                    'processed': processed_count,
                    'total': total_cvs
                }
                safe_name = role_folder_map["Others"]
                dest = os.path.join(cvs_dir, safe_name, 'rejected', filename)
                shutil.copy(cv_path, dest)
                results.append({**event, 'filename': filename, 'role': 'Others'})
                yield f"data: {json.dumps(event)}\n\n"
                continue

            requirements = roles_dict.get(assigned_role, [])
            analysis = analyze_cv_with_llm(cv_text, requirements)
            decision = analysis.get('decision', 'Rejected')
            reason = analysis.get('reason', 'Unknown')
            confidence = analysis.get('confidence', 0)

            folder_map = {'Accepted': 'accepted', 'Manual Review': 'manual', 'Rejected': 'rejected'}
            dest_folder = folder_map.get(decision, 'rejected')
            safe_name = role_folder_map[assigned_role]
            dest = os.path.join(cvs_dir, safe_name, dest_folder, filename)
            shutil.copy(cv_path, dest)

            processed_count += 1
            event = {
                'type': 'result',
                'filename': filename,
                'role': assigned_role,
                'decision': decision,
                'reason': reason,
                'confidence': confidence,
                'processed': processed_count,
                'total': total_cvs
            }
            results.append({**event, 'filename': filename, 'role': assigned_role})
            yield f"data: {json.dumps(event)}\n\n"

        yield f"data: {json.dumps({'type': 'all_done'})}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream")

def generate_roles_only(all_roles, roles_dict):
    yield f"data: {json.dumps({'type': 'roles', 'all_roles': all_roles, 'selected_roles': []})}\n\n"
    yield f"data: {json.dumps({'type': 'requirements', 'requirements': roles_dict})}\n\n"
    yield f"data: {json.dumps({'type': 'roles_extracted', 'done': True})}\n\n"

# ---------- TTS and other routes (unchanged) ----------
@app.route('/speak', methods=['POST'])
def generate_speech():
    data = request.get_json()
    text = data.get('text', '').strip()
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    voice = data.get('voice', 'shimmer')
    speed = data.get('speed', 1.0)

    try:
        response = openai_client.audio.speech.create(
            model="tts-1-hd",
            voice=voice,
            input=text,
            speed=speed,
            response_format="mp3"
        )
        return Response(response.content, mimetype="audio/mpeg")
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download/<folder>')
def download_zip(folder):
    if folder not in ['accepted', 'manual', 'rejected']:
        return "Invalid folder", 400
    work_dir = app.config.get('WORK_DIR')
    if not work_dir:
        return "No batch processed yet", 400
    source_dir = os.path.join(work_dir, 'cvs')
    if not os.path.exists(source_dir):
        return "Folder not found", 404

    zip_filename = f"{folder}_CVs.zip"
    zip_path = os.path.join(tempfile.gettempdir(), zip_filename)
    with zipfile.ZipFile(zip_path, 'w') as zf:
        for root, dirs, files in os.walk(source_dir):
            if os.path.basename(root) == folder:
                for f in files:
                    full_path = os.path.join(root, f)
                    rel_path = os.path.relpath(full_path, source_dir)
                    zf.write(full_path, rel_path)
    return send_file(zip_path, as_attachment=True, download_name=zip_filename)

def generate_csv(data, filename):
    if not data:
        return "No candidates in this category", 404

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Role', 'Filename', 'Decision', 'Confidence', 'Reason'])
    for row in data:
        writer.writerow([
            row.get('role', ''),
            row.get('filename', ''),
            row.get('decision', ''),
            row.get('confidence', ''),
            row.get('reason', '')
        ])
    output.seek(0)
    return send_file(
        io.BytesIO(output.getvalue().encode('utf-8')),
        mimetype='text/csv',
        as_attachment=True,
        download_name=filename
    )

@app.route('/csv/accepted')
def csv_accepted():
    accepted = [r for r in results if r.get('decision') == 'Accepted']
    return generate_csv(accepted, 'accepted_candidates.csv')

@app.route('/csv/manual')
def csv_manual():
    manual = [r for r in results if r.get('decision') == 'Manual Review']
    return generate_csv(manual, 'manual_review_candidates.csv')

@app.route('/csv/rejected')
def csv_rejected():
    rejected = [r for r in results if r.get('decision') == 'Rejected']
    return generate_csv(rejected, 'rejected_candidates.csv')

@app.route('/cv/<folder>/<filename>')
def serve_cv(folder, filename):
    if folder not in ['accepted', 'manual', 'rejected']:
        return "Invalid folder", 400
    work_dir = app.config.get('WORK_DIR')
    if not work_dir:
        return "No batch processed", 404

    base_folder = os.path.join(work_dir, 'cvs')
    for root, dirs, files in os.walk(base_folder):
        if filename in files and os.path.basename(root) == folder:
            return send_file(os.path.join(root, filename))

    return f"File '{filename}' not found in '{folder}' folders.", 404

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)