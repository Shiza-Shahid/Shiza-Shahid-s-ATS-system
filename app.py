import os
import shutil
import zipfile
import tempfile
import json
import csv
import io
from flask import Flask, render_template, request, send_file, stream_with_context, Response
from werkzeug.utils import secure_filename
from screening import process_cvs_stream, client
from docx import Document
from google.genai import types

app = Flask(__name__)
app.secret_key = 'supersecretkey'
app.config['WORK_DIR'] = None

# ---------- global storage for screening results ----------
results = []  # each entry: {'filename', 'decision', 'confidence', 'reason'}

# ---------- Helper: extract criteria from Word doc using LLM ----------
def extract_criteria_from_text(text):
    """Use Gemini (same model as screening.py) to parse degree, qualification, and experience."""
    prompt = f"""
You are a recruiter assistant. Extract the following three hiring criteria from the text below:
- Degree level (e.g., "Bachelor", "Master", "PhD", or "Any")
- Qualification / major (e.g., "Computer Science", "MBBS", "Any")
- Years of experience (as a number)

Return a JSON object with keys: "degree_level", "qualification", "experience_years".
If a criterion is not mentioned, use "Any" for degree/qualification and 0 for experience.
Only respond with valid JSON, nothing else.

TEXT:
{text}
"""
    try:
        response = client.models.generate_content(
            model='gemini-3.1-flash-lite',   # same model as in screening.py
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0
            ),
        )
        data = json.loads(response.text)
        return {
            'degree_level': data.get('degree_level', 'Any'),
            'qualification': data.get('qualification', 'Any'),
            'experience_years': int(data.get('experience_years', 0))
        }
    except Exception as e:
        raise Exception(f"Failed to extract criteria from Word document: {str(e)}")

# ---------- Routes ----------
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process():
    # 1. Get the uploaded ZIP file
    if 'zipfile' not in request.files:
        return Response("No ZIP file uploaded", status=400)
    zip_file = request.files['zipfile']
    if zip_file.filename == '':
        return Response("No ZIP file selected", status=400)

    # 2. Get the uploaded requirements Word document
    if 'reqfile' not in request.files:
        return Response("No requirements document uploaded", status=400)
    req_file = request.files['reqfile']
    if req_file.filename == '':
        return Response("No requirements document selected", status=400)
    if not req_file.filename.lower().endswith('.docx'):
        return Response("Requirements file must be a .docx document", status=400)

    # 3. Save and extract requirements from Word doc
    req_path = os.path.join(tempfile.gettempdir(), secure_filename(req_file.filename))
    req_file.save(req_path)
    try:
        doc = Document(req_path)
        req_text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    except Exception as e:
        os.remove(req_path)
        return Response(f"Error reading Word document: {str(e)}", status=400)
    os.remove(req_path)

    if not req_text.strip():
        return Response("Requirements document is empty", status=400)

    # 4. Use Gemini to extract criteria (same model as screening.py)
    try:
        criteria = extract_criteria_from_text(req_text)
        degree = criteria['degree_level']
        qualification = criteria['qualification']
        experience = criteria['experience_years']
    except Exception as e:
        return Response(str(e), status=400)

    # 5. Save the ZIP, extract to temporary work dir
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

    # Clear previous results
    results.clear()

    def generate():
        for event in process_cvs_stream(cvs_dir, degree, qualification, experience):
            if event.get('type') == 'result':
                results.append({
                    'filename': event.get('filename', ''),
                    'decision': event.get('decision', ''),
                    'confidence': event.get('confidence', ''),
                    'reason': event.get('reason', '')
                })
            yield f"data: {json.dumps(event)}\n\n"

    return Response(stream_with_context(generate()), mimetype="text/event-stream")

@app.route('/download/<folder>')
def download_zip(folder):
    if folder not in ['accepted', 'manual', 'rejected']:
        return "Invalid folder", 400
    work_dir = app.config.get('WORK_DIR')
    if not work_dir:
        return "No batch processed yet", 400
    source_dir = os.path.join(work_dir, 'cvs', folder)   # <-- fixed path
    if not os.path.exists(source_dir):
        return f"Folder '{folder}' not found", 404

    zip_filename = f"{folder}_CVs.zip"
    zip_path = os.path.join(tempfile.gettempdir(), zip_filename)
    with zipfile.ZipFile(zip_path, 'w') as zf:
        for root, _, files in os.walk(source_dir):
            for f in files:
                full_path = os.path.join(root, f)
                arcname = os.path.relpath(full_path, source_dir)
                zf.write(full_path, arcname)

    return send_file(zip_path, as_attachment=True, download_name=zip_filename)

# ---------- CSV download endpoints ----------
def generate_csv(data, filename):
    """Generate CSV from a list of result dicts and stream it."""
    if not data:
        return "No candidates in this category", 404

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Filename', 'Decision', 'Confidence', 'Reason'])
    for row in data:
        writer.writerow([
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

# ---------- Serve individual CV for review (with fallback search) ----------
@app.route('/cv/<folder>/<filename>')
def serve_cv(folder, filename):
    if folder not in ['accepted', 'manual', 'rejected']:
        return "Invalid folder", 400
    work_dir = app.config.get('WORK_DIR')
    if not work_dir:
        return "No batch processed", 404

    # Prevent path traversal
    safe_filename = os.path.basename(filename)
    base_folder = os.path.join(work_dir, 'cvs', folder)   # <-- fixed path
    direct_path = os.path.join(base_folder, safe_filename)
    if os.path.exists(direct_path):
        return send_file(direct_path)

    # Fallback: recursive search inside the folder
    for root, dirs, files in os.walk(base_folder):
        if safe_filename in files:
            file_path = os.path.join(root, safe_filename)
            return send_file(file_path)

    return f"File '{safe_filename}' not found in '{folder}' folder. Checked: {direct_path}", 404

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)