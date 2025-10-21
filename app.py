import os
import time
import subprocess
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
from faster_whisper import WhisperModel  # lightweight, fits Render free plan

app = Flask(__name__, static_folder="static", template_folder="templates")

RESULTS_FILE = "results.csv"
CSV_COLUMNS = [
    "Participant", "Age Group", "Language", "Command Type",
    "Latency (ms)", "Recognized Text", "Timestamp", "Consent"
]

# ======== Create CSV if missing =========
if not os.path.exists(RESULTS_FILE):
    pd.DataFrame(columns=CSV_COLUMNS).to_csv(RESULTS_FILE, index=False)
    print("[INFO] Created empty results.csv")

# ======== Load faster-whisper model =========
MODEL_NAME = os.environ.get("WHISPER_MODEL", "tiny")
print(f"[INFO] Loading faster-whisper model: {MODEL_NAME}")
model = WhisperModel(MODEL_NAME, device="cpu")

# ======== Helper: Convert .webm → .wav =========
def convert_to_wav(input_path, output_path):
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", input_path, "-ar", "16000", "-ac", "1", output_path],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
        )
        return True
    except Exception as e:
        print("[ERROR] ffmpeg conversion failed:", e)
        return False


# ======== Routes =========
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_audio():
    name = request.form.get("name", "Anonymous").strip()
    age_group = request.form.get("age", "")
    language = request.form.get("language", "en")
    command_type = request.form.get("command_type", "Custom")
    consent = request.form.get("consent", "no")

    if "audio_data" not in request.files:
        return jsonify({"error": "No audio file received."}), 400

    f = request.files["audio_data"]
    temp_dir = "temp"
    os.makedirs(temp_dir, exist_ok=True)
    in_path = os.path.join(temp_dir, f"{int(time.time() * 1000)}.webm")
    f.save(in_path)

    wav_path = in_path + ".wav"
    if not convert_to_wav(in_path, wav_path):
        os.remove(in_path)
        return jsonify({"error": "Audio conversion failed."}), 500

    # ======== Transcribe and measure latency =========
    start = time.time()
    try:
        segments, info = model.transcribe(wav_path, beam_size=5, language=language)
        text = " ".join([seg.text for seg in segments]).strip() or "[No speech detected]"
    except Exception as e:
        print("[ERROR] Transcription failed:", e)
        text = "[Transcription error]"
    end = time.time()
    latency_ms = round((end - start) * 1000, 2)
    print(f"[DEBUG] Latency: {latency_ms} ms | Text: {text}")

    # ======== Save Results =========
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_row = {
        "Participant": name,
        "Age Group": age_group,
        "Language": language,
        "Command Type": command_type,
        "Latency (ms)": latency_ms,
        "Recognized Text": text,
        "Timestamp": timestamp,
        "Consent": "yes" if consent == "yes" else "no"
    }

    try:
        df = pd.read_csv(RESULTS_FILE)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(RESULTS_FILE, index=False)
    except Exception as e:
        print("[ERROR] CSV write failed:", e)

    # ======== Cleanup =========
    for p in [in_path, wav_path]:
        if os.path.exists(p):
            os.remove(p)

    return jsonify({"text": text, "latency": latency_ms, "timestamp": timestamp})


@app.route("/results")
def show_results():
    try:
        df = pd.read_csv(RESULTS_FILE)
        if "Timestamp" in df.columns:
            df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
            df = df.sort_values(by="Timestamp", ascending=False)
    except Exception as e:
        print("[ERROR] Could not read CSV:", e)
        df = pd.DataFrame(columns=CSV_COLUMNS)

    html_rows = ""
    for idx, row in df.iterrows():
        html_rows += f"""
        <tr>
          <td>{idx}</td>
          <td>{row.get('Participant','')}</td>
          <td>{row.get('Age Group','')}</td>
          <td>{row.get('Language','')}</td>
          <td>{row.get('Command Type','')}</td>
          <td>{row.get('Latency (ms)','')}</td>
          <td>{row.get('Recognized Text','')}</td>
          <td>{row.get('Timestamp','')}</td>
          <td>{row.get('Consent','')}</td>
          <td><button onclick="deleteRow({idx})">🗑️</button></td>
        </tr>
        """

    return f"""
    <html>
      <head>
        <title>Results</title>
        <link rel="stylesheet" href="/static/style.css">
      </head>
      <body style="background:#0e1117;color:#fff;padding:20px;">
        <h2>Collected Results</h2>
        <p><a href="/">← Back</a> | <a href="/download">Download CSV</a> | <button onclick="deleteAll()">Delete All</button></p>
        <table border="1" style="width:100%;border-collapse:collapse;">
          <tr>
            <th>ID</th><th>Participant</th><th>Age Group</th><th>Language</th>
            <th>Command</th><th>Latency (ms)</th><th>Recognized Text</th>
            <th>Timestamp</th><th>Consent</th><th>Action</th>
          </tr>
          {html_rows if html_rows else '<tr><td colspan="10">No data yet</td></tr>'}
        </table>
        <script>
          async function deleteRow(index) {{
            if (!confirm('Delete this entry?')) return;
            const res = await fetch('/delete?index=' + index, {{ method: 'POST' }});
            if (res.ok) location.reload();
          }}
          async function deleteAll() {{
            if (!confirm('⚠️ Delete all entries?')) return;
            const res = await fetch('/delete?all=true', {{ method: 'POST' }});
            if (res.ok) location.reload();
          }}
        </script>
      </body>
    </html>
    """


@app.route("/delete", methods=["POST"])
def delete_entry():
    index = request.args.get("index")
    delete_all = request.args.get("all")
    try:
        df = pd.read_csv(RESULTS_FILE)
    except Exception:
        return jsonify({"error": "Could not read CSV"}), 500

    if delete_all:
        pd.DataFrame(columns=CSV_COLUMNS).to_csv(RESULTS_FILE, index=False)
        print("[INFO] All entries deleted.")
        return jsonify({"status": "all_deleted"}), 200

    if index is not None:
        try:
            index = int(index)
            df.drop(index, inplace=True)
            df.reset_index(drop=True, inplace=True)
            df.to_csv(RESULTS_FILE, index=False)
            print(f"[INFO] Deleted row {index}.")
            return jsonify({"status": "deleted"}), 200
        except Exception as e:
            print("[ERROR] Delete failed:", e)
            return jsonify({"error": "Deletion failed"}), 500

    return jsonify({"error": "No index provided"}), 400


@app.route("/download")
def download_csv():
    return send_file(RESULTS_FILE, as_attachment=True)


# ======== Run Flask app on Render ========
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))  # Render provides PORT env variable
    app.run(host="0.0.0.0", port=port)
