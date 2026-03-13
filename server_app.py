"""
server_app.py — FIXED v3
- Persistent logs (saved to server_log.txt)
- Proper backup: copies original .tflite BEFORE anything else
- Only retrains on POST /api/feedback (nothing else triggers retrain)
- Dashboard does NOT auto-refresh (refresh manually when needed)
"""

import os, json, shutil, threading, time
from datetime import datetime
from flask import Flask, request, jsonify, send_file, render_template_string

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
FEEDBACK_DIR = os.path.join(BASE_DIR, "feedback")
VERSIONS_DIR = os.path.join(MODELS_DIR, "versions")
ORIGINAL_CSV = os.path.join(BASE_DIR, "app_suggestion_training_data.csv")
META_FILE = os.path.join(BASE_DIR, "context_model_metadata_v2.json")
RETRAIN_SCRIPT = os.path.join(BASE_DIR, "retrain_with_feedback.py")
ORIGINAL_BACKUP = os.path.join(MODELS_DIR, "ORIGINAL_v1.tflite")
CURRENT_MODEL = os.path.join(MODELS_DIR, "app_suggestion_v1.tflite")
CONTEXT_MODEL = os.path.join(MODELS_DIR, "context_classifier_v2.tflite")
LOG_FILE = os.path.join(BASE_DIR, "server_log.txt")

retrain_lock = threading.Lock()
server_logs = []
current_version = 1

for d in [MODELS_DIR, FEEDBACK_DIR, VERSIONS_DIR]:
    os.makedirs(d, exist_ok=True)


def get_version_from_disk():
    """Always read version from disk, never trust in-memory variable.
    PythonAnywhere recycles workers, so in-memory state gets lost."""
    vs = [f for f in os.listdir(VERSIONS_DIR) if f.startswith("v") and f.endswith(".tflite")]
    if vs:
        return max(int(f[1:-7]) for f in vs)
    return 1


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = f"[{ts}] {msg}"
    server_logs.append(entry)
    print(entry)
    try:
        with open(LOG_FILE, "a") as f:
            f.write(entry + "\n")
    except:
        pass


def init_server():
    global current_version
    log("=" * 50)
    log("SERVER INIT")

    # BACKUP: Find original .tflite and save it permanently
    if not os.path.exists(ORIGINAL_BACKUP):
        sources = [
            os.path.join(BASE_DIR, "app_suggestion_v1.tflite"),
            CURRENT_MODEL,
        ]
        for src in sources:
            if os.path.exists(src) and os.path.getsize(src) > 100:
                shutil.copy2(src, ORIGINAL_BACKUP)
                log(f"BACKUP CREATED: {src} → {ORIGINAL_BACKUP} ({os.path.getsize(src)} bytes)")
                break
        else:
            log("ERROR: No .tflite found for backup!")
    else:
        log(f"Backup exists: {os.path.getsize(ORIGINAL_BACKUP)} bytes")

    # Ensure current model
    if not os.path.exists(CURRENT_MODEL):
        if os.path.exists(ORIGINAL_BACKUP):
            shutil.copy2(ORIGINAL_BACKUP, CURRENT_MODEL)

    # Ensure context model
    ctx_src = os.path.join(BASE_DIR, "context_classifier_v2.tflite")
    if not os.path.exists(CONTEXT_MODEL) and os.path.exists(ctx_src):
        shutil.copy2(ctx_src, CONTEXT_MODEL)

    # Save v1
    v1 = os.path.join(VERSIONS_DIR, "v1.tflite")
    if not os.path.exists(v1) and os.path.exists(ORIGINAL_BACKUP):
        shutil.copy2(ORIGINAL_BACKUP, v1)

    # Find current version
    vs = [f for f in os.listdir(VERSIONS_DIR) if f.startswith("v") and f.endswith(".tflite")]
    if vs:
        current_version = max(int(f[1:-7]) for f in vs)

    log(f"Version: v{current_version}")
    log("READY")
    log("=" * 50)


@app.route("/")
def dashboard():
    # Read from file for full history
    all_logs = []
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE) as f:
            all_logs = f.readlines()[-200:]  # last 200 lines
    return render_template_string(DASHBOARD, logs=all_logs, version=get_version_from_disk(),
        fb_count=count_feedback(), backup_ok=os.path.exists(ORIGINAL_BACKUP))


@app.route("/api/feedback", methods=["POST"])
def receive_feedback():
    global current_version
    log("=" * 50)
    log("FEEDBACK RECEIVED")
    try:
        data = request.get_json()
        if not data or "feedback" not in data:
            return jsonify({"status":"error","message":"Missing feedback"}), 400

        entries = data["feedback"]
        device = data.get("device_id", "unknown")
        log(f"Device: {device}, Entries: {len(entries)}")
        for i, e in enumerate(entries):
            log(f"  [{i+1}] {e.get('action','?').upper()} {e.get('app','?')} @ {e.get('context','?')}")

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fb_file = os.path.join(FEEDBACK_DIR, f"fb_{device}_{ts}.json")
        with open(fb_file, "w") as f:
            json.dump(data, f, indent=2)

        merged = merge_feedback()
        merged_file = os.path.join(FEEDBACK_DIR, "_merged.json")
        with open(merged_file, "w") as f:
            json.dump({"feedback": merged}, f, indent=2)
        log(f"Total merged: {len(merged)}")

        log("Acquiring retrain lock...")
        with retrain_lock:
            log("RETRAINING...")
            ok, msg = do_retrain(merged_file)
            if ok:
                # Read ACTUAL version from disk (not in-memory variable)
                current_version = get_version_from_disk() + 1
                vp = os.path.join(VERSIONS_DIR, f"v{current_version}.tflite")
                shutil.copy2(CURRENT_MODEL, vp)
                sz = os.path.getsize(CURRENT_MODEL)
                log(f"SUCCESS → v{current_version} ({sz} bytes)")
                log("=" * 50)
                return jsonify({"status":"ok","model_version":current_version,"message":msg,"size":sz})
            else:
                log(f"FAILED: {msg}")
                log("=" * 50)
                return jsonify({"status":"error","message":msg}), 500
    except Exception as e:
        log(f"EXCEPTION: {e}")
        return jsonify({"status":"error","message":str(e)}), 500


@app.route("/api/model")
def get_model():
    if not os.path.exists(CURRENT_MODEL):
        return jsonify({"status":"error"}), 404
    v = get_version_from_disk()
    log(f"Download: v{v} ({os.path.getsize(CURRENT_MODEL)}b)")
    return send_file(CURRENT_MODEL, mimetype="application/octet-stream", as_attachment=True,
                     download_name=f"app_suggestion_v{v}.tflite")


@app.route("/api/model/context")
def get_ctx_model():
    if not os.path.exists(CONTEXT_MODEL): return jsonify({"status":"error"}), 404
    return send_file(CONTEXT_MODEL, mimetype="application/octet-stream", as_attachment=True)


@app.route("/api/status")
def status():
    return jsonify({"status":"ok","model_version":get_version_from_disk(),
                    "feedback":count_feedback(),"backup":os.path.exists(ORIGINAL_BACKUP)})


@app.route("/api/reset", methods=["POST"])
def reset():
    global current_version
    log("=" * 50)
    log("🔄 FULL FACTORY RESET")
    with retrain_lock:
        if not os.path.exists(ORIGINAL_BACKUP):
            log("ERROR: No backup!")
            return jsonify({"status":"error","message":"No backup found"}), 500

        # Step 1: Restore original model as current
        shutil.copy2(ORIGINAL_BACKUP, CURRENT_MODEL)
        log(f"Step 1: Restored original model ({os.path.getsize(ORIGINAL_BACKUP)} bytes)")

        # Step 2: Delete ALL version files except v1
        deleted_versions = 0
        for f in os.listdir(VERSIONS_DIR):
            if f.endswith(".tflite") and f != "v1.tflite":
                os.remove(os.path.join(VERSIONS_DIR, f))
                deleted_versions += 1
        log(f"Step 2: Deleted {deleted_versions} old version files (kept v1.tflite only)")

        # Ensure v1 exists
        v1_path = os.path.join(VERSIONS_DIR, "v1.tflite")
        if not os.path.exists(v1_path):
            shutil.copy2(ORIGINAL_BACKUP, v1_path)
            log("  Recreated v1.tflite from backup")

        # Step 3: Delete ALL feedback files
        deleted_feedback = 0
        for f in os.listdir(FEEDBACK_DIR):
            os.remove(os.path.join(FEEDBACK_DIR, f))
            deleted_feedback += 1
        log(f"Step 3: Deleted {deleted_feedback} feedback files")

        # Step 4: Reset version counter
        current_version = 1
        log(f"Step 4: Version reset to v{current_version}")

        # Step 5: Verify
        remaining_versions = [f for f in os.listdir(VERSIONS_DIR) if f.endswith(".tflite")]
        remaining_feedback = [f for f in os.listdir(FEEDBACK_DIR) if f.endswith(".json")]
        log(f"Verify: versions={remaining_versions}, feedback={len(remaining_feedback)}")

        log("✅ FACTORY RESET COMPLETE — clean slate")
        log(f"Next sync will produce v2")
        log("=" * 50)

    return jsonify({"status":"ok","model_version":1,"message":"Factory reset. All versions and feedback cleared."})


@app.route("/api/create_backup", methods=["GET","POST"])
def force_backup():
    src = os.path.join(BASE_DIR, "app_suggestion_v1.tflite")
    if os.path.exists(src):
        shutil.copy2(src, ORIGINAL_BACKUP)
        log(f"Forced backup from {src}")
        return jsonify({"status":"ok","size":os.path.getsize(ORIGINAL_BACKUP)})
    return jsonify({"status":"error","message":"No source file"}), 404


def merge_feedback():
    all_e = []
    for f in sorted(os.listdir(FEEDBACK_DIR)):
        if f.endswith(".json") and not f.startswith("_"):
            try:
                with open(os.path.join(FEEDBACK_DIR, f)) as fh:
                    all_e.extend(json.load(fh).get("feedback", []))
            except: pass
    return all_e

def count_feedback(): return len(merge_feedback())

def do_retrain(fb_file):
    import subprocess
    try:
        r = subprocess.run(["python3", RETRAIN_SCRIPT, fb_file],
                          cwd=BASE_DIR, capture_output=True, text=True, timeout=120)
        for line in r.stdout.strip().split("\n"):
            if line.strip(): log(f"  > {line.strip()}")
        if r.returncode != 0:
            for line in r.stderr.strip().split("\n")[-3:]:
                if line.strip(): log(f"  ERR: {line.strip()}")
            return False, "Script failed"
        out = os.path.join(BASE_DIR, "app_suggestion_v1.tflite")
        if os.path.exists(out):
            shutil.move(out, CURRENT_MODEL)
            return True, "OK"
        return False, "No output file"
    except subprocess.TimeoutExpired:
        return False, "Timeout"
    except Exception as e:
        return False, str(e)


DASHBOARD = """<!DOCTYPE html><html><head><title>ML Server</title>
<style>body{font-family:monospace;background:#1a1a2e;color:#eee;padding:15px;margin:0}
h1{color:#e94560;margin:0 0 8px}.box{background:#16213e;padding:10px;border-radius:6px;margin:6px 0}
.ok{color:#4CAF50}.err{color:#e94560}.badge{background:#e94560;color:#fff;padding:2px 8px;border-radius:10px;font-weight:bold}
.logs{background:#0f3460;padding:10px;border-radius:6px;max-height:600px;overflow-y:auto;font-size:11px;line-height:1.3;white-space:pre-wrap}
a{color:#e94560}button{background:#e94560;color:#fff;border:none;padding:6px 12px;border-radius:4px;cursor:pointer;margin:2px}
</style></head><body>
<h1>🤖 ML Server</h1>
<div class="box">
<span class="badge">v{{version}}</span> Model
| <span class="badge">{{fb_count}}</span> Feedback
| Backup: {% if backup_ok %}<span class="ok">✅ OK</span>{% else %}<span class="err">❌ MISSING</span>{% endif %}
| <button onclick="location.reload()">🔄 Refresh Logs</button>
| <a href="/api/status">Status JSON</a>
| <a href="/api/model">Download Model</a>
</div>
<div class="logs">{% for l in logs %}{{l}}{% endfor %}{% if not logs %}Waiting...{% endif %}</div>
</body></html>"""

# Auto-init when module is loaded (works for BOTH WSGI import and direct run)
init_server()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
