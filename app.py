"""
==============================================================================
 FloodScope AI
 AI-Based Flood Damage Assessment and Severity Analysis Using Satellite Imagery
==============================================================================
 Internship Project  |  Arborvitae.ai
 Domain              : Computer Vision / Artificial Intelligence
 Stack               : Python, Flask, OpenCV, YOLOv8, SQLite, Bootstrap 5

 app.py - application entry point and HTTP routing layer.

 Architecture note
 -----------------
 This file is deliberately kept thin. It handles routing, sessions, file
 validation and template rendering only. All domain logic lives elsewhere:

     model/flood_detector.py   -> computer vision pipeline
     database/db.py            -> persistence
     utils/report_generator.py -> PDF rendering

 That separation is what allows the CV engine to be unit-tested without
 spinning up a web server.
==============================================================================
"""

import os
import json
import uuid
from datetime import datetime
from functools import wraps

from flask import (Flask, render_template, request, redirect, url_for,
                   session, flash, jsonify, send_file, abort)
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3

from model.flood_detector import FloodDetector
from utils.report_generator import build_report
import database.db as db

# ---------------------------------------------------------------------------
#  APPLICATION SETUP
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
RESULT_DIR = os.path.join(BASE_DIR, "static", "results")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"}
MAX_CONTENT_MB = 16

app = Flask(__name__)

# In production this must come from an environment variable, never a literal.
app.config["SECRET_KEY"] = os.environ.get(
    "FLOODSCOPE_SECRET", "arborvitae-floodscope-dev-key-change-me")
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_MB * 1024 * 1024
app.config["UPLOAD_FOLDER"] = UPLOAD_DIR

for _d in (UPLOAD_DIR, RESULT_DIR):
    os.makedirs(_d, exist_ok=True)

# Create the schema and seed the demo account on first run.
db.init_db()

# The detector is instantiated ONCE at start-up. Model weights are large;
# loading them per request would add seconds of latency to every upload.
detector = FloodDetector()
print(f"[FloodScope] Inference backend: {detector.backend}")


# ---------------------------------------------------------------------------
#  HELPERS
# ---------------------------------------------------------------------------
def allowed_file(filename):
    """Whitelist check on the file extension."""
    return ("." in filename and
            filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS)


def login_required(view):
    """
    Decorator that guards every authenticated route.

    Using a decorator rather than repeating an `if 'user_id' not in session`
    check in each view means a route cannot be left unprotected by accident.
    """
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Sign in to continue.", "warning")
            return redirect(url_for("login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def current_user():
    """Fetch the logged-in user's row, or None."""
    if "user_id" not in session:
        return None
    return db.get_user_by_id(session["user_id"])


@app.context_processor
def inject_globals():
    """
    Values injected into every template so the sidebar, footer and theme
    toggle do not need to be passed explicitly from each view.
    """
    return {
        "app_name": "FloodScope AI",
        "company": "Arborvitae.ai",
        "current_year": datetime.now().year,
        "nav_user": current_user(),
        "engine_backend": detector.backend,
    }


@app.template_filter("pretty_date")
def pretty_date(value):
    """Turn an ISO timestamp into '14 Jun 2025, 18:42' for display."""
    try:
        return datetime.fromisoformat(value).strftime("%d %b %Y, %H:%M")
    except Exception:
        return value or "-"


# ---------------------------------------------------------------------------
#  AUTHENTICATION
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    """Root sends signed-in users to the dashboard, others to login."""
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    """Credential check against the hashed password stored in SQLite."""
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = db.get_user_by_username(username)
        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["full_name"] = user["full_name"] or user["username"]
            flash(f"Signed in as {user['username']}.", "success")

            # Honour ?next= but only for internal paths, so the parameter
            # cannot be abused for an open-redirect attack.
            nxt = request.args.get("next", "")
            if nxt.startswith("/") and not nxt.startswith("//"):
                return redirect(nxt)
            return redirect(url_for("dashboard"))

        flash("Username or password is incorrect.", "danger")

    return render_template("login.html")


@app.route("/register", methods=["POST"])
def register():
    """Self-service account creation from the login page's second panel."""
    username = request.form.get("r_username", "").strip()
    email = request.form.get("r_email", "").strip()
    password = request.form.get("r_password", "")
    full_name = request.form.get("r_fullname", "").strip()
    organisation = request.form.get("r_org", "").strip()

    if not username or not email or len(password) < 6:
        flash("Enter a username, an email, and a password of at least "
              "6 characters.", "danger")
        return redirect(url_for("login"))

    try:
        db.create_user(username, email, generate_password_hash(password),
                       full_name, organisation)
        flash("Account created. Sign in to continue.", "success")
    except sqlite3.IntegrityError:
        flash("That username or email is already registered.", "danger")

    return redirect(url_for("login"))


@app.route("/logout")
def logout():
    session.clear()
    flash("Signed out.", "info")
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
#  DASHBOARD
# ---------------------------------------------------------------------------
@app.route("/dashboard")
@login_required
def dashboard():
    """Operational overview: KPI cards, severity mix, activity trend."""
    stats = db.get_dashboard_stats(session["user_id"])
    return render_template("dashboard.html", stats=stats)


# ---------------------------------------------------------------------------
#  UPLOAD & ANALYSIS
# ---------------------------------------------------------------------------
@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    """
    Accept an image, run the CV pipeline, persist the result, then redirect
    to the result page.

    Redirecting after a successful POST (rather than rendering the result
    directly) follows the Post/Redirect/Get pattern - refreshing the result
    page will not re-run the analysis or create a duplicate record.
    """
    if request.method == "GET":
        return render_template("upload.html")

    file = request.files.get("image")
    if file is None or file.filename == "":
        flash("Choose a satellite or drone image to analyse.", "warning")
        return redirect(url_for("upload"))

    if not allowed_file(file.filename):
        flash("Unsupported format. Upload PNG, JPG, TIFF, BMP or WEBP.",
              "danger")
        return redirect(url_for("upload"))

    # secure_filename strips path traversal; the uuid prefix prevents two
    # users' identically named uploads from overwriting each other.
    original_name = secure_filename(file.filename)
    stem = f"{uuid.uuid4().hex[:12]}"
    stored_name = f"{stem}_{original_name}"
    stored_path = os.path.join(UPLOAD_DIR, stored_name)
    file.save(stored_path)

    # Optional "before" image for change detection.
    before_file = request.files.get("before_image")
    before_name = None
    before_path = None
    if before_file and before_file.filename and allowed_file(before_file.filename):
        before_name = f"{stem}_before_{secure_filename(before_file.filename)}"
        before_path = os.path.join(UPLOAD_DIR, before_name)
        before_file.save(before_path)

    try:
        result = detector.analyze(stored_path, RESULT_DIR, stem)

        comparison = None
        if before_path:
            comparison = detector.compare(before_path, stored_path,
                                          RESULT_DIR, stem)
    except ValueError as exc:
        os.remove(stored_path)
        flash(str(exc), "danger")
        return redirect(url_for("upload"))
    except Exception as exc:                          # pragma: no cover
        app.logger.exception("Analysis failed")
        flash(f"Analysis failed: {exc}", "danger")
        return redirect(url_for("upload"))

    analysis_id = db.save_analysis(
        session["user_id"],
        {"original_filename": original_name,
         "stored_filename": stored_name,
         "before_filename": before_name,
         "location": request.form.get("location", "").strip(),
         "notes": request.form.get("notes", "").strip()},
        result, comparison)

    flash(f"Analysis complete - severity graded {result['severity']}.",
          "success")
    return redirect(url_for("result", analysis_id=analysis_id))


@app.route("/result/<int:analysis_id>")
@login_required
def result(analysis_id):
    """Full breakdown of a single analysis."""
    row = db.get_analysis(analysis_id, session["user_id"])
    if row is None:
        abort(404)

    return render_template(
        "result.html",
        r=row,
        regions=json.loads(row["regions_json"] or "[]"),
        assets=json.loads(row["assets_json"] or "[]"),
        recommendations=json.loads(row["recommendations"] or "[]"),
        comparison=json.loads(row["comparison_json"]) if row["comparison_json"] else None)


# ---------------------------------------------------------------------------
#  HISTORY
# ---------------------------------------------------------------------------
@app.route("/history")
@login_required
def history():
    """Searchable, filterable archive of past analyses."""
    search = request.args.get("q", "").strip()
    severity = request.args.get("severity", "All")
    rows = db.get_history(session["user_id"], search, severity)
    return render_template("history.html", rows=rows,
                           search=search, severity=severity)


@app.route("/history/delete/<int:analysis_id>", methods=["POST"])
@login_required
def delete_history(analysis_id):
    db.delete_analysis(analysis_id, session["user_id"])
    flash("Record deleted.", "info")
    return redirect(url_for("history"))


# ---------------------------------------------------------------------------
#  REPORTING
# ---------------------------------------------------------------------------
@app.route("/report/<int:analysis_id>")
@login_required
def report(analysis_id):
    """Printable HTML version of the assessment."""
    row = db.get_analysis(analysis_id, session["user_id"])
    if row is None:
        abort(404)

    return render_template(
        "report.html", r=row,
        regions=json.loads(row["regions_json"] or "[]"),
        recommendations=json.loads(row["recommendations"] or "[]"),
        comparison=json.loads(row["comparison_json"]) if row["comparison_json"] else None,
        generated=datetime.now().strftime("%d %B %Y, %H:%M"))


@app.route("/report/<int:analysis_id>/pdf")
@login_required
def report_pdf(analysis_id):
    """Stream the generated PDF as a download."""
    row = db.get_analysis(analysis_id, session["user_id"])
    if row is None:
        abort(404)

    buf = build_report(row, UPLOAD_DIR, RESULT_DIR,
                       analyst_name=session.get("full_name", "Analyst"))

    return send_file(buf, mimetype="application/pdf", as_attachment=True,
                     download_name=f"FloodScope_Report_FS-{analysis_id:05d}.pdf")


# ---------------------------------------------------------------------------
#  JSON API  (used by the dashboard charts and any external integration)
# ---------------------------------------------------------------------------
@app.route("/api/stats")
@login_required
def api_stats():
    stats = db.get_dashboard_stats(session["user_id"])
    stats.pop("recent", None)          # Row objects are not JSON serialisable
    return jsonify(stats)


@app.route("/api/analysis/<int:analysis_id>")
@login_required
def api_analysis(analysis_id):
    row = db.get_analysis(analysis_id, session["user_id"])
    if row is None:
        return jsonify({"error": "Not found"}), 404

    data = dict(row)
    for key in ("regions_json", "assets_json", "recommendations",
                "comparison_json"):
        if data.get(key):
            try:
                data[key] = json.loads(data[key])
            except Exception:
                pass
    return jsonify(data)


# ---------------------------------------------------------------------------
#  ERROR HANDLERS
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(_):
    return render_template("error.html", code=404,
                           message="That page or record does not exist."), 404


@app.errorhandler(413)
def too_large(_):
    return render_template(
        "error.html", code=413,
        message=f"That file exceeds the {MAX_CONTENT_MB} MB upload limit."), 413


@app.errorhandler(500)
def server_error(_):                                  # pragma: no cover
    return render_template("error.html", code=500,
                           message="Something went wrong on the server."), 500


# ---------------------------------------------------------------------------
#  ENTRY POINT
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Hosting platforms (Render, Railway, Fly.io) inject the port they want
    # the app to bind to via the PORT environment variable. Falling back to
    # 5000 keeps local development unchanged.
    port = int(os.environ.get("PORT", 5000))

    # Debug mode must never be on in production - it exposes an interactive
    # debugger that allows arbitrary code execution.
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"

    print("=" * 68)
    print(" FloodScope AI - Flood Damage Assessment System")
    print(" Arborvitae.ai | Computer Vision Internship Project")
    print(f" Running at http://127.0.0.1:{port}")
    print(" Demo credentials -> username: admin | password: admin123")
    print("=" * 68)
    app.run(debug=debug, host="0.0.0.0", port=port)
