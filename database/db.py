"""
==============================================================================
 FloodScope AI  |  database/db.py
==============================================================================
 Thin SQLite data-access layer.

 Deliberately written with the stdlib sqlite3 module instead of an ORM so the
 SQL is visible and reviewable - appropriate for a project of this size and
 far easier to defend in an evaluation than a layer of ORM magic.

 Two tables:
   users     - credentials and profile
   analyses  - one row per image analysed, the history feed
==============================================================================
"""

import os
import json
import sqlite3
from datetime import datetime
from werkzeug.security import generate_password_hash

# The .db file lives beside this module, inside database/
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "floodscope.db")


def get_connection():
    """
    Open a connection with row_factory set so queries return dict-like rows
    (row['severity'] instead of row[7]), which keeps the templates readable.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# --------------------------------------------------------------------------
#  SCHEMA
# --------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    UNIQUE NOT NULL,
    email         TEXT    UNIQUE NOT NULL,
    password_hash TEXT    NOT NULL,
    full_name     TEXT,
    organisation  TEXT,
    role          TEXT    DEFAULT 'analyst',
    created_at    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS analyses (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id           INTEGER NOT NULL,
    original_filename TEXT    NOT NULL,
    stored_filename   TEXT    NOT NULL,
    overlay_image     TEXT,
    heatmap_image     TEXT,
    mask_image        TEXT,
    change_image      TEXT,
    before_filename   TEXT,
    location          TEXT,
    notes             TEXT,
    flooded_percent   REAL    NOT NULL,
    severity          TEXT    NOT NULL,
    confidence        REAL    NOT NULL,
    damage_score      REAL    NOT NULL,
    damage_level      TEXT    NOT NULL,
    priority          TEXT    NOT NULL,
    region_count      INTEGER DEFAULT 0,
    submerged_assets  INTEGER DEFAULT 0,
    remarks           TEXT,
    recommendations   TEXT,          -- JSON array
    regions_json      TEXT,          -- JSON array
    assets_json       TEXT,          -- JSON array
    comparison_json   TEXT,          -- JSON object, null when not applicable
    backend           TEXT,
    processing_time   REAL,
    created_at        TEXT    NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_analyses_user    ON analyses (user_id);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses (created_at DESC);
"""


def init_db(seed_demo_user=True):
    """
    Create tables if they do not exist and optionally seed a demo account.
    Called once at application start-up - safe to run repeatedly.
    """
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = get_connection()
    conn.executescript(SCHEMA)
    conn.commit()

    if seed_demo_user:
        existing = conn.execute(
            "SELECT id FROM users WHERE username = ?", ("admin",)).fetchone()
        if existing is None:
            conn.execute(
                """INSERT INTO users
                   (username, email, password_hash, full_name,
                    organisation, role, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ("admin", "admin@arborvitae.ai",
                 generate_password_hash("admin123"),
                 "Disaster Response Analyst", "Arborvitae.ai",
                 "administrator", datetime.now().isoformat(timespec="seconds")))
            conn.commit()
            print("[DB] Seeded demo account -> username: admin | password: admin123")

    conn.close()


# --------------------------------------------------------------------------
#  USER OPERATIONS
# --------------------------------------------------------------------------
def create_user(username, email, password_hash, full_name, organisation):
    """Insert a new user. Raises sqlite3.IntegrityError on duplicates."""
    conn = get_connection()
    try:
        cur = conn.execute(
            """INSERT INTO users
               (username, email, password_hash, full_name,
                organisation, role, created_at)
               VALUES (?, ?, ?, ?, ?, 'analyst', ?)""",
            (username, email, password_hash, full_name, organisation,
             datetime.now().isoformat(timespec="seconds")))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_user_by_username(username):
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    conn.close()
    return row


def get_user_by_id(user_id):
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return row


# --------------------------------------------------------------------------
#  ANALYSIS OPERATIONS
# --------------------------------------------------------------------------
def save_analysis(user_id, meta, result, comparison=None):
    """
    Persist one completed analysis.

    Args:
        user_id    : owner of the record
        meta       : dict with original_filename, stored_filename,
                     location, notes, before_filename
        result     : the dict returned by FloodDetector.analyze()
        comparison : optional dict returned by FloodDetector.compare()
    """
    conn = get_connection()
    cur = conn.execute(
        """INSERT INTO analyses (
               user_id, original_filename, stored_filename, overlay_image,
               heatmap_image, mask_image, change_image, before_filename,
               location, notes, flooded_percent, severity, confidence,
               damage_score, damage_level, priority, region_count,
               submerged_assets, remarks, recommendations, regions_json,
               assets_json, comparison_json, backend, processing_time,
               created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (user_id,
         meta.get("original_filename"),
         meta.get("stored_filename"),
         result.get("overlay_image"),
         result.get("heatmap_image"),
         result.get("mask_image"),
         (comparison or {}).get("change_image"),
         meta.get("before_filename"),
         meta.get("location") or "Not specified",
         meta.get("notes") or "",
         result["flooded_percent"],
         result["severity"],
         result["confidence"],
         result["damage_score"],
         result["damage_level"],
         result["priority"],
         result["region_count"],
         result["submerged_assets"],
         result["remarks"],
         json.dumps(result["recommendations"]),
         json.dumps(result["regions"]),
         json.dumps(result["assets"]),
         json.dumps(comparison) if comparison else None,
         result.get("backend"),
         result.get("processing_time"),
         datetime.now().isoformat(timespec="seconds")))
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def get_analysis(analysis_id, user_id):
    """
    Fetch one record, scoped to its owner.

    Scoping by user_id in the WHERE clause (rather than checking ownership
    after fetching) prevents an Insecure Direct Object Reference: user B
    cannot read user A's report by guessing the id in the URL.
    """
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM analyses WHERE id = ? AND user_id = ?",
        (analysis_id, user_id)).fetchone()
    conn.close()
    return row


def get_history(user_id, search=None, severity=None, limit=200):
    """Return the user's analyses, newest first, with optional filters."""
    sql = "SELECT * FROM analyses WHERE user_id = ?"
    params = [user_id]

    if search:
        sql += " AND (location LIKE ? OR original_filename LIKE ?)"
        params += [f"%{search}%", f"%{search}%"]
    if severity and severity != "All":
        sql += " AND severity = ?"
        params.append(severity)

    sql += " ORDER BY datetime(created_at) DESC LIMIT ?"
    params.append(limit)

    conn = get_connection()
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return rows


def delete_analysis(analysis_id, user_id):
    conn = get_connection()
    conn.execute("DELETE FROM analyses WHERE id = ? AND user_id = ?",
                 (analysis_id, user_id))
    conn.commit()
    conn.close()


def get_dashboard_stats(user_id):
    """
    Aggregate every number the dashboard needs in one place.
    Returns totals, severity distribution and a 7-day activity series.
    """
    conn = get_connection()

    totals = conn.execute(
        """SELECT COUNT(*)               AS total,
                  AVG(flooded_percent)   AS avg_flood,
                  AVG(confidence)        AS avg_conf,
                  MAX(flooded_percent)   AS max_flood
           FROM analyses WHERE user_id = ?""", (user_id,)).fetchone()

    severity_rows = conn.execute(
        """SELECT severity, COUNT(*) AS n FROM analyses
           WHERE user_id = ? GROUP BY severity""", (user_id,)).fetchall()

    trend_rows = conn.execute(
        """SELECT date(created_at) AS day, COUNT(*) AS n
           FROM analyses
           WHERE user_id = ? AND date(created_at) >= date('now', '-6 days')
           GROUP BY day ORDER BY day""", (user_id,)).fetchall()

    recent = conn.execute(
        """SELECT * FROM analyses WHERE user_id = ?
           ORDER BY datetime(created_at) DESC LIMIT 5""", (user_id,)).fetchall()

    conn.close()

    distribution = {"Low": 0, "Moderate": 0, "High": 0, "Critical": 0}
    for r in severity_rows:
        distribution[r["severity"]] = r["n"]

    return {
        "total": totals["total"] or 0,
        "avg_flood": round(totals["avg_flood"] or 0, 1),
        "avg_conf": round(totals["avg_conf"] or 0, 1),
        "max_flood": round(totals["max_flood"] or 0, 1),
        "critical": distribution["Critical"] + distribution["High"],
        "distribution": distribution,
        # NOTE: the key is "counts", not "values". In Jinja, `dict.values`
        # resolves to the built-in method rather than the key, which breaks
        # `| tojson`. Avoiding reserved attribute names is the clean fix.
        "trend": {"labels": [r["day"] for r in trend_rows],
                  "counts": [r["n"] for r in trend_rows]},
        "recent": recent,
    }
