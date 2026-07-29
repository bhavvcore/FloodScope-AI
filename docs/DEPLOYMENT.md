# Deploying FloodScope AI

## Why Netlify returned "Page not found"

Netlify, GitHub Pages, Vercel (static mode) and Cloudflare Pages are
**static hosts**. They serve files that already exist — HTML, CSS, JS,
images. They do not run a Python process.

FloodScope is a **server-side application**. It needs a live Python runtime to:

| What it does | Why a static host can't |
|---|---|
| Run OpenCV on the uploaded image | Requires executing Python on the server |
| Write to `static/uploads/` and `static/results/` | Static hosts have a read-only filesystem |
| Query and write SQLite | No database process |
| Generate the PDF with ReportLab | Requires server-side execution |
| Manage login sessions | Requires server-side state |

When you pointed Netlify at the project, it looked for an `index.html` in the
root, found only `app.py` and a `templates/` folder it doesn't understand,
and served its default 404. **Nothing was wrong with the code** — it was
deployed to a platform that cannot run it.

> Think of it this way: Netlify is a bookshelf. FloodScope is a kitchen.
> You can put a cookbook on a bookshelf, but you can't cook on one.

---

## Where it *does* run

Any host with a Python runtime. Free options, ranked for this project:

| Platform | Free tier | Notes |
|---|---|---|
| **Render** ⭐ | Yes | Easiest for Flask. Config file already included. Sleeps after 15 min idle. |
| **Railway** | Trial credit | Fast builds, good developer experience |
| **PythonAnywhere** | Yes | Never sleeps; manual setup through a web UI |
| **Hugging Face Spaces** | Yes | Great for AI demos; needs a Docker or Gradio wrapper |
| **Fly.io** | Limited | Requires a Dockerfile |
| **Localhost** | — | For a college demo, running locally is completely legitimate |

---

## Recommended: deploy to Render

The repo already contains `render.yaml`, `Procfile`, `runtime.txt` and
`requirements-deploy.txt`, so this is mostly clicking.

### Step 1 — Push to GitHub

```bash
cd floodscope
git init
git add .
git commit -m "FloodScope AI - flood damage assessment system"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/floodscope.git
git push -u origin main
```

### Step 2 — Create the service

1. Sign up at **https://render.com** with your GitHub account
2. Click **New → Web Service**
3. Select your `floodscope` repository
4. Render reads `render.yaml` and fills in the settings. Confirm they read:

| Field | Value |
|---|---|
| Runtime | Python 3 |
| Build command | `pip install -r requirements-deploy.txt` |
| Start command | `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --threads 4 --timeout 120` |
| Plan | Free |

5. Click **Create Web Service**

### Step 3 — Wait for the build

First build takes 3–6 minutes (OpenCV is a large wheel). When the log shows
`Booting worker`, your app is live at:

```
https://floodscope-ai.onrender.com
```

Sign in with `admin` / `admin123`.

---

## Two things that will bite you on a free tier

### 1. The filesystem is ephemeral

Free instances are wiped on every restart and redeploy. That means:

- Uploaded images disappear
- Generated overlays and heatmaps disappear
- **The SQLite database resets**, so history is cleared and the demo account
  is re-seeded

For a demo or a portfolio link this is fine — the app rebuilds its schema on
boot and works immediately. For anything persistent you would need a Render
Persistent Disk (paid) plus PostgreSQL instead of SQLite, and object storage
(S3, Cloudinary) instead of the local `static/` folders.

**Say this out loud in your viva if asked.** Knowing *why* a free tier loses
data is a better answer than pretending it doesn't.

### 2. Free instances sleep

After 15 minutes of no traffic, Render spins the instance down. The next
request takes 30–50 seconds to wake it. If you're demoing to faculty or a
recruiter, **load the page a minute before you present.**

---

## Why `requirements-deploy.txt` exists

The main `requirements.txt` includes `torch` and `ultralytics` — roughly
800 MB. That exceeds free-tier build size and timeout limits, and the build
will fail.

`requirements-deploy.txt` omits them. The app detects their absence and runs
the OpenCV hybrid pipeline, which produces a complete and correct
assessment. You lose only the YOLOv8 asset-detection stage (the "vehicles
and people in the water" panel).

Console output tells you which backend is active:

```
[FloodDetector] ultralytics not installed -> using OpenCV hybrid pipeline.
[FloodScope] Inference backend: opencv-hybrid
```

This is exactly the graceful-degradation design working as intended.

---

## Alternative: PythonAnywhere (never sleeps)

Better if you want a link that responds instantly at any time.

1. Sign up at **https://www.pythonanywhere.com** (Beginner tier is free)
2. **Files → Upload** your project as a zip, then in a Bash console:
   ```bash
   unzip FloodScope-AI-Project.zip
   cd floodscope
   pip install --user -r requirements-deploy.txt
   ```
3. **Web → Add a new web app → Manual configuration → Python 3.10**
4. Set **Source code** to `/home/YOURUSER/floodscope`
5. Edit the WSGI configuration file, delete its contents, and put:
   ```python
   import sys
   path = '/home/YOURUSER/floodscope'
   if path not in sys.path:
       sys.path.insert(0, path)
   from app import app as application
   ```
6. Click **Reload**

Your app is at `https://YOURUSER.pythonanywhere.com`.

---

## Before you deploy publicly

The demo account is intentionally weak so evaluators can sign in. If the URL
is going on a resume, change it first:

```python
# In database/db.py, change the seeded password, or after first deploy
# register a new account and delete the admin row.
```

Also confirm these are set (Render does both automatically via `render.yaml`):

| Variable | Value | Why |
|---|---|---|
| `FLASK_DEBUG` | `0` | The Flask debugger allows arbitrary code execution if exposed |
| `FLOODSCOPE_SECRET` | a long random string | Signs session cookies |

---

## Running it locally instead

For a college submission this is often the better demo — no sleep delay, no
wiped database, and full YOLOv8 support:

```bash
cd floodscope
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000**.

To let a laptop on the same Wi-Fi reach it (useful when presenting from a
different machine), find your local IP with `ipconfig` / `ifconfig` and
share `http://YOUR_IP:5000` — the app already binds to `0.0.0.0`.
