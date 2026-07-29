/* ==========================================================================
   FloodScope AI  |  static/js/main.js
   --------------------------------------------------------------------------
   Client-side behaviour, organised as small independent initialisers. Each
   one exits immediately if its target element is not on the page, so a
   single bundle can serve every template without errors.

   Modules:
     1. Theme        - dark/light persistence
     2. Sidebar      - mobile drawer
     3. Clock        - live UTC/local readout in the top bar
     4. Dropzone     - drag & drop with instant preview
     5. Overlay      - staged progress feedback during analysis
     6. Charts       - Chart.js configuration themed from CSS variables
     7. Compare      - before/after image slider
     8. Gauge        - severity depth gauge fill on scroll into view
   ========================================================================== */

(function () {
    "use strict";

    /* ---------------------------------------------------------------- 1 */
    /* THEME
       Preference is stored in localStorage and applied to <html> before
       paint (see the inline script in base.html) so there is no flash of
       the wrong theme on load. */
    const THEME_KEY = "floodscope-theme";

    function applyTheme(theme) {
        document.documentElement.setAttribute("data-theme", theme);
        localStorage.setItem(THEME_KEY, theme);

        document.querySelectorAll("[data-theme-icon]").forEach(function (el) {
            el.className = theme === "dark"
                ? "bi bi-sun" : "bi bi-moon-stars";
        });

        // Charts read their colours from CSS variables, so they must be
        // rebuilt when those variables change.
        if (window.FloodScope && window.FloodScope.redrawCharts) {
            window.FloodScope.redrawCharts();
        }
    }

    function initTheme() {
        const saved = localStorage.getItem(THEME_KEY) || "dark";
        applyTheme(saved);

        document.querySelectorAll("[data-theme-toggle]").forEach(function (btn) {
            btn.addEventListener("click", function () {
                const now = document.documentElement.getAttribute("data-theme");
                applyTheme(now === "dark" ? "light" : "dark");
            });
        });
    }

    /* ---------------------------------------------------------------- 2 */
    /* SIDEBAR DRAWER (mobile) */
    function initSidebar() {
        const sidebar = document.querySelector(".sidebar");
        const toggle = document.querySelector("[data-sidebar-toggle]");
        const backdrop = document.querySelector(".backdrop");
        if (!sidebar || !toggle) return;

        function close() {
            sidebar.classList.remove("open");
            if (backdrop) backdrop.classList.remove("on");
        }

        toggle.addEventListener("click", function () {
            sidebar.classList.toggle("open");
            if (backdrop) backdrop.classList.toggle("on");
        });
        if (backdrop) backdrop.addEventListener("click", close);
        document.addEventListener("keydown", function (e) {
            if (e.key === "Escape") close();
        });
    }

    /* ---------------------------------------------------------------- 3 */
    /* LIVE CLOCK - an operations console should always show the time */
    function initClock() {
        const el = document.querySelector("[data-clock]");
        if (!el) return;

        function tick() {
            const d = new Date();
            const pad = function (n) { return String(n).padStart(2, "0"); };
            el.textContent = d.toISOString().slice(0, 10) + "  " +
                pad(d.getHours()) + ":" + pad(d.getMinutes()) + ":" +
                pad(d.getSeconds());
        }
        tick();
        setInterval(tick, 1000);
    }

    /* ---------------------------------------------------------------- 4 */
    /* DROPZONE - click or drag, with a client-side preview */
    function initDropzone() {
        document.querySelectorAll("[data-dropzone]").forEach(function (zone) {
            const input = document.getElementById(zone.dataset.dropzone);
            if (!input) return;

            const preview = zone.querySelector("[data-preview]");
            const prompt = zone.querySelector("[data-prompt]");
            const nameOut = zone.querySelector("[data-filename]");

            zone.addEventListener("click", function () { input.click(); });

            ["dragenter", "dragover"].forEach(function (evt) {
                zone.addEventListener(evt, function (e) {
                    e.preventDefault();
                    zone.classList.add("drag");
                });
            });
            ["dragleave", "drop"].forEach(function (evt) {
                zone.addEventListener(evt, function (e) {
                    e.preventDefault();
                    zone.classList.remove("drag");
                });
            });

            zone.addEventListener("drop", function (e) {
                if (e.dataTransfer.files.length) {
                    input.files = e.dataTransfer.files;
                    render(e.dataTransfer.files[0]);
                }
            });

            input.addEventListener("change", function () {
                if (input.files.length) render(input.files[0]);
            });

            function render(file) {
                if (!file.type.startsWith("image/")) return;
                const reader = new FileReader();
                reader.onload = function (ev) {
                    if (preview) {
                        preview.src = ev.target.result;
                        preview.classList.remove("d-none");
                    }
                    if (prompt) prompt.classList.add("d-none");
                    if (nameOut) {
                        nameOut.textContent = file.name + "  ·  " +
                            (file.size / 1024 / 1024).toFixed(2) + " MB";
                        nameOut.classList.remove("d-none");
                    }
                };
                reader.readAsDataURL(file);
            }
        });
    }

    /* ---------------------------------------------------------------- 5 */
    /* PROCESSING OVERLAY
       Inference takes a few seconds. Rather than a blank spinner we step
       through the actual pipeline stages so the wait is legible. */
    function initOverlay() {
        const form = document.querySelector("[data-analyse-form]");
        const overlay = document.querySelector(".spinner-overlay");
        if (!form || !overlay) return;

        const stepEl = overlay.querySelector("[data-step]");
        const steps = [
            "Uploading imagery",
            "Normalising illumination",
            "Computing water index",
            "Segmenting flood extent",
            "Detecting exposed assets",
            "Grading severity",
            "Rendering overlays"
        ];

        form.addEventListener("submit", function () {
            const input = document.getElementById("image");
            if (input && input.files.length === 0) return;   // let HTML5 validate

            overlay.classList.add("on");
            let i = 0;
            setInterval(function () {
                if (stepEl) stepEl.textContent = steps[i % steps.length];
                i += 1;
            }, 900);
        });
    }

    /* ---------------------------------------------------------------- 6 */
    /* CHARTS
       Colours are pulled from the live CSS variables so the charts follow
       the active theme instead of hard-coding hex values twice. */
    const charts = [];

    function cssVar(name) {
        return getComputedStyle(document.documentElement)
            .getPropertyValue(name).trim();
    }

    function buildCharts() {
        if (typeof Chart === "undefined") return;

        while (charts.length) { charts.pop().destroy(); }

        const ink = cssVar("--ink-2");
        const muted = cssVar("--muted");
        const line = cssVar("--line");
        const accent = cssVar("--accent");
        const ramp = [cssVar("--sev-low"), cssVar("--sev-moderate"),
                      cssVar("--sev-high"), cssVar("--sev-critical")];

        Chart.defaults.font.family = "'JetBrains Mono', monospace";
        Chart.defaults.font.size = 10;
        Chart.defaults.color = muted;

        /* --- Severity distribution (doughnut) ------------------------- */
        const dist = document.getElementById("severityChart");
        if (dist) {
            const data = JSON.parse(dist.dataset.values);
            charts.push(new Chart(dist, {
                type: "doughnut",
                data: {
                    labels: ["Low", "Moderate", "High", "Critical"],
                    datasets: [{
                        data: data,
                        backgroundColor: ramp,
                        borderColor: cssVar("--surface"),
                        borderWidth: 3,
                        hoverOffset: 8
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    cutout: "66%",
                    plugins: {
                        legend: {
                            position: "bottom",
                            labels: { boxWidth: 9, boxHeight: 9,
                                      padding: 14, usePointStyle: true }
                        }
                    }
                }
            }));
        }

        /* --- 7-day activity (line) ------------------------------------ */
        const trend = document.getElementById("trendChart");
        if (trend) {
            const labels = JSON.parse(trend.dataset.labels);
            const values = JSON.parse(trend.dataset.values);
            charts.push(new Chart(trend, {
                type: "line",
                data: {
                    labels: labels,
                    datasets: [{
                        label: "Analyses",
                        data: values,
                        borderColor: accent,
                        backgroundColor: accent + "22",
                        borderWidth: 2,
                        fill: true,
                        tension: 0.35,
                        pointBackgroundColor: accent,
                        pointRadius: 3
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { display: false } },
                    scales: {
                        x: { grid: { color: line }, ticks: { color: muted } },
                        y: { beginAtZero: true, grid: { color: line },
                             ticks: { color: muted, precision: 0 } }
                    }
                }
            }));
        }

        /* --- Per-zone extent (horizontal bar) ------------------------- */
        const zones = document.getElementById("zoneChart");
        if (zones) {
            const labels = JSON.parse(zones.dataset.labels);
            const values = JSON.parse(zones.dataset.values);
            const colour = cssVar("--sev-" + (zones.dataset.severity || "low")
                                  .toLowerCase());
            charts.push(new Chart(zones, {
                type: "bar",
                data: {
                    labels: labels,
                    datasets: [{
                        label: "% of frame",
                        data: values,
                        backgroundColor: colour + "cc",
                        borderRadius: 3,
                        barThickness: 15
                    }]
                },
                options: {
                    indexAxis: "y",
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { display: false } },
                    scales: {
                        x: { grid: { color: line }, ticks: { color: muted } },
                        y: { grid: { display: false }, ticks: { color: ink } }
                    }
                }
            }));
        }
    }

    /* ---------------------------------------------------------------- 7 */
    /* BEFORE / AFTER SLIDER */
    function initCompare() {
        document.querySelectorAll(".compare").forEach(function (box) {
            const layer = box.querySelector(".after-layer");
            const handle = box.querySelector(".handle");
            if (!layer || !handle) return;

            function move(clientX) {
                const rect = box.getBoundingClientRect();
                let pct = ((clientX - rect.left) / rect.width) * 100;
                pct = Math.max(0, Math.min(100, pct));
                layer.style.width = pct + "%";
                handle.style.left = pct + "%";
            }

            let dragging = false;
            box.addEventListener("mousedown", function (e) {
                dragging = true; move(e.clientX);
            });
            window.addEventListener("mousemove", function (e) {
                if (dragging) move(e.clientX);
            });
            window.addEventListener("mouseup", function () { dragging = false; });

            box.addEventListener("touchstart", function (e) {
                move(e.touches[0].clientX);
            }, { passive: true });
            box.addEventListener("touchmove", function (e) {
                move(e.touches[0].clientX);
            }, { passive: true });
        });
    }

    /* ---------------------------------------------------------------- 8 */
    /* DEPTH GAUGE - fill the segments once the element is visible */
    function initGauge() {
        const gauges = document.querySelectorAll("[data-gauge]");
        if (!gauges.length) return;

        const order = ["low", "moderate", "high", "critical"];

        gauges.forEach(function (g) {
            const level = order.indexOf((g.dataset.gauge || "").toLowerCase());
            const segs = g.querySelectorAll(".gauge-seg");

            // Fill every segment up to and including the current severity.
            setTimeout(function () {
                segs.forEach(function (s, i) {
                    if (i <= level) s.classList.add("on");
                });
            }, 180);

            g.querySelectorAll(".gauge-scale span").forEach(function (s, i) {
                if (i === level) s.classList.add("hit");
            });
        });
    }

    /* ---------------------------------------------------------------- */
    /* AUTH TABS on the login page */
    function initAuthTabs() {
        const tabs = document.querySelectorAll(".auth-tab");
        if (!tabs.length) return;

        tabs.forEach(function (tab) {
            tab.addEventListener("click", function () {
                tabs.forEach(function (t) { t.classList.remove("active"); });
                tab.classList.add("active");

                document.querySelectorAll("[data-panel]").forEach(function (p) {
                    p.classList.toggle("d-none",
                        p.dataset.panel !== tab.dataset.target);
                });
            });
        });
    }

    /* Auto-dismiss flash messages after 5 seconds */
    function initFlash() {
        setTimeout(function () {
            document.querySelectorAll("[data-flash]").forEach(function (el) {
                el.style.transition = "opacity .4s, transform .4s";
                el.style.opacity = "0";
                el.style.transform = "translateY(-8px)";
                setTimeout(function () { el.remove(); }, 420);
            });
        }, 5000);
    }

    /* ---------------------------------------------------------------- */
    /* BOOT */
    document.addEventListener("DOMContentLoaded", function () {
        initTheme();
        initSidebar();
        initClock();
        initDropzone();
        initOverlay();
        buildCharts();
        initCompare();
        initGauge();
        initAuthTabs();
        initFlash();
    });

    window.FloodScope = { redrawCharts: buildCharts };
})();
