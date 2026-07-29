"""
==============================================================================
 FloodScope AI  |  utils/report_generator.py
==============================================================================
 Builds the downloadable PDF flood assessment report with ReportLab.

 The layout mirrors a real damage-assessment brief: a header with a severity
 colour bar, a metrics block, the annotated imagery, the AI narrative, the
 response playbook, and a signature block for the assessing officer.

 The PDF is generated into an in-memory buffer (BytesIO) rather than written
 to disk. Nothing temporary accumulates on the server and the file can be
 streamed straight to the browser.
==============================================================================
"""

import io
import os
import json
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Image as RLImage, PageBreak)

# Brand palette, kept in sync with static/css/style.css
NAVY = colors.HexColor("#0B1622")
SLATE = colors.HexColor("#4A657A")
TEAL = colors.HexColor("#1FA89A")
HAIRLINE = colors.HexColor("#C9D6DE")
PAPER = colors.HexColor("#F2F6F8")

SEVERITY_COLOURS = {
    "Low":      colors.HexColor("#1FA89A"),
    "Moderate": colors.HexColor("#D9A227"),
    "High":     colors.HexColor("#E06A2B"),
    "Critical": colors.HexColor("#D32F45"),
}


def _styles():
    """Assemble the paragraph styles used across the document."""
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title", parent=base["Title"], fontName="Helvetica-Bold",
            fontSize=19, textColor=NAVY, spaceAfter=2, leading=23),
        "subtitle": ParagraphStyle(
            "subtitle", parent=base["Normal"], fontName="Helvetica",
            fontSize=8.5, textColor=SLATE, spaceAfter=10),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontName="Helvetica-Bold",
            fontSize=11, textColor=NAVY, spaceBefore=12, spaceAfter=5),
        "body": ParagraphStyle(
            "body", parent=base["Normal"], fontName="Helvetica",
            fontSize=9.2, leading=13.5, textColor=colors.HexColor("#1B2B38"),
            alignment=TA_JUSTIFY),
        "small": ParagraphStyle(
            "small", parent=base["Normal"], fontName="Helvetica",
            fontSize=7.5, textColor=SLATE),
        "caption": ParagraphStyle(
            "caption", parent=base["Normal"], fontName="Helvetica-Oblique",
            fontSize=7.5, textColor=SLATE, alignment=TA_CENTER, spaceBefore=3),
        "rec": ParagraphStyle(
            "rec", parent=base["Normal"], fontName="Helvetica",
            fontSize=9, leading=13, leftIndent=4,
            textColor=colors.HexColor("#1B2B38")),
    }


def _page_furniture(canvas, doc, severity):
    """
    Draw the fixed header rule and footer on every page.
    Registered as onPage callback so it survives pagination.
    """
    canvas.saveState()
    w, h = A4
    accent = SEVERITY_COLOURS.get(severity, TEAL)

    # Top severity bar
    canvas.setFillColor(accent)
    canvas.rect(0, h - 6 * mm, w, 6 * mm, stroke=0, fill=1)

    # Footer rule + text
    canvas.setStrokeColor(HAIRLINE)
    canvas.setLineWidth(0.6)
    canvas.line(18 * mm, 14 * mm, w - 18 * mm, 14 * mm)

    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(SLATE)
    canvas.drawString(18 * mm, 10 * mm,
                      "FloodScope AI  |  Arborvitae.ai  |  "
                      "AI-Based Flood Damage Assessment System")
    canvas.drawRightString(w - 18 * mm, 10 * mm, f"Page {doc.page}")

    canvas.setFont("Helvetica-Oblique", 6.2)
    canvas.drawCentredString(
        w / 2, 6 * mm,
        "Machine-generated assessment. Verify against ground truth before "
        "operational deployment.")
    canvas.restoreState()


def _fit_image(path, max_w, max_h):
    """
    Scale an image into a bounding box while preserving aspect ratio.
    Returns None if the file is missing, so a deleted upload cannot crash
    report generation.
    """
    if not path or not os.path.exists(path):
        return None
    try:
        from PIL import Image as PILImage
        with PILImage.open(path) as im:
            iw, ih = im.size
    except Exception:
        return None

    ratio = min(max_w / float(iw), max_h / float(ih))
    return RLImage(path, width=iw * ratio, height=ih * ratio)


def _metric_table(row, st):
    """Two-column key/value grid of the headline metrics."""
    accent = SEVERITY_COLOURS.get(row["severity"], TEAL)

    data = [
        ["Flooded Area",   f"{row['flooded_percent']:.2f} %",
         "Severity Class", row["severity"].upper()],
        ["Confidence",     f"{row['confidence']:.1f} %",
         "Damage Level",   row["damage_level"]],
        ["Damage Index",   f"{row['damage_score']:.1f} / 100",
         "Priority",       row["priority"]],
        ["Flood Zones",    str(row["region_count"]),
         "Assets in Water", str(row["submerged_assets"])],
    ]

    t = Table(data, colWidths=[32 * mm, 40 * mm, 32 * mm, 40 * mm])
    t.setStyle(TableStyle([
        ("FONTNAME",   (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE",   (0, 0), (-1, -1), 8.6),
        ("FONTNAME",   (1, 0), (1, -1), "Helvetica-Bold"),
        ("FONTNAME",   (3, 0), (3, -1), "Helvetica-Bold"),
        ("TEXTCOLOR",  (0, 0), (0, -1), SLATE),
        ("TEXTCOLOR",  (2, 0), (2, -1), SLATE),
        ("TEXTCOLOR",  (1, 0), (1, 0), accent),
        ("TEXTCOLOR",  (3, 0), (3, 0), accent),
        ("BACKGROUND", (0, 0), (-1, -1), PAPER),
        ("GRID",       (0, 0), (-1, -1), 0.5, colors.white),
        ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return t


def build_report(row, upload_dir, result_dir, analyst_name="Analyst"):
    """
    Render the complete PDF.

    Args:
        row          : sqlite3.Row (or dict) for one analysis
        upload_dir   : directory holding the original uploads
        result_dir   : directory holding the generated overlays/heatmaps
        analyst_name : name printed in the header and signature block

    Returns:
        io.BytesIO positioned at 0, ready to stream.
    """
    st = _styles()
    buf = io.BytesIO()

    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=20 * mm,
        title=f"Flood Assessment Report #{row['id']}",
        author="FloodScope AI - Arborvitae.ai")

    story = []
    accent = SEVERITY_COLOURS.get(row["severity"], TEAL)

    # ---------------- Header ------------------------------------------
    story.append(Paragraph("FLOOD DAMAGE ASSESSMENT REPORT", st["title"]))
    story.append(Paragraph(
        "FloodScope AI &nbsp;|&nbsp; Arborvitae.ai &nbsp;|&nbsp; "
        "Satellite &amp; Aerial Imagery Analysis Division", st["subtitle"]))

    created = row["created_at"]
    try:
        created = datetime.fromisoformat(created).strftime("%d %B %Y, %H:%M")
    except Exception:
        pass

    meta = Table([
        ["REPORT ID", f"FS-{int(row['id']):05d}", "GENERATED", created],
        ["LOCATION", row["location"] or "Not specified",
         "ANALYST", analyst_name],
        ["SOURCE FILE", (row["original_filename"] or "")[:34],
         "ENGINE", (row["backend"] or "n/a")[:34]],
    ], colWidths=[24 * mm, 62 * mm, 22 * mm, 66 * mm])
    meta.setStyle(TableStyle([
        ("FONTNAME",  (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE",  (0, 0), (-1, -1), 7.6),
        ("TEXTCOLOR", (0, 0), (0, -1), SLATE),
        ("TEXTCOLOR", (2, 0), (2, -1), SLATE),
        ("FONTNAME",  (1, 0), (1, -1), "Helvetica-Bold"),
        ("FONTNAME",  (3, 0), (3, -1), "Helvetica-Bold"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, HAIRLINE),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(meta)
    story.append(Spacer(1, 5 * mm))

    # ---------------- Severity banner ---------------------------------
    banner = Table([[
        f"SEVERITY: {row['severity'].upper()}",
        f"{row['flooded_percent']:.1f}% INUNDATED",
        row["priority"].upper()
    ]], colWidths=[58 * mm, 58 * mm, 58 * mm])
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), accent),
        ("TEXTCOLOR",  (0, 0), (-1, -1), colors.white),
        ("FONTNAME",   (0, 0), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE",   (0, 0), (-1, -1), 10),
        ("ALIGN",      (0, 0), (-1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(banner)
    story.append(Spacer(1, 5 * mm))

    # ---------------- Metrics -----------------------------------------
    story.append(Paragraph("1. Assessment Summary", st["h2"]))
    story.append(_metric_table(row, st))
    story.append(Spacer(1, 4 * mm))

    # ---------------- AI narrative ------------------------------------
    story.append(Paragraph("2. AI Remarks", st["h2"]))
    story.append(Paragraph(row["remarks"] or "-", st["body"]))
    story.append(Spacer(1, 3 * mm))

    # ---------------- Imagery -----------------------------------------
    story.append(Paragraph("3. Imagery Analysis", st["h2"]))

    orig = _fit_image(os.path.join(upload_dir, row["stored_filename"]),
                      80 * mm, 58 * mm)
    over = _fit_image(os.path.join(result_dir, row["overlay_image"] or ""),
                      80 * mm, 58 * mm)

    if orig and over:
        grid = Table([[orig, over],
                      [Paragraph("Source imagery", st["caption"]),
                       Paragraph("Detected flood extent", st["caption"])]],
                     colWidths=[84 * mm, 84 * mm])
        grid.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ]))
        story.append(grid)
        story.append(Spacer(1, 3 * mm))

    heat = _fit_image(os.path.join(result_dir, row["heatmap_image"] or ""),
                      110 * mm, 66 * mm)
    if heat:
        story.append(heat)
        story.append(Paragraph(
            "Inundation intensity heatmap - warmer tones indicate higher "
            "water-detection confidence", st["caption"]))

    # ---------------- Before / after ----------------------------------
    comparison = row["comparison_json"]
    if comparison:
        try:
            comp = json.loads(comparison)
        except Exception:
            comp = None
        if comp:
            story.append(PageBreak())
            story.append(Paragraph("4. Change Detection (Before vs After)",
                                   st["h2"]))
            ct = Table([
                ["Water coverage - before event", f"{comp['water_before_pct']:.2f} %"],
                ["Water coverage - after event",  f"{comp['water_after_pct']:.2f} %"],
                ["Newly inundated area",          f"{comp['newly_flooded_pct']:.2f} %"],
            ], colWidths=[95 * mm, 45 * mm])
            ct.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.6),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, -1), PAPER),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.white),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ]))
            story.append(ct)
            story.append(Spacer(1, 3 * mm))

            chg = _fit_image(
                os.path.join(result_dir, comp.get("change_image", "")),
                120 * mm, 70 * mm)
            if chg:
                story.append(chg)
                story.append(Paragraph(
                    "Change map - blue denotes pre-existing water bodies, "
                    "red denotes newly flooded terrain", st["caption"]))

    # ---------------- Zone breakdown ----------------------------------
    try:
        regions = json.loads(row["regions_json"] or "[]")
    except Exception:
        regions = []

    if regions:
        story.append(Paragraph("5. Flood Zone Breakdown", st["h2"]))
        data = [["ZONE", "AREA (% OF FRAME)", "AREA (PX)", "CONFIDENCE",
                 "BOUNDING BOX (x1,y1,x2,y2)"]]
        for i, r in enumerate(regions[:10], start=1):
            data.append([f"Z{i}", f"{r['area_pct']:.2f}", f"{r['area_px']:,}",
                         f"{r['confidence'] * 100:.0f}%",
                         ", ".join(str(v) for v in r["bbox"])])

        zt = Table(data, colWidths=[16 * mm, 34 * mm, 26 * mm, 26 * mm, 60 * mm])
        zt.setStyle(TableStyle([
            ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",   (0, 0), (-1, -1), 7.6),
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PAPER]),
            ("GRID",       (0, 0), (-1, -1), 0.4, HAIRLINE),
            ("ALIGN",      (1, 1), (-2, -1), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(zt)
        story.append(Spacer(1, 4 * mm))

    # ---------------- Recommendations ---------------------------------
    try:
        recs = json.loads(row["recommendations"] or "[]")
    except Exception:
        recs = []

    if recs:
        story.append(Paragraph("6. Disaster Response Recommendations", st["h2"]))
        for i, rec in enumerate(recs, start=1):
            story.append(Paragraph(
                f"<font color='#1FA89A'><b>{i:02d}</b></font> &nbsp; {rec}",
                st["rec"]))
            story.append(Spacer(1, 1.6 * mm))
        story.append(Spacer(1, 4 * mm))

    # ---------------- Sign-off ----------------------------------------
    story.append(Paragraph("7. Verification", st["h2"]))
    sign = Table([
        ["Assessed by", "Reviewed by", "Approved by"],
        ["", "", ""],
        [analyst_name, "________________", "________________"],
    ], colWidths=[56 * mm, 56 * mm, 56 * mm], rowHeights=[6 * mm, 12 * mm, 6 * mm])
    sign.setStyle(TableStyle([
        ("FONTNAME",  (0, 0), (-1, 0), "Helvetica"),
        ("FONTSIZE",  (0, 0), (-1, -1), 7.8),
        ("TEXTCOLOR", (0, 0), (-1, 0), SLATE),
        ("FONTNAME",  (0, 2), (-1, 2), "Helvetica-Bold"),
        ("LINEABOVE", (0, 2), (-1, 2), 0.5, HAIRLINE),
        ("VALIGN",    (0, 0), (-1, -1), "BOTTOM"),
    ]))
    story.append(sign)

    doc.build(
        story,
        onFirstPage=lambda c, d: _page_furniture(c, d, row["severity"]),
        onLaterPages=lambda c, d: _page_furniture(c, d, row["severity"]))

    buf.seek(0)
    return buf
