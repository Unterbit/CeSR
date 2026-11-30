#!/usr/bin/env python3
"""Build CeSR's nine-page release report from a sealed analysis receipt.

This script only formats JSON supplied by the release coordinator. It does not
import the predictive engine, load TRAIN/TEST data, fit or evaluate models, or
alter a registered study. ReportLab is a report-building dependency only.

Layout draft, with pending-data panels and no invented performance numbers:
    python scripts/build_v15_report.py --draft

Final, after every study has sealed and finished evaluation:
    python scripts/build_v15_report.py --input reports/v15_validation/release_analysis.json

Render the final PDF with pdftoppm and inspect every page before delivery.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
import math
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
PAGE_W, PAGE_H = A4
MARGIN, BOTTOM = 45.0, 48.0
WIDTH = PAGE_W - MARGIN * 2
PAGES = 9
IVORY = colors.HexColor("#F5F5EE")
PAPER = colors.HexColor("#FFFEFA")
FOREST = colors.HexColor("#183C34")
GREEN = colors.HexColor("#2E6656")
INK = colors.HexColor("#21342E")
MUTED = colors.HexColor("#5D6E62")
LINE = colors.HexColor("#D7DFCE")
PALE = colors.HexColor("#E9EDDB")
LIME = colors.HexColor("#DCE8AE")
AMBER = colors.HexColor("#886127")
AMBER_BG = colors.HexColor("#F5ECD8")
RED = colors.HexColor("#9B5245")

FONT = "Helvetica"
BOLD = "Helvetica-Bold"
SERIF = "Times-Roman"
ITALIC = "Times-Italic"
MONO = "Courier"

SHORT_NAMES = {
    "ECGFiveDays": "ECG Five Days",
    "SwedishLeaf": "Swedish Leaf",
    "CricketX": "Cricket X",
    "SonyAIBORobotSurface2": "Sony Robot Surface 2",
    "Meat": "Meat",
    "WindTurbinePower": "Wind power",
    "NaturalGasPricesSentiment": "Natural gas",
}
METRICS = {
    "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
    "f1_macro": "Macro F1", "roc_auc": "ROC AUC",
    "average_precision": "Average precision", "recall": "Recall",
    "precision": "Precision", "f2": "F2", "rmse": "RMSE",
    "mae": "MAE", "r2": "R-squared", "log_loss": "Log loss",
}
PERCENT_METRICS = {"accuracy", "balanced_accuracy", "f1_macro", "recall", "precision", "f2"}
LOWER_METRICS = {"rmse", "mae", "log_loss"}


def register_fonts() -> None:
    """Embed available local fonts; keep a portable built-in fallback."""
    global FONT, BOLD, SERIF, ITALIC, MONO
    base = Path("/usr/share/fonts/truetype/noto")
    entries = {
        "CeSRSans": "NotoSans-Regular.ttf", "CeSRSansBold": "NotoSans-Bold.ttf",
        "CeSRSerif": "NotoSerif-Regular.ttf", "CeSRSerifItalic": "NotoSerif-Italic.ttf",
        "CeSRMono": "NotoMono-Regular.ttf",
    }
    if all((base / filename).is_file() for filename in entries.values()):
        for name, filename in entries.items():
            pdfmetrics.registerFont(TTFont(name, str(base / filename)))
        FONT, BOLD, SERIF, ITALIC, MONO = entries.keys()
        pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=BOLD, italic=FONT, boldItalic=BOLD)


def clean(value: Any) -> str:
    text = str(value)
    for char in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"):
        text = text.replace(char, "-")
    return text.replace("\u00a0", " ").replace("\u2192", " > ").replace("\u2026", "...")


def esc(value: Any) -> str:
    return html.escape(clean(value), quote=False)


def get(obj: Any, *paths: str, default: Any = None) -> Any:
    for path in paths:
        value = obj
        for bit in path.split("."):
            if not isinstance(value, dict) or bit not in value:
                value = None
                break
            value = value[bit]
        if value is not None:
            return value
    return default


def finite(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def num(value: Any, digits: int = 0) -> str:
    if not finite(value):
        return "Not reported"
    return f"{value:,.{digits}f}"


def score(value: Any, metric: str = "") -> str:
    if not finite(value):
        return "Not scored"
    if metric in PERCENT_METRICS:
        return f"{100 * value:.2f}%"
    return f"{value:,.7g}"


def short(value: Any) -> str:
    return SHORT_NAMES.get(str(value), clean(value))


def human(value: Any) -> str:
    return clean(value or "Not reported").replace("_", " ")


def raw_score(row: dict) -> Any:
    return get(row, "score", "v15_score", "selected_score")


def ref_met(row: dict, field: str = "score") -> bool | None:
    declared = row.get("reference_met")
    if isinstance(declared, bool):
        return declared
    current = get(row, field, "score", "v15_score")
    reference = row.get("reference_score")
    if not finite(current) or not finite(reference):
        return None
    lower = not row.get("higher_is_better", row.get("metric") not in LOWER_METRICS)
    return current <= reference if lower else current >= reference


def variant(row: dict) -> str:
    value = str(get(row, "variant", "variant_name", "policy", "_policy", "_label", "_study", default="Run"))
    key = value.lower()
    if "reference" in key:
        return "Reference arch."
    if "portfolio" in key:
        return "Fixed portfolio"
    if "legacy" in key:
        return "Legacy policy"
    if "coverage" in key:
        return "Coverage first"
    if "600" in key or "extended" in key:
        return "600 s budget"
    if "120" in key or "short" in key:
        return "120 s budget"
    return human(value)


def all_rows(data: dict) -> list[dict]:
    rows = []
    for study in data.get("studies", []):
        for item in study.get("rows", []):
            row = dict(item)
            row.update(_study=study.get("id", ""), _label=study.get("label", ""),
                       _policy=study.get("policy"), _budget=study.get("budget_s"))
            rows.append(row)
    return rows


def primary_rows(data: dict) -> list[dict]:
    return get(data, "primary.rows", default=[])


def primary_study_rows(data: dict) -> list[dict]:
    target = get(data, "primary.study_id", default="primary")
    for study in data.get("studies", []):
        if study.get("id") == target or study.get("id") == "primary":
            return study.get("rows", [])
    return []


class LayoutError(RuntimeError):
    pass


class Report:
    def __init__(self, path: Path, data: dict, *, draft: bool, analysis_hash: str | None):
        self.path, self.data, self.draft = path, data, draft
        self.analysis_hash = analysis_hash
        self.c = canvas.Canvas(str(path), pagesize=A4, pageCompression=1)
        self.c.setTitle("CeSR v0.15 - Model Studio and Validation")
        self.c.setAuthor("CeSR")
        self.c.setSubject("Development re-evaluation, search diagnostics and product verification")
        self.page = 0
        self.y = PAGE_H - MARGIN
        self.notes = []

    def paragraph(self, text: str, *, size: float = 9.2, leading: float | None = None,
                  color=INK, font: str | None = None, align=TA_LEFT) -> Paragraph:
        return Paragraph(text, ParagraphStyle("p", fontName=font or FONT,
                         fontSize=size, leading=leading or size * 1.48, textColor=color,
                         alignment=align, spaceAfter=0, splitLongWords=True,
                         allowWidows=0, allowOrphans=0))

    def ensure(self, height: float, name: str = "content") -> None:
        if self.y - height < BOTTOM:
            raise LayoutError(f"Page {self.page}: {name} needs {height:.1f} pt, "
                              f"but only {self.y - BOTTOM:.1f} pt remain. Shorten its input or layout.")

    def para(self, text: str, *, size: float = 9.2, leading: float | None = None,
             color=INK, font: str | None = None, gap: float = 10, x: float = MARGIN,
             width: float = WIDTH) -> float:
        item = self.paragraph(text, size=size, leading=leading, color=color, font=font)
        _, height = item.wrap(width, PAGE_H)
        self.ensure(height + gap, "paragraph")
        item.drawOn(self.c, x, self.y - height)
        self.y -= height + gap
        return height + gap

    def label(self, text: str, *, color=GREEN, size: float = 7.7, gap: float = 13) -> None:
        self.ensure(gap)
        self.c.saveState()
        obj = self.c.beginText(MARGIN, self.y)
        obj.setFont(BOLD, size)
        obj.setFillColor(color)
        obj.setCharSpace(1.6)
        obj.textLine(clean(text).upper())
        self.c.drawText(obj)
        self.c.restoreState()
        self.y -= gap

    def rule(self, gap: float = 16) -> None:
        self.ensure(gap)
        self.c.setStrokeColor(LINE)
        self.c.setLineWidth(.65)
        self.c.line(MARGIN, self.y, PAGE_W - MARGIN, self.y)
        self.y -= gap

    def subhead(self, text: str, *, gap: float = 8) -> None:
        self.para(esc(text), size=15, leading=20, font=SERIF, color=FOREST, gap=gap)

    def caption(self, text: str, *, gap: float = 10) -> None:
        self.para(text, size=7.5, leading=10.7, color=MUTED, gap=gap)

    def callout(self, title: str, body: str, *, warning: bool = False,
                size: float = 9.1, gap: float = 14) -> None:
        p = self.paragraph(f"<b>{esc(title)}</b><br/>{body}", size=size, leading=size * 1.5,
                           color=AMBER if warning else FOREST)
        _, h = p.wrap(WIDTH - 31, PAGE_H)
        height = h + 24
        self.ensure(height + gap, "callout")
        self.c.setFillColor(AMBER_BG if warning else PALE)
        self.c.roundRect(MARGIN, self.y - height, WIDTH, height, 6, stroke=0, fill=1)
        self.c.setFillColor(AMBER if warning else GREEN)
        self.c.rect(MARGIN, self.y - height + 9, 2.7, height - 18, stroke=0, fill=1)
        p.drawOn(self.c, MARGIN + 16, self.y - 12 - h)
        self.y -= height + gap

    def pending(self, subject: str) -> None:
        self.callout("Awaiting sealed analysis", f"{esc(subject)} will be populated from "
                     "<font name='Courier'>release_analysis.json</font> after every registered study "
                     "has sealed and completed evaluation. No demonstration scores are substituted.",
                     warning=True)

    def table(self, headers: list[str], rows: list[list[Any]], widths: list[float], *,
              size: float = 8.0, leading: float | None = None, pad: float = 6,
              gap: float = 13, right: tuple[int, ...] = (), max_height: float | None = None,
              markup: bool = False) -> None:
        if not rows:
            self.caption("No rows were supplied in the analysis receipt.")
            return
        widths = [w * WIDTH / sum(widths) for w in widths]
        cap = min(self.y - BOTTOM - gap, max_height or PAGE_H)
        chosen = None
        for font_size in (size, size - .25, size - .5, size - .75):
            if font_size < 7:
                break
            line_height = (leading or size * 1.38) * font_size / size
            head = [self.paragraph(esc(x), size=7.4, leading=10.1, color=PAPER,
                                   font=BOLD, align=TA_RIGHT if i in right else TA_LEFT)
                    for i, x in enumerate(headers)]
            body = [[self.paragraph(str(x) if markup else esc(x), size=font_size,
                                    leading=line_height, align=TA_RIGHT if i in right else TA_LEFT)
                     for i, x in enumerate(row)] for row in rows]
            t = Table([head, *body], colWidths=widths, hAlign="LEFT", repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), FOREST),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), pad),
                ("RIGHTPADDING", (0, 0), (-1, -1), pad),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
                ("TOPPADDING", (0, 1), (-1, -1), pad),
                ("BOTTOMPADDING", (0, 1), (-1, -1), pad),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PAPER, IVORY]),
                ("LINEBELOW", (0, 1), (-1, -1), .35, LINE),
            ]))
            _, height = t.wrap(WIDTH, PAGE_H)
            if height <= cap:
                chosen = (t, height)
                break
        if chosen is None:
            raise LayoutError(f"Page {self.page}: table of {len(rows)} rows exceeds {cap:.1f} pt.")
        t, height = chosen
        t.drawOn(self.c, MARGIN, self.y - height)
        self.y -= height + gap

    def bullets(self, rows: list[str], *, size: float = 9.1, gap: float = 7) -> None:
        for i, text in enumerate(rows, 1):
            self.para(f"<font color='#2E6656'><b>{i:02d}</b></font>  {text}", size=size, gap=gap)

    def footer(self) -> None:
        self.c.setStrokeColor(LINE)
        self.c.setLineWidth(.65)
        self.c.line(MARGIN, 35, PAGE_W - MARGIN, 35)
        self.c.setFillColor(MUTED)
        self.c.setFont(FONT, 7.0)
        self.c.drawString(MARGIN, 22, "CeSR  /  MODEL STUDIO  /  DEVELOPMENT RE-EVALUATION")
        self.c.setFont(MONO, 7.5)
        self.c.drawRightString(PAGE_W - MARGIN, 22, f"{self.page:02d} / {PAGES:02d}")

    def start(self, label: str, title: str, intro: str = "") -> None:
        if self.page:
            self.footer()
            self.c.showPage()
        self.page += 1
        self.c.setFillColor(IVORY)
        self.c.rect(0, 0, PAGE_W, PAGE_H, fill=1, stroke=0)
        self.c.setFillColor(FOREST)
        self.c.setFont(SERIF, 21)
        self.c.drawString(MARGIN, PAGE_H - 37, "CeSR")
        self.c.setFont(FONT, 7.8)
        self.c.setFillColor(MUTED)
        self.c.drawRightString(PAGE_W - MARGIN, PAGE_H - 34,
                               "DRAFT / RESULTS PENDING" if self.draft else "v0.15 / VALIDATION & DIAGNOSTICS")
        self.y = PAGE_H - 77
        self.label(label)
        self.para(esc(title), size=28, leading=34, color=FOREST, font=SERIF, gap=13)
        if intro:
            self.para(intro, size=9.5, leading=14.8, color=MUTED, gap=17)

    def finish(self) -> None:
        if self.page != PAGES:
            raise RuntimeError(f"Expected {PAGES} pages; built {self.page}.")
        self.footer()
        self.c.save()


def page_overview(r: Report) -> None:
    data = r.data
    r.start("THE RELEASE", "A clearer path from intent\nto a model you can inspect.")
    r.para("<b>CeSR v0.15</b> combines a connected Model Studio interface with backend audits "
           "that distinguish candidate capability, search opportunity and selection error. "
           "This report records what was delivered, what was measured, and what the evidence can support.",
           size=11, leading=17, gap=20)
    r.callout("The central question", "Does the model selected from TRAIN data match or exceed the declared "
              "reference on the same labelled evaluation task? Exporting a model and installing the reference "
              "architecture are necessary checks; neither establishes predictive parity.")
    primary = primary_rows(data)
    fits = all_rows(data)
    cards = [(f"{sum(ref_met(x, 'v15_score') is True for x in primary)} / {len(primary)}" if primary else "Pending",
              "primary reference targets reached"),
             (str(len(fits)) if fits else "Pending", "registered fit outcomes in this report"),
             ("1", "evaluation seed; development data")]
    card_w = (WIDTH - 18) / 3
    h = 98
    r.ensure(h + 22)
    for i, (value, label) in enumerate(cards):
        x = MARGIN + i * (card_w + 9)
        r.c.setFillColor(PAPER)
        r.c.setStrokeColor(LINE)
        r.c.roundRect(x, r.y - h, card_w, h, 6, stroke=1, fill=1)
        r.c.setFillColor(GREEN)
        r.c.setFont(SERIF, 29)
        r.c.drawString(x + 14, r.y - 36, value)
        p = r.paragraph(esc(label), size=8.5, leading=12.4, color=MUTED)
        _, ph = p.wrap(card_w - 28, h)
        p.drawOn(r.c, x + 14, r.y - 51 - ph)
    r.y -= h + 22
    hits = sum(ref_met(x, "v15_score") is True for x in primary)
    headline = "Reference consistency is still unmet." if primary and hits < len(primary) else get(data, "summary.headline")
    if headline:
        r.subhead(str(headline))
    findings = []
    if primary:
        summary = data.get("summary", {})
        comparison = [get(summary, key) for key in ("improved_vs_v14", "tied_vs_v14", "regressed_vs_v14")]
        first = f"The primary study reached {hits} of {len(primary)} reference targets."
        if finite(summary.get("v14_reference_met")):
            first += f" v0.14 reached {summary['v14_reference_met']} of {len(primary)}."
        if all(finite(v) for v in comparison):
            first += f" Against v0.14, {comparison[0]} tasks improved, {comparison[1]} tied and {comparison[2]} regressed."
        findings.append(first)
        meat = next((x for x in primary if x.get("dataset") == "Meat"), None)
        if meat and finite(meat.get("v15_score")) and finite(meat.get("v14_score")) and meat["v15_score"] < meat["v14_score"]:
            text = f"Meat regressed from {score(meat['v14_score'], 'accuracy')} to {score(meat['v15_score'], 'accuracy')}."
            retained = get(meat, "selector_regret.best_audit_score")
            if finite(retained):
                text += f" A retained alternative scored {score(retained, 'accuracy')}; this TEST observation did not replace the TRAIN-CV choice."
            findings.append(text)
        wind = next((x for x in primary if x.get("dataset") == "WindTurbinePower"), None)
        if wind and all(finite(wind.get(k)) for k in ("v15_score", "v14_score", "reference_score")):
            findings.append(f"Wind RMSE changed from {score(wind['v14_score'])} to {score(wind['v15_score'])}, "
                            f"against a reference of {score(wind['reference_score'])}. Better results on one task do not establish consistency.")
    else:
        findings = get(data, "summary.findings", default=[])[:3]
    if findings:
        r.bullets([esc(x) for x in findings], size=9.1, gap=8)
    elif r.draft:
        r.pending("The release verdict and measured findings")
    r.callout("Read the scope with the scores", "This is a <b>development re-evaluation</b> on public tasks "
              "already exposed during prior CeSR development, using one seed. Reference adapters use default "
              "architectures, not verified original publication recipes. There is <b>no universal-parity guarantee</b>.",
              warning=True, size=9.0)
    r.caption("Report map: product and audits (2), protocol (3), primary scores (4), policy/budget diagnostics (5), "
              "coverage and regret (6), error analysis (7), verification and limits (8), launch and evidence (9).")


def page_product(r: Report) -> None:
    r.start("01 / THE DELIVERED PRODUCT", "More feedback. More inspectable decisions.",
            "The interface and backend work together: the user can correct the interpretation before training, "
            "then inspect the evidence behind the delivered model.")
    rows = [
        ["Understand the request", "Data preview, target/type/metric controls, group and time roles, "
         "assumptions, missing choices and per-field interpretation evidence.",
         "A reviewed, versioned plan gates training."],
        ["Spend search time deliberately", "Coverage-first scheduling, common validation folds, bounded "
         "trials and comparison with the legacy allocation policy.",
         "Report what was attempted, completed or excluded."],
        ["Select an eligible model", "Completed full validation and successful export are required. "
         "Declared latency/size constraints remain constraints.",
         "Strict objective selection; no blended accuracy/runtime score."],
        ["Explain the bottleneck", "Separate architecture/dependency coverage, unattempted shortlist "
         "entries, timeouts, stopping causes and retrospective selector regret.",
         "Unknown performance stays unknown."],
        ["Deliver and evaluate", "Download the fitted model and report, apply preprocessing to new rows, "
         "and score a frozen model on a supplied labelled file.",
         "Selection CV, external-file scores and overlap warnings stay separate."],
    ]
    r.table(["User need", "Delivered behavior", "Observable safeguard"], rows, [111, 245, 149], size=8.6, pad=8)
    r.subhead("A consistent studio workflow")
    r.para("<b>Data and goal</b> > <b>Review the plan</b> > <b>Train and compare</b> > <b>Selected model</b>. "
           "Experiment history, predictions, search audits and guidance remain available through persistent navigation. "
           "The interface uses warm ivory, forest accents, clear hierarchy, responsive layouts and authored local SVGs.")
    r.callout("Feedback reflects actual state", "The running view consumes real pipeline, fold-score and trial-score "
              "events. Its best score excludes completed candidates that violate declared constraints. "
              "Screening scores are labelled preliminary, and elapsed budget is not presented as a completion forecast.")
    r.para("The product requires no frontend build, remote fonts, paid model API or hosted language model. "
           "The control plane remains Python; a large registry of pipeline templates is not a pretrained universal "
           "model recommender or proof that every relevant methodology is present.", size=9.0)
    r.caption("Sources: static/; docs/FRONTEND_V15.md; docs/API_V15.md; docs/AUDIT_GUIDE_V15.md; "
              "paretosignal/automl/engine.py and audits.py.")


def page_protocol(r: Report) -> None:
    r.start("02 / THE EVALUATION BOUNDARY", "Freeze first. Evaluate second.",
            "Seven public tasks, 21 registered fits across three studies, one seed (42). "
            "Repeated executions on the same tasks are not additional independent datasets or seed replications.")
    rows = [
        ["Register", "Freeze dataset identities and provenance, metric, candidate restrictions, resource limits, "
         "source and environment before training."],
        ["Train", "Use TRAIN only for validation, tuning and the deployed choice. Preserve terminal failures and "
         "saved candidate artifacts."],
        ["Seal all studies", "Require every registered outcome to be terminal. Hash receipts and artifacts. "
         "No study opens TEST before all three studies have sealed."],
        ["Evaluate frozen artifacts", "Score the unchanged delivered model and the registered diagnostic candidates. "
         "Do not retrain, retry failed fits or replace the delivered model using TEST."],
        ["Report separately", "Keep delivered-model performance, requested reference performance and the "
         "retrospective best observed candidate distinct."],
    ]
    r.table(["Boundary", "Registered operation"], rows, [117, 388], size=8.5, pad=7)
    r.subhead("Actual registered compute limits")
    limits = [
        ["Primary coverage first", "7", "120 s", "60 s", "40"],
        ["Diagnostic legacy / coverage", "3 each", "120 s", "60 s", "40"],
        ["Diagnostic fixed portfolio", "3", "360 s", "350 s", "30"],
        ["Diagnostic reference architecture", "3", "360 s", "350 s", "30"],
        ["Wind short / extended budget", "1 each", "120 / 600 s", "180 s", "200"],
    ]
    r.table(["Variant", "Fits", "Shared time", "Trial ceiling", "Config. cap"], limits,
            [229, 45, 80, 78, 73], size=8.2, pad=6, right=(1, 2, 3, 4))
    r.caption("All runs: 3 folds, one requested numerical worker thread, 3,072 MiB process-tree memory allowance, "
              "at most two simultaneous fits. A trial is always bounded by the remaining shared search time. "
              "Summed per-run wall times are not orchestration elapsed time. The primary 120-second study "
              "does not benchmark the Studio's default 600-second Thorough preset.")
    r.callout("These are bounded diagnostics", "The fixed portfolio's 360-second total allowance cannot ensure "
              "that every requested candidate completes. The reference variant is reference-informed. "
              "Its defaults verify an architecture path, not fidelity to every original preprocessing, "
              "hyperparameter, seed and software-version choice.", warning=True, size=8.8)
    r.caption("Sources: docs/AUDIT_GUIDE_V15.md; reports/v15_validation/{primary,diagnostics,wind_budget}/protocol.json; "
              "orchestration_protocol.json and all_studies_sealed.json.", gap=0)


def page_primary(r: Report) -> None:
    r.start("03 / THE PRIMARY COMPARISON", "The reference requirement, task by task.",
            "The primary v0.15 runs receive 120 seconds each. Historical v0.14 scores are context; "
            "they are not a same-version policy ablation or an exact recreation of historical runtime conditions.")
    items = primary_rows(r.data)
    if not items:
        r.pending("The seven-task v0.15 / v0.14 / reference score table")
    else:
        rows = []
        for item in items:
            method = item.get("reference_method") or "Reference method not reported"
            tied_methods = [x.strip() for x in method.split(";") if x.strip()]
            if len(tied_methods) > 3:
                method = f"{len(tied_methods)} methods tied at the reference"
            source_id = "classification" if item.get("task") == "classification" else "regression"
            cite = f" [{source_id}]" if any(s.get("id") == source_id for s in r.data.get("sources", [])) else ""
            name = f"<b>{esc(short(item.get('dataset')))}</b><br/><font size='7.2'>{esc(method + cite)}</font>"
            met = ref_met(item, "v15_score")
            status = "Reached" if met is True else "Below" if met is False else human(item.get("status", "Not scored"))
            shade = "#2E6656" if met else "#9B5245"
            rows.append([name, esc(METRICS.get(item.get("metric"), item.get("metric", ""))),
                         f"<b>{esc(score(item.get('v15_score'), item.get('metric', '')))}</b>",
                         esc(score(item.get("v14_score"), item.get("metric", ""))),
                         esc(score(item.get("reference_score"), item.get("metric", ""))),
                         f"<font color='{shade}'>{esc(status)}</font>"])
        r.table(["Task / reference", "Metric", "v0.15", "v0.14", "Reference", "v0.15 target"], rows,
                [155, 48, 76, 76, 78, 72], size=8.1, pad=6, right=(2, 3, 4), markup=True)
        r.caption("Accuracy: higher is better. RMSE: lower is better. Targets use the raw point scores; "
                  "display rounding does not decide parity. Reaching a scalar target does not establish "
                  "statistical equivalence to the reference method.")
        r.subhead("The delivered TRAIN-CV choices")
        r.table(["Task", "Selected model", "Selection CV"],
                [[short(x.get("dataset")), x.get("selected_model") or "Not reported",
                  score(x.get("selection_cv"), x.get("metric", ""))] for x in items],
                [130, 293, 82], size=7.8, pad=4, right=(2,), gap=9)
        r.caption("Selection CV helped choose the model and is not independent evidence. Failed outcomes remain in the "
                  "declared denominator. All tied reference-method names are retained in the machine-readable analysis.", gap=7)
    r.caption("Source: release_analysis.json primary rows, with frozen-study, historical v0.14 and archived-comparator provenance.", gap=0)


def page_policy(r: Report) -> None:
    r.start("04 / POLICY AND BUDGET", "What changes when the search changes?",
            "The same-version legacy versus coverage-first comparison compares allocation policies under "
            "matched declared limits. Fixed-portfolio and reference runs use larger budgets and answer different questions.")
    items = [x for x in all_rows(r.data) if "diagnostic" in str(x.get("_study", "")).lower()]
    if not items:
        r.pending("The three-task matched-policy and bounded-portfolio diagnostics")
    else:
        rows = []
        for x in items:
            budget = get(x, "budget_s", "settings.time_budget_s", "audit.budget.allowed_s", "_budget")
            elapsed = get(x, "elapsed_s", "wall_s")
            met = ref_met(x)
            outcome = ("Not complete" if x.get("status") == "reference_not_completed"
                       else human(x.get("status")) if x.get("status") not in (None, "complete")
                       else "Reached" if met is True else "Below" if met is False else "Not scored")
            rows.append([short(x.get("dataset")), variant(x), num(budget), score(raw_score(x), x.get("metric", "")),
                         outcome, num(elapsed, 1)])
        r.table(["Task", "Variant", "Budget s", "Frozen score", "Outcome", "Run wall s"], rows,
                [112, 114, 60, 90, 64, 65], size=7.9, pad=5, right=(2, 3, 5))
    r.caption("Numeric scores are completed frozen evaluations; an uncompleted requested reference has no reproduction score. "
              "Legacy uses v0.15 code and registry with the legacy allocation policy. It does not reconstruct "
              "the complete v0.14 release. A reference-architecture score belongs to the frozen requested "
              "reference candidate when it completes; a fallback baseline is not reference reproduction.")
    r.subhead("Wind power: a longer shared allowance")
    wind = [x for x in all_rows(r.data) if "wind_budget" in str(x.get("_study", "")).lower()]
    if wind:
        r.table(["Budget", "Frozen RMSE", "Full CV", "Status", "Stopping reason"],
                [[f"{num(get(x, 'budget_s', 'settings.time_budget_s', 'audit.budget.allowed_s', '_budget'))} s",
                  score(raw_score(x), "rmse"),
                  num(get(x, "audit.coverage.full_cv_unique")),
                  human(x.get("status")),
                  human(get(x, "audit.budget.stopping_reason"))] for x in wind],
                [70, 85, 65, 77, 208], size=8.1, pad=6, right=(0, 1, 2))
    else:
        r.pending("The 120- versus 600-second Wind budget comparison")
    r.callout("How to interpret a difference", "A larger time budget can expose more candidates or tuning opportunities; "
              "it does not guarantee an improved selected score. A one-seed operational comparison cannot separate "
              "all effects of data, scheduling, hardware load and stochastic fitting. Read coverage and completion "
              "alongside the score.", size=8.7)
    r.caption("Sources: diagnostics and wind_budget frozen study summaries and protocols. "
              "Budget settings and wall-time scope are recorded with each run.", gap=0)


def page_coverage(r: Report) -> None:
    r.start("05 / COVERAGE AND SELECTION", "Locate the loss of opportunity.",
            "Counts below are distinct pipeline IDs within each run. They are not counts of new algorithms, "
            "and summing them would count the same pipeline again across tasks and variants.")
    items = all_rows(r.data)
    if not items:
        r.pending("Attempt, completion, timeout and selector-regret diagnostics for all registered fits")
    else:
        rows = []
        for x in items:
            coverage = get(x, "audit.coverage", default={})
            regret = get(x, "selector_regret.value", "audit.selection.test_selector_regret")
            reg = f"{regret:.4g}" if finite(regret) else "n/a"
            title = "Primary" if x.get("_study") == get(r.data, "primary.study_id", default="primary") else variant(x)
            if "wind_budget" in str(x.get("_study", "")):
                title = f"Wind {num(get(x, 'budget_s', 'settings.time_budget_s', 'audit.budget.allowed_s', '_budget'))} s"
            rows.append([title, short(x.get("dataset")), num(get(coverage, "compatible", "available")),
                         num(get(coverage, "attempted_unique", "attempted")),
                         num(get(coverage, "full_cv_unique", "completed")),
                         num(get(x, "audit.failures.timeouts")), reg])
        r.table(["Variant", "Task", "Avail.", "Tried", "Full CV", "Timeouts", "Regret"], rows,
                [88, 119, 48, 45, 52, 58, 65], size=7.6, leading=9.5, pad=4,
                right=(2, 3, 4, 5, 6))
        reasons = Counter(get(x, "audit.budget.stopping_reason") for x in items
                          if get(x, "audit.budget.stopping_reason"))
        if reasons:
            r.caption("Recorded stops: " + "; ".join(f"{esc(human(k))}: {v}" for k, v in reasons.items()) + ".")
    r.callout("Regret is a retrospective diagnostic", "It compares the frozen TRAIN-CV choice with the best evaluated "
              "member of a frozen finite candidate pool under the declared loss direction. It is not used to "
              "replace the delivered model. That retrospectively best candidate has a TEST-selection advantage; "
              "it is not an unbiased deployable selector. Reference variants restrict the pool to requested "
              "reference recipes. Unmeasured regret is shown as n/a.", size=8.4)
    regret_count = len(get(r.data, "summary.primary_selector_regret_tasks", default=[]))
    if items:
        r.caption(f"In the primary study, {regret_count} of 7 runs had a better-scoring retained TEST candidate. "
                  "This observation does not change the deployed choice.")
    r.caption("Full CV requires complete validation and export evidence. Trial/configuration counts may exceed "
              "distinct pipeline counts. Regret uses raw metric loss (accuracy fractions or target-unit RMSE), "
              "so values are not comparable across tasks. An unavailable entry can be recorded without fitting. A timeout does "
              "not establish how well its interrupted model would have performed. "
              "Sources: run audit coverage, failures, budget and selection fields.", gap=0)


def page_errors(r: Report) -> None:
    r.start("06 / ERROR ANALYSIS", "Which predictions fail, and how?",
            "These summaries describe frozen primary-model predictions. They localize error patterns; "
            "they do not prove a causal failure mechanism or authorize another choice on the same TEST outcomes.")
    rows = primary_study_rows(r.data)
    if not rows:
        rows = primary_rows(r.data)
    classification = [x for x in rows if get(x, "error_analysis.per_class")]
    regression = [x for x in rows if finite(get(x, "error_analysis.rmse"))]
    r.subhead("Classification: error concentration across classes")
    if classification:
        table = []
        for x in classification:
            analysis = x["error_analysis"]
            supported = [v for v in analysis.get("per_class", []) if finite(v.get("recall"))]
            worst = min(supported, key=lambda v: v["recall"]) if supported else None
            confusion = next(iter(analysis.get("largest_confusions", [])), None)
            weakest = f"{worst['label']}: {score(worst['recall'], 'recall')}" if worst else "Not reported"
            top = f"{confusion['actual']} > {confusion['predicted']} ({confusion['count']})" if confusion else "None recorded"
            table.append([short(x.get("dataset")), f"{num(analysis.get('errors'))} / {num(analysis.get('n_rows'))}",
                          weakest, top])
        r.table(["Task", "Errors / rows", "Lowest class recall", "Largest confusion (count)"],
                table, [122, 85, 137, 161], size=8.1, pad=7)
        r.caption("Lowest recall is descriptive and may depend on small class support. Classes with no evaluation "
                  "examples have no defined recall and are omitted from that comparison. The complete matrix, "
                  "support counts and case indices remain in the error-analysis evidence.")
    else:
        r.pending("Primary classification errors, recalls and confusion counts")
    r.subhead("Regression: magnitude, bias and the difficult tail")
    if regression:
        table = []
        for x in regression:
            a = x["error_analysis"]
            tail = a.get("worst_decile_squared_error_share")
            table.append([short(x.get("dataset")), score(a.get("rmse")), score(a.get("mae")),
                          score(a.get("bias")), score(a.get("p90_absolute_error")),
                          f"{tail * 100:.1f}%" if finite(tail) else "Not reported"])
        r.table(["Task", "RMSE", "MAE", "Bias", "P90 abs. error", "Worst 10% share"], table,
                [105, 75, 75, 73, 94, 83], size=8.0, pad=6, right=(1, 2, 3, 4, 5))
        r.caption("Bias = prediction minus actual, averaged over rows. P90 is the 90th percentile absolute error. "
                  "The last column is the share of total squared error attributable to the worst decile of rows, "
                  "not a percentage of incorrect predictions.")
    else:
        r.pending("Primary regression residual and tail summaries")
    alternatives = []
    for name in ("Meat", "SwedishLeaf", "SonyAIBORobotSurface2"):
        item = next((x for x in primary_rows(r.data) if x.get("dataset") == name), None)
        if not item:
            continue
        delivered, retained = item.get("v15_score"), get(item, "selector_regret.best_audit_score")
        if not finite(delivered) or not finite(retained) or retained <= delivered:
            continue
        line = f"<b>{esc(short(name))}:</b> selected {score(delivered, 'accuracy')}; retained alternative {score(retained, 'accuracy')}"
        if name == "Meat" and finite(item.get("v14_score")):
            line += f"; v0.14 {score(item['v14_score'], 'accuracy')}"
        elif finite(item.get("reference_score")):
            line += f"; reference {score(item['reference_score'], 'accuracy')}"
        alternatives.append(line + ".")
    if alternatives:
        meat_regressed = any(x.get("dataset") == "Meat" and finite(x.get("v15_score"))
                             and finite(x.get("v14_score")) and x["v15_score"] < x["v14_score"]
                             for x in primary_rows(r.data))
        r.callout("Better completed alternatives expose a selection shortfall",
                  "<br/>".join(alternatives) + "<br/>These are retrospective TEST comparisons, not replacement winners. "
                  "The next selection improvement needs a TRAIN-based signal and new evaluation evidence."
                  + (" The Meat regression remains part of the release result." if meat_regressed else ""),
                  warning=True, size=8.7)
    else:
        r.callout("Why a good mean score can still hide a problem", "A weak class can be obscured by overall accuracy. "
                  "A few large residuals can dominate RMSE. Follow-up work should predeclare the relevant class, "
                  "group or operating range and evaluate on new held-out evidence. Adjusting the method after "
                  "reading these results makes this set part of development.", size=9.0)
    r.caption("Source: actual audits.error_analysis outputs from frozen primary predictions. "
              "Row-level case indices and full confusion/residual details are in the study JSON. "
              "No confidence interval is treated as proof of method equivalence.", gap=0)


def page_verification(r: Report) -> None:
    r.start("07 / VERIFICATION AND LIMITS", "What was checked - and what was not.",
            "Software execution evidence and public predictive performance answer different questions. "
            "Test sessions listed here can overlap; their pass counts must not be added into a new total.")
    validation = r.data.get("validation", {})
    suites = validation.get("suites", [])
    if suites:
        rows = []
        brief_scopes = {
            "Full regression suite": "Broad suite before final affected fixes; contains overlapping checks.",
            "Search policy and reference adapters": "Scheduling, resources, eligibility and adapter contracts.",
            "Six optional backend execution checks": "Reduced configurations; integration and export/reload prediction parity.",
            "Final audit protocol checks": "Freeze/seal integrity, failed-reference accounting and error analysis.",
            "Final Studio API checks": "API workflow, interpretation and malformed-input boundaries.",
        }
        for suite in suites:
            parts = []
            for key, label in [("passed", "passed"), ("failed", "failed"), ("skipped", "skipped"), ("deselected", "deselected")]:
                if finite(suite.get(key)) and (suite[key] or key in {"passed", "failed"}):
                    parts.append(f"{num(suite[key])} {label}")
            rows.append([suite.get("name", "Test session"), "; ".join(parts) or "See receipt",
                         brief_scopes.get(suite.get("name"), suite.get("scope", "See receipt"))])
        r.table(["Recorded session", "Outcome", "Scope"], rows, [129, 145, 231], size=8.2, pad=6)
    elif r.draft:
        r.pending("Final software verification receipts")
    checks = [
        ["Actual API workflow", human(get(validation, "api_workflow.status", default="Not reported")),
         "Generated-data train/export/predict/evaluate workflow; overlap warnings verified. Not a benchmark."],
        ["Frontend DOM workflow", f"{num(get(validation, 'dom.checks', 'dom.passed'))} checks" if finite(get(validation, "dom.checks", "dom.passed")) else "Not reported",
         "Actual API receipts and controlled UI cases, including backend classification error output without fitting."],
        ["Specialist adapters", f"{num(get(validation, 'specialist_adapters.passed'))} execution checks" if finite(get(validation, "specialist_adapters.passed")) else "Not reported",
         "Reduced configurations verify integration only; they do not establish published accuracy."],
        ["Live browser / native Windows", "Unavailable / unverified",
         "DOM execution and launcher review do not verify live browser layout or native Windows execution."],
    ]
    r.table(["Evidence", "Recorded result", "Interpretation"], checks, [128, 115, 262], size=8.0, pad=6)
    r.subhead("Limits that remain material")
    r.bullets([
        "<b>Previously exposed public tasks, one seed.</b> This release does not establish fresh blind generalization or run-to-run stability.",
        "<b>Architecture defaults are not original recipes.</b> Exact preprocessing, parameter, software and repetition choices remain unverified unless a source says otherwise.",
        "<b>Finite search under resource limits.</b> Missing methods, timeouts and unfinished trials leave unknown outcomes; a larger catalogue alone cannot guarantee a better model.",
        "<b>Reference parity remains empirical.</b> Matching a point score on these tasks is neither universal parity nor statistical equivalence across future tasks.",
    ], size=8.7, gap=7)
    r.caption("Broad suite: 320 passed, 1 skipped, 11 deselected, before final fixes. Later focused sessions overlap; "
              "counts are not additive. Specialist checks prove integration only. "
              "Sources: validation XML and tests/ui/check_frontend.mjs.", gap=0)


def page_evidence(r: Report) -> None:
    r.start("08 / USE AND REPRODUCE", "Start locally. Keep the evidence.",
            "Run from the extracted project folder in the CeSR environment. The Model Studio uses a local "
            "FastAPI service and opens at http://127.0.0.1:8765.")
    commands = get(r.data, "launch.commands", default=["python app.py", "python app.py --no-browser --port 8765"])
    command_text = "<br/>".join(esc(x) for x in commands)
    r.callout("Launch the studio", f"<font name='{MONO}' size='8.6'>{command_text}</font>", size=9)
    r.para("Upload labelled data, describe the prediction, review the interpretation and validation split, then train. "
           "Download the fitted model, predict on new rows and evaluate with separate labelled data. "
           "Keep the terminal open while using the local app.", size=8.5, gap=10)
    r.subhead("Evidence file map")
    evidence = r.data.get("evidence") or [
        {"path": "reports/v15_validation/release_analysis.json", "purpose": "Consolidated measured results and report input."},
        {"path": "reports/v15_validation/{primary,diagnostics,wind_budget}/", "purpose": "Protocols, terminal outcomes, seals, frozen artifacts and evaluation summaries."},
        {"path": "docs/AUDIT_GUIDE_V15.md", "purpose": "Protocol, field meanings and reproduction boundaries."},
        {"path": "docs/FRONTEND_V15.md; tests/ui/", "purpose": "Interface behavior, DOM checks and visual verification limits."},
        {"path": "reports/v15_validation/product_workflow/", "purpose": "Actual API inspection, training, prediction and evaluation receipts."},
    ]
    r.table(["Relative path", "What it supports"],
            [[x.get("path", "").replace("reports/v15_validation/", "BASE/"), x.get("purpose", "")]
             for x in evidence], [252, 253], size=7.3, pad=4, gap=7)
    r.caption("BASE = reports/v15_validation/. All paths are relative to the release project. "
              "Large retained model artifacts are supplied in the separate audit evidence archive.", gap=8)
    r.subhead("Publication and dataset sources")
    sources = r.data.get("sources", [])
    if sources:
        for source in sources:
            ident = str(source.get("id", "Source"))
            title = source.get("title", "")
            url = source.get("url") or (f"https://doi.org/{source['doi']}" if source.get("doi") else "")
            line = f"<b>[{esc(ident)}]</b> {esc(title)}"
            if url:
                line += f"<br/><link href='{html.escape(url, quote=True)}' color='#2E6656'>{esc(url)}</link>"
            if source.get("note"):
                line += f"<br/>{esc(source['note'])}"
            r.para(line, size=7.35, leading=10.2, gap=6)
    elif r.draft:
        r.caption("Publication URLs and DOIs will be supplied by the sealed release analysis. "
                  "No unverified reference attribution is added to the draft.")
    else:
        r.caption("Consult the source entries in release_analysis.json and the frozen study protocols; "
                  "no publication URL was supplied to this report builder.")
    if r.analysis_hash:
        r.caption(f"Report input SHA-256: <font name='{MONO}' size='6.8'>{r.analysis_hash}</font>", gap=3)


def validate_final(data: dict) -> None:
    meta = data.get("meta", {})
    if meta.get("all_studies_sealed") is not True or meta.get("evaluation_complete") is not True:
        raise ValueError("Final report requires meta.all_studies_sealed=true and meta.evaluation_complete=true. "
                         "Use --draft while the studies are pending.")
    rows = primary_rows(data)
    if len(rows) != 7 or len({x.get("dataset") for x in rows}) != 7:
        raise ValueError("Final report requires the seven distinct declared primary task rows, including failures.")
    if any(not row.get("metric") for row in rows):
        raise ValueError("Each primary row must name its metric.")
    if len(data.get("studies", [])) != 3 or len(all_rows(data)) != 21:
        raise ValueError("Final report requires the three registered studies and all 21 terminal fit outcomes.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "reports/v15_validation/release_analysis.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--draft", action="store_true", help="Allow missing pending analysis; prominently mark every page as a draft.")
    args = parser.parse_args()
    if args.input.is_file():
        raw = args.input.read_bytes()
        data = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
    elif args.draft:
        data, digest = {}, None
    else:
        parser.error(f"Missing sealed analysis: {args.input}. Use --draft while results are pending.")
    if not args.draft:
        validate_final(data)
    output = args.output or (ROOT / ("tmp/pdfs/CeSR_v0_15_Report_DRAFT.pdf" if args.draft
                                    else "output/pdf/CeSR_v0_15_Model_Studio_Validation.pdf"))
    output.parent.mkdir(parents=True, exist_ok=True)
    register_fonts()
    report = Report(output, data, draft=args.draft, analysis_hash=digest)
    for build in (page_overview, page_product, page_protocol, page_primary, page_policy,
                  page_coverage, page_errors, page_verification, page_evidence):
        build(report)
    report.finish()
    print(json.dumps({"output": str(output), "pages": PAGES, "draft": args.draft,
                      "analysis_sha256": digest, "predictive_engine_imported": False,
                      "train_or_test_data_read": False}, indent=2))


if __name__ == "__main__":
    main()
