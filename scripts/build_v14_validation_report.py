#!/usr/bin/env python3
"""Build the eight-page CeSR v0.14 guide from completed, recorded evidence.

This reporting script does not import the predictive engine, fit models, read
TRAIN/TEST arrays, or change the frozen benchmark. It requires ReportLab.

Example, after the public protocol and final test run have completed:
    python scripts/build_v14_validation_report.py --output CeSR_v0_14_Guide_and_Validation.pdf

Use --draft only for layout work. Missing results are displayed as pending;
no demonstration or invented metrics are substituted for public outcomes.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import hashlib
import html
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
PAGE_W, PAGE_H = A4
MARGIN = 43.0
WIDTH = PAGE_W - 2 * MARGIN
BOTTOM = 47.0
NAVY = colors.HexColor("#173447")
TEAL = colors.HexColor("#087E85")
INK = colors.HexColor("#223642")
MUTED = colors.HexColor("#5D6B74")
PALE = colors.HexColor("#EFF5F6")
LINE = colors.HexColor("#D6E0E4")
AMBER = colors.HexColor("#976119")
RED = colors.HexColor("#A04A47")
WHITE = colors.white


def clean(value):
    text = str(value)
    for char in ("\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212"):
        text = text.replace(char, "-")
    return text.replace("\u00a0", " ")


def esc(value):
    return html.escape(clean(value), quote=False)


def number(value):
    if value is None or value == "":
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def fmt(value, digits=3):
    value = number(value)
    return "-" if value is None else f"{value:.{digits}g}"


def pct(value, digits=1):
    value = number(value)
    return "-" if value is None else f"{100*value:.{digits}f}%"


def score(value, metric):
    return pct(value, 2) if metric == "accuracy" else fmt(value, 5)


def label(name):
    return {
        "ECGFiveDays": "ECGFiveDays",
        "SwedishLeaf": "SwedishLeaf",
        "CricketX": "CricketX",
        "SonyAIBORobotSurface2": "SonyAIBO<br/>RobotSurface2",
        "Meat": "Meat",
        "WindTurbinePower": "WindTurbine<br/>Power",
        "NaturalGasPricesSentiment": "NaturalGasPrices<br/>Sentiment",
    }.get(name, esc(name))


def family(value):
    names = {
        "hist_gradient_boosting": "Histogram boosting",
        "gradient_boosting": "Gradient boosting",
        "random_forest": "Random forest",
        "extra_trees": "Extra trees",
        "linear_svm": "Linear SVM",
        "rbf_svm": "RBF SVM",
        "linear_svr": "Linear SVR",
        "rbf_svr": "RBF SVR",
        "sparse_equation": "Sparse equation",
        "equation_network": "Equation network",
        "rotation_forest": "Rotation Forest",
        "minirocket": "MiniROCKET",
        "multirocket": "MultiROCKET",
        "rocket": "ROCKET",
        "drcif": "DrCIF",
        "weasel2": "WEASEL2",
        "stc": "STC",
        "rdst": "RDST",
        "dtw": "DTW",
        "logistic": "Logistic regression",
        "ensemble": "Ensemble",
        "baseline": "Baseline",
    }
    return names.get(value, clean(value or "Pending").replace("_", " "))


class Evidence:
    def __init__(self, root, draft=False):
        self.root, self.draft = Path(root).resolve(), bool(draft)
        self.folder = self.root / "reports/v14_validation"
        self.inputs = {}
        self.docs = {}
        for name in ("ARCHITECTURE_V0_14.md", "README_CESR_V0_14.md", "WINDOWS_QUICKSTART_V0_14.md"):
            p = self.root / name
            self.docs[name] = p.read_text(encoding="utf-8")
            self.record(p)
        self.plan = self.read("public_protocol.json")
        historical_path = self.root / "reports/v13_fresh/primary_v13.csv"
        self.record(historical_path)
        with historical_path.open(newline="", encoding="utf-8") as handle:
            self.historical = {r["dataset"]: r for r in csv.DictReader(handle)}
        self.audit = self.read("registry_execution_audit.json")
        self.optional = self.read("optional_backend_checks.json")
        self.pysr = self.read("pysr_ready_check.json")
        self.integration = self.read("independent_integration_probes.json")
        self.pytest = self.read_pytest()
        self.summary = self.read("public_summary.json", optional=draft)
        self.errors = self.read("public_error_analysis.json", optional=draft).get("datasets", {})
        self.coverage = self.read("public_coverage.json", optional=draft).get("datasets", {})
        self.compute = self.read_csv("public_compute_coverage.csv", optional=draft)
        self.comparisons_csv = self.read_csv("public_comparisons.csv", optional=draft)
        for name in ("public_per_class_recall.csv", "public_regression_errors.csv"):
            self.read_csv(name, optional=draft)
        self.seal = self.read("sealed_models.json", optional=draft)
        self.complete = self.read("evaluation_complete.json", optional=draft)
        self.plan_rows = {d["name"]: d for d in self.plan["datasets"]}
        self.rows = self.summary.get("comparisons", [])
        self.traces = {}
        self.bundle_reports = {}
        if self.summary:
            for row in self.rows:
                name = row["dataset"]
                if row.get("train_status") == "complete":
                    self.traces[name] = self.read(f"public/{name}/bundle/search_trace.json")
                    self.bundle_reports[name] = self.read(f"public/{name}/bundle/report.json")
        if draft and not self.rows:
            self.rows = [{"dataset": d["name"], "task": d["task"], "metric": d["primary_metric"],
                          "v13_value": d["v13_value"], "published_value": d["published_value"],
                          "v14_value": None, "n_train": d["n_train"], "n_test": d["n_test"],
                          "evaluation_status": "pending", "train_status": "pending"}
                         for d in self.plan["datasets"]]
        if not draft:
            self.validate()
        self.class_rows = [r for r in self.rows if r["task"] == "classification"]
        self.reg_rows = [r for r in self.rows if r["task"] == "regression"]
        self.compute_by_name = {r["dataset"]: r for r in self.compute}

    def record(self, path):
        self.inputs[path.relative_to(self.root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()

    def read(self, name, optional=False):
        path = self.folder / name
        if not path.exists() and optional:
            return {}
        if not path.exists():
            raise ValueError(f"Final report requires completed evidence: {path}")
        self.record(path)
        return json.loads(path.read_text(encoding="utf-8"))

    def read_csv(self, name, optional=False):
        path = self.folder / name
        if not path.exists() and optional:
            return []
        if not path.exists():
            raise ValueError(f"Final report requires completed evidence: {path}")
        self.record(path)
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    def read_pytest(self):
        path = self.folder / "pytest.xml"
        self.record(path)
        root = ET.parse(path).getroot()
        suites = list(root.iter("testsuite"))
        sums = {key: sum(int(s.attrib.get(key, 0)) for s in suites)
                for key in ("tests", "failures", "errors", "skipped")}
        sums["passed"] = sums["tests"] - sums["failures"] - sums["errors"] - sums["skipped"]
        sums["seconds"] = sum(float(s.attrib.get("time", 0)) for s in suites)
        sums["skipped_cases"] = [case.attrib.get("name", "") for case in root.iter("testcase") if case.find("skipped") is not None]
        return sums

    def validate(self):
        if self.summary.get("evidence_class") != "development_re_evaluation":
            raise ValueError("Expected explicitly labelled development re-evaluation evidence.")
        if self.summary.get("task_denominator") != 7 or len(self.rows) != 7:
            raise ValueError("All seven registered task outcomes, including failures, are required.")
        if {r["dataset"] for r in self.rows} != set(self.plan_rows):
            raise ValueError("Summary task identities differ from the frozen protocol.")
        if {r["dataset"] for r in self.comparisons_csv} != set(self.plan_rows):
            raise ValueError("Comparison CSV task identities differ from the frozen protocol.")
        csv_by_name = {r["dataset"]: r for r in self.comparisons_csv}
        for row in self.rows:
            other = csv_by_name[row["dataset"]]
            if other["metric"] != row["metric"]:
                raise ValueError("Comparison metric differs between JSON and CSV.")
            for key in ("v14_value", "v13_value", "published_value"):
                left, right = number(row.get(key)), number(other.get(key))
                if (left is None) != (right is None) or (left is not None and not math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)):
                    raise ValueError(f"Comparison score differs between JSON and CSV: {row['dataset']}/{key}")
        if set(self.errors) != set(self.plan_rows) or set(self.coverage) != set(self.plan_rows):
            raise ValueError("Error and coverage records must retain all registered tasks.")
        for record in (self.summary, self.seal, self.complete):
            if record.get("plan_sha256") != self.plan["plan_sha256"]:
                raise ValueError("Evidence does not share the frozen protocol identity.")
        if self.seal.get("all_training_terminal") is not True:
            raise ValueError("All training outcomes must have been sealed.")
        if self.summary.get("seal_sha256") != self.seal.get("seal_sha256"):
            raise ValueError("Summary and model seal identities differ.")
        for row in self.rows:
            if row.get("evaluation_status") == "complete" and number(row.get("v14_value")) is None:
                raise ValueError(f"Completed evaluation lacks a finite primary score: {row['dataset']}")
        scored = sum(number(r.get("v14_value")) is not None for r in self.rows)
        hits = sum(bool(r.get("matches_or_exceeds_published_point")) for r in self.rows)
        if scored != self.summary["successfully_scored"] or hits != self.summary["matches_or_exceeds_published_point"]:
            raise ValueError("Public summary totals do not reconcile with task rows.")


def register_fonts():
    candidates = [Path("/usr/share/fonts/truetype/dejavu"),
                  Path("/opt/codex/runtimes/codex-primary-runtime/dependencies/native/libreoffice-headless/libreoffice/share/fonts/truetype")]
    folder = next((p for p in candidates if (p / "DejaVuSans.ttf").exists()), None)
    if folder is None:
        return "Helvetica", "Helvetica-Bold", "Courier"
    for name, file in (("CeSR", "DejaVuSans.ttf"), ("CeSR-Bold", "DejaVuSans-Bold.ttf"),
                       ("CeSR-Mono", "DejaVuSansMono.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(folder / file)))
    pdfmetrics.registerFontFamily("CeSR", normal="CeSR", bold="CeSR-Bold", italic="CeSR", boldItalic="CeSR-Bold")
    return "CeSR", "CeSR-Bold", "CeSR-Mono"


class Report:
    def __init__(self, path, evidence):
        self.path, self.e = Path(path), evidence
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.regular, self.bold, self.mono = register_fonts()
        self.canvas = canvas.Canvas(str(self.path), pagesize=A4, pageCompression=1, invariant=1)
        self.canvas.setTitle("CeSR v0.14 - Guide and Validation")
        self.canvas.setAuthor("CeSR project")
        self.canvas.setSubject("Product guide, architecture and recorded development re-evaluation")
        self.styles = {
            "body": ParagraphStyle("body", fontName=self.regular, fontSize=10.1, leading=14.1, textColor=INK, spaceAfter=0),
            "small": ParagraphStyle("small", fontName=self.regular, fontSize=8.5, leading=11.6, textColor=MUTED),
            "table": ParagraphStyle("table", fontName=self.regular, fontSize=8.6, leading=11.2, textColor=INK),
            "table_small": ParagraphStyle("table_small", fontName=self.regular, fontSize=8.1, leading=10.4, textColor=INK),
            "thead": ParagraphStyle("thead", fontName=self.bold, fontSize=8.4, leading=10.8, textColor=WHITE),
            "h2": ParagraphStyle("h2", fontName=self.bold, fontSize=13.2, leading=17.0, textColor=NAVY),
            "code": ParagraphStyle("code", fontName=self.mono, fontSize=8.2, leading=11.4, textColor=INK),
        }
        self.page_number = 0
        self.y = 0

    def check(self, height):
        if self.y - height < BOTTOM:
            raise ValueError(f"Page {self.page_number} overflows by {BOTTOM - self.y + height:.1f} points.")

    def paragraph(self, text, style="body", gap=8, width=None, x=None):
        width = WIDTH if width is None else width
        x = MARGIN if x is None else x
        paragraph = Paragraph(clean(text), self.styles[style])
        _, height = paragraph.wrap(width, PAGE_H)
        self.check(height + gap)
        paragraph.drawOn(self.canvas, x, self.y - height)
        self.y -= height + gap
        return height

    def section(self, title):
        self.paragraph(esc(title), "h2", gap=7)

    def page(self, title, subtitle, section):
        if self.page_number:
            self.finish_page()
        self.page_number += 1
        c = self.canvas
        c.setFillColor(TEAL)
        c.rect(0, PAGE_H - 8, PAGE_W, 8, fill=1, stroke=0)
        c.setFont(self.bold, 8.5)
        c.drawString(MARGIN, PAGE_H - 32, "CeSR  /  v0.14")
        c.setFillColor(MUTED)
        c.setFont(self.regular, 8.2)
        c.drawRightString(PAGE_W - MARGIN, PAGE_H - 32, clean(section).upper())
        c.setFillColor(NAVY)
        c.setFont(self.bold, 25)
        if pdfmetrics.stringWidth(clean(title), self.bold, 25) > WIDTH:
            raise ValueError(f"Page title exceeds available width: {title}")
        c.drawString(MARGIN, PAGE_H - 72, clean(title))
        self.y = PAGE_H - 88
        self.paragraph(esc(subtitle), "small", gap=16)

    def finish_page(self):
        c = self.canvas
        c.setStrokeColor(LINE)
        c.line(MARGIN, 35, PAGE_W - MARGIN, 35)
        c.setFont(self.regular, 7.3)
        c.setFillColor(MUTED)
        footer = "CeSR v0.14 | Guide and validation | Development re-evaluation"
        c.drawString(MARGIN, 22, footer)
        c.drawRightString(PAGE_W - MARGIN, 22, f"{self.page_number} / 8")
        if self.e.draft:
            c.saveState()
            c.setFillColor(RED)
            c.setFont(self.bold, 7.5)
            c.drawCentredString(PAGE_W / 2, 9, "LAYOUT DRAFT - PUBLIC OUTCOMES PENDING")
            c.restoreState()
        c.showPage()

    def table(self, headers, rows, widths, small=False, gap=11):
        if abs(sum(widths) - WIDTH) > .1:
            raise ValueError("Table widths must fill the report content width.")
        body_style = self.styles["table_small" if small else "table"]
        data = [[Paragraph(esc(v), self.styles["thead"]) for v in headers]]
        for row in rows:
            data.append([Paragraph(clean(v), body_style) for v in row])
        tab = Table(data, colWidths=widths, hAlign="LEFT")
        tab.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
            ("LINEBELOW", (0, 0), (-1, 0), .5, NAVY),
            ("LINEBELOW", (0, -1), (-1, -1), .5, LINE),
        ]))
        _, height = tab.wrap(WIDTH, PAGE_H)
        self.check(height + gap)
        tab.drawOn(self.canvas, MARGIN, self.y - height)
        self.y -= height + gap

    def box(self, title, text, color=TEAL, gap=12):
        style = self.styles["body"]
        p = Paragraph(f"<b>{esc(title)}</b><br/>{clean(text)}", style)
        _, height = p.wrap(WIDTH - 28, PAGE_H)
        height += 24
        self.check(height + gap)
        self.canvas.setFillColor(PALE)
        self.canvas.roundRect(MARGIN, self.y - height, WIDTH, height, 6, fill=1, stroke=0)
        self.canvas.setFillColor(color)
        self.canvas.roundRect(MARGIN, self.y - height, 4, height, 2, fill=1, stroke=0)
        p.drawOn(self.canvas, MARGIN + 14, self.y - height + 12)
        self.y -= height + gap

    def code(self, lines, gap=11):
        text = "<br/>".join(esc(line).replace(" ", "&nbsp;") for line in lines)
        p = Paragraph(text, self.styles["code"])
        _, height = p.wrap(WIDTH - 24, PAGE_H)
        self.check(height + 20 + gap)
        self.canvas.setFillColor(PALE)
        self.canvas.roundRect(MARGIN, self.y - height - 20, WIDTH, height + 20, 5, fill=1, stroke=0)
        p.drawOn(self.canvas, MARGIN + 12, self.y - height - 10)
        self.y -= height + 20 + gap

    def cards(self, cards):
        height, gap = 77, 10
        width = (WIDTH - gap * (len(cards) - 1)) / len(cards)
        self.check(height + 15)
        for i, (value, title, detail) in enumerate(cards):
            x = MARGIN + i * (width + gap)
            self.canvas.setFillColor(PALE)
            self.canvas.roundRect(x, self.y - height, width, height, 5, fill=1, stroke=0)
            self.canvas.setFillColor(TEAL)
            self.canvas.setFont(self.bold, 24)
            self.canvas.drawString(x + 11, self.y - 28, str(value))
            p = Paragraph(f"<b>{esc(title)}</b><br/>{esc(detail)}", self.styles["small"])
            _, h = p.wrap(width - 22, 40)
            p.drawOn(self.canvas, x + 11, self.y - 36 - h)
        self.y -= height + 15

    def finish(self):
        if self.page_number != 8:
            raise ValueError(f"Expected eight pages; got {self.page_number}.")
        self.finish_page()
        self.canvas.save()


def overview(report):
    e = report.e
    report.page("From a goal to a fitted model", "Product guide and evidence review | CeSR Model Studio", "01 / Overview")
    report.paragraph("CeSR v0.14 implements the proposed system: describe a supervised prediction task, provide labelled data, search a broad set of modelling pipelines within a shared budget, and receive a trained model with its preprocessing and provenance. The dashboard, command line and Python API use the same engine. [E1]")
    hits = f"{e.summary['matches_or_exceeds_published_point']}/7" if e.summary else "Pending"
    report.cards([(e.audit["registry"]["total_templates"], "Pipeline templates", "Task + representation + learner"),
                  (str(e.pytest["passed"]), "Automated cases passed", f"{e.pytest['skipped']} skipped; {e.pytest['failures']} failed"),
                  (hits, "Published points reached", "Seven-task development re-evaluation")])
    if e.summary:
        hit, old = e.summary["matches_or_exceeds_published_point"], e.summary["matches_or_exceeds_v13_point"]
        changes = [((float(r['v14_value'])-float(r['v13_value'])) * (1 if r['metric']=='accuracy' else -1))
                   for r in e.rows if number(r.get('v14_value')) is not None]
        improved = sum(v > 1e-12 for v in changes)
        tied = sum(abs(v) <= 1e-12 for v in changes)
        worsened = sum(v < -1e-12 for v in changes)
        target_word = "target" if hit == 1 else "targets"
        text = (f"The frozen run scored {e.summary['successfully_scored']}/7 tasks, reached or exceeded {hit} published point {target_word}, "
                f"and produced {improved} improvements, {tied} ties and {worsened} regressions versus v0.13. "
                "<b>The architecture is implemented, but this 120-second configuration did not meet the requested accuracy-parity goal.</b> "
                "The same labelled TRAIN data were used; search budgets and policies differ from the older run. Software execution success is not predictive superiority. [E2]")
    else:
        text = "The public run is registered, but completed outcomes are not yet available. This draft contains no substituted public-performance values."
    report.box("The measured outcome", text, color=AMBER if e.summary else TEAL)
    report.section("The complete user workflow")
    report.table(["Step", "What happens"], [
        ["1. Describe", "State the target, the meaning of one row, the prediction setting and the objective. Confirm the interpreted plan."],
        ["2. Search", "CeSR checks compatibility, profiles TRAIN, routes a diverse shortlist, screens candidates, tunes parameters and validates complete pipelines."],
        ["3. Receive", "The winner is already refitted on the supplied training examples and verified after saving. Download its model ZIP and report."],
        ["4. Use and assess", "Apply the frozen model to new inputs. Score a separately retained labelled file to measure performance outside selection CV."],
    ], [85, WIDTH-85])
    report.section("What this release proves, and what it does not")
    report.paragraph("The implementation and execution checks establish that the architecture is usable and its supported adapters really fit and predict. The public re-evaluation measures one search policy on seven previously exposed tasks. A larger catalogue alone is not evidence of optimal model selection; untried models, unequal compute and limited training data still matter. [E2, E6, E7]")
    report.paragraph("<b>Supported scope:</b> single-target classification and regression on feature tables or fixed-length univariate windows. Automatic stream segmentation, multichannel/irregular input, forecasting-horizon construction and combined new-group-plus-future validation are not implemented. The user must identify which predictors exist at the intended prediction time. [E1]", "small")
    report.paragraph("Read pages 2-3 for operation and architecture; pages 4-6 for predictive results and diagnosis; pages 7-8 for runtime evidence, limits and reproducibility.", "small", gap=0)


def installation(report):
    report.page("Install, upgrade and train", "Core installation is enough to begin; optional methods can be added later.", "02 / Product workflow")
    report.section("Windows: preserve a working environment")
    report.paragraph("Close the old application and copy the v0.14 project contents into the existing project folder, replacing source and launchers while keeping its compatible <b>.venv</b>, data and saved outputs. Do not move a virtual environment to a different folder. Run these two shortcuts in order: [E1]")
    report.code(["UPGRADE_CESR_WINDOWS.bat", "START_CESR_WINDOWS.bat"])
    report.paragraph("The upgrader reuses a compatible 64-bit Python 3.11/3.12 environment and updates core requirements. For a fresh install, extract to a writable folder and use the same scripts. Python/dependency downloads may be required. Windows scripts were inspected; native Windows execution was not verified in this Linux development environment.", "small")
    report.section("Linux/macOS, or an existing managed environment")
    report.code(["bash setup_unix.sh", "bash launch_unix.sh", "# Existing environment: python -m pip install -e .", "# Then: python -m streamlit run app.py"])
    report.section("Before starting the search")
    report.table(["Decision", "Choose according to deployment"], [
        ["Input", "CSV/TSV feature table, fixed-length univariate .ts windows, or numeric .npz with X and y. A target is required for training."],
        ["Validation", "Independent examples: IID folds. New people/machines/recordings: assign a group column. Later observations: assign time and an appropriate gap."],
        ["Objective", "Choose the error that matters. Accuracy can hide a rare-class failure; balanced accuracy, recall or another supported objective may be more appropriate."],
    ], [86, WIDTH-86], small=True)
    report.paragraph("In <b>Build a model</b>, upload data, describe the task, select the target, review assumptions and resolve questions. Train, then download the model before changing data or settings. In <b>Use your model</b>, predict new inputs or score independent labelled examples. Generated examples are demonstrations, not benchmark evidence. [E1]")
    report.section("Optional installations")
    report.table(["Need", "Install in the same environment"], [
        ["Specialist signal models", f'<font name="{report.mono}">python -m pip install -e ".[signal]"</font>'],
        ["PySR / Julia search", f'<font name="{report.mono}">python -m pip install -e ".[symbolic]"</font>'],
        ["Canonical catch24", f'<font name="{report.mono}">python -m pip install -e ".[signal_extra]"</font>'],
    ], [155, WIDTH-155], small=True)
    report.paragraph("Catch24 may require a C compiler. Julia setup can be expensive: run the explicit readiness check in the Windows quickstart before an ordinary symbolic search. No LLM, paid API or Julia runtime is required for the core application. [E1, E7]", "small", gap=0)


def architecture(report):
    e = report.e
    report.page("A compositional search system", "Keywords propose a task; data, validation and resource constraints govern model choice.", "03 / Architecture")
    report.section("One controller, one shared search budget")
    report.table(["Stage", "Role and safeguard"], [
        ["Interpret + profile", "A local parser reads the goal and schema. Explicit controls win. Optional local Ollama output is constrained to structured task fields."],
        ["Route + explore", "Compatibility gates and training-data characteristics rank a diverse shortlist. A new installation has no pretrained selector; optional history transfers other local training-CV experience."],
        ["Screen + promote", "Baseline/anchor pipelines receive full validation. Cheaper one-fold, reduced-resource probes guide promotion; their scores cannot become finalist scores."],
        ["Tune + select", "One Optuna study searches pipeline identities and conditional parameters, with fold pruning. Selection uses completed full-fidelity CV and successful full-data refits."],
        ["Deliver", "An optional aligned-OOF ensemble competes under the same objective. The selected model, preprocessing, schema, labels, trace and integrity manifest are exported."],
    ], [111, WIDTH-111], small=True)
    report.section("393 executable pipeline combinations")
    counts = e.audit["registry"]
    report.table(["Task / input", "Count", "Learning paths"], [
        ["Classification / table", str(counts["by_task_kind"]["classification/tabular"]), "Mixed numeric/categorical preprocessing; raw or PCA features."],
        ["Classification / signal", str(counts["by_task_kind"]["classification/signal_window"]), "Signal representations plus core and specialist learners."],
        ["Regression / table", str(counts["by_task_kind"]["regression/tabular"]), "Continuous targets, kernel/tree/linear/neural and equation routes."],
        ["Regression / signal", str(counts["by_task_kind"]["regression/signal_window"]), "Window regression, representations, specialist forests and equations."],
    ], [155, 63, WIDTH-218], small=True)
    report.paragraph(f"The catalogue has {counts['core_templates']} core and {counts['optional_templates']} optional templates, with {counts['unique_learner_families']} task/family entries. The same learner on different representations is a different pipeline. Hyperparameter trials are not additional templates. A run deliberately evaluates only a subset. [E1, E6]", "small")
    report.paragraph("Core learners span regularized/robust linear models, support-vector machines, neighbours, forests, boosting, Gaussian/kernel models and small neural networks. Signal views include raw and normalized shape, differences, summaries, autocorrelation, FFT/Welch, time-frequency, wavelets and catch24. The representation is part of the modelling choice. [E1]", "small")
    report.section("Three equation paths")
    report.paragraph("<b>Sparse dictionary:</b> bounded analytic functions, interactions and sparse coefficient selection. <b>CeSR equation network:</b> a differentiable EQL-style adaptation, not the reference EQL implementation. <b>PySR:</b> genuine SymbolicRegression.jl search, with a selected expression exported to NumPy/SymPy. [E1, E7]")
    report.paragraph("Every learned transform is fold-fitted. Formula metadata names the selected transformed coordinates and normalization already substituted into the expression. An equation over imputed values or signal statistics still needs the saved preprocessing. The controller remains Python; Julia is optional behind PySR. No speedup from a wholesale Julia rewrite is claimed. [E1]", "small", gap=0)


def public_results(report):
    e = report.e
    report.page("Seven public tasks, one frozen run", "Development re-evaluation of previously exposed official TEST partitions.", "04 / Predictive results")
    settings = e.plan["settings"]
    report.paragraph(f"Each task uses its original labelled TRAIN partition and official TEST assignment. The registered policy allows {int(settings['time_budget_s'])} seconds of shared search, {int(settings['trial_timeout_s'])} seconds per trial, up to {settings['max_trials']} configurations and a shortlist of {settings['shortlist_size']}, with {settings['folds']} CV folds and seed {settings['seed']}. History and symbolic search are off; specialist signal backends are enabled. [E2]")
    report.box("The boundary that matters", "All seven training outcomes and saved model identities are sealed before the harness opens any TEST file. Terminal failures stay in the denominator; models are not retried or revised after TEST. Because these datasets were already inspected in v0.13, the resulting evidence is development re-evaluation, not a fresh blind test. [E2]", color=AMBER)
    rows = []
    for r in e.rows:
        value = number(r.get("v14_value"))
        state = "Pending" if e.draft and value is None else ("Not scored" if value is None else ("Reached" if r.get("matches_or_exceeds_published_point") else "Below"))
        color = TEAL.hexval() if state == "Reached" else AMBER.hexval() if state == "Below" else MUTED.hexval()
        rows.append([label(r["dataset"])+"<br/><font color='#5D6B74'>"+("Accuracy" if r["metric"] == "accuracy" else "RMSE")+"</font>",
                     str(r["n_train"]), score(r.get("v13_value"), r["metric"]),
                     "<b>"+score(value, r["metric"])+"</b>", score(r.get("published_value"), r["metric"]),
                     f"<font color='{color}'><b>{state}</b></font>"])
    report.table(["Dataset / metric", "Train N", "v0.13", "v0.14", "Published", "Point result"], rows,
                 [123, 47, 76, 76, 80, WIDTH-402], small=True)
    report.paragraph("Accuracy: higher is better. RMSE: lower is better, in each dataset's own target units. Comparisons use unrounded values; numbers shown here are rounded for reading. Published values are archived split-0 point targets, chosen across 40 classification or 21 regression methods; compute is not matched. [E2, P1, P2]", "small")
    if e.summary:
        report.paragraph(f"<b>Result:</b> {e.summary['matches_or_exceeds_published_point']}/7 published targets reached; {e.summary['matches_or_exceeds_v13_point']}/7 tasks matched or exceeded v0.13; {e.summary['successfully_scored']}/7 produced a scored frozen model. The seven-task denominator includes training or evaluation failures. [E2]")
    report.section("Limits on the comparison")
    report.paragraph("This is one seed and one operational budget, not a statistical-equivalence or state-of-the-art claim. Selection CV has already been used for screening and tuning. SwedishLeaf retains two previously identified exact TRAIN/TEST duplicate rows because the official split is preserved. These caveats prevent a clean claim that matching a point target proves an equally good general modelling method. [E2]", "small", gap=0)


def error_analysis(report):
    e = report.e
    report.page("Where the selected models err", "Prediction diagnostics from frozen TEST outputs; these results do not retune the search.", "05 / Error analysis")
    report.section("Classification: totals can hide uneven class performance")
    rows = []
    for r in e.class_rows:
        detail = e.errors.get(r["dataset"]) or {}
        classes = [p for p in detail.get("per_class", []) if number(p.get("recall")) is not None]
        weakest = min(classes, key=lambda p: (p["recall"], -p["support"])) if classes else None
        confusions = detail.get("largest_confusions", [])
        worst = confusions[0] if confusions else None
        weak_text = f"{esc(weakest['label'])}: {pct(weakest['recall'])}<br/>(support {weakest['support']})" if weakest else "Pending" if e.draft else "Unavailable"
        confusion_text = f"{esc(worst['actual'])} to {esc(worst['predicted'])}: {worst['count']}" if worst else "None" if classes else "Pending" if e.draft else "Unavailable"
        errors = f"{r.get('errors')} / {r['n_test']}" if r.get("errors") is not None else "Pending" if e.draft else "Not scored"
        rows.append([label(r["dataset"]), errors, pct(r.get("balanced_accuracy")), weak_text, confusion_text])
    report.table(["Dataset", "Errors / N", "Balanced accuracy", "Lowest class recall", "Largest confusion"], rows,
                 [121, 72, 87, 113, WIDTH-393], small=True)
    report.paragraph("Recall is the fraction of a true class detected. Support is the number of TEST examples in that class; a low-support class has coarse, variable recall. The largest confusion lists true label to predicted label, not a causal explanation. Full matrices and all per-class rows remain in the evidence files. [E3]", "small")
    scored = [r for r in e.class_rows if number(r.get("v14_value")) is not None]
    if scored:
        worst = min(scored, key=lambda r: float(r["v14_value"])-float(r["published_value"]))
        gap = 100 * (float(worst["v14_value"])-float(worst["published_value"]))
        cv = number(worst.get("selection_cv_score"))
        cvtext = (f" Its selection CV was {pct(cv, 2)}, versus {pct(worst['v14_value'], 2)} on TEST." if cv is not None else "")
        heading = "Largest classification shortfall" if gap < 0 else "Closest classification margin"
        report.paragraph(f"<b>{heading}:</b> {esc(worst['dataset'])} is {abs(gap):.2f} percentage points {'below' if gap < 0 else 'at or above'} its reference, with {worst.get('errors', 'unrecorded')} errors among {worst['n_test']} examples.{cvtext} Such a gap can reflect selection bias, small TRAIN samples or a different TEST distribution; this run does not isolate their separate effects. [E2, E3]", "small")
    else:
        report.paragraph("The classification diagnosis will be populated only from the completed frozen evaluations.", "small")
    report.section("Regression: typical error, bias and the costly tail")
    rows = []
    for r in e.reg_rows:
        d = e.errors.get(r["dataset"]) or {}
        rows.append([label(r["dataset"]), "RMSE "+fmt(r.get("rmse"), 4)+"<br/>MAE "+fmt(r.get("mae"), 4),
                     "R2 "+fmt(r.get("r2"), 4)+"<br/>Bias "+fmt(d.get("mean_signed_error"), 4),
                     fmt(d.get("p90_absolute_error"), 4), pct(d.get("worst_decile_squared_error_fraction"))])
    report.table(["Dataset", "Error scale", "Fit / signed bias", "90th pct. abs. error", "Worst 10% share of squared error"], rows,
                 [125, 94, 98, 87, WIDTH-404], small=True)
    report.paragraph("Bias is prediction minus truth; positive means average overprediction. The final column measures the share of squared error from the worst 10% of cases, rounding the number of cases up. It reveals when a few predictions dominate RMSE. Metrics are not comparable across target units. [E3]", "small")
    for r in e.reg_rows:
        d = e.errors.get(r["dataset"]) or {}
        outside = d.get("outside_train_target_range") or {}
        largest = d.get("largest_errors", [])
        if largest:
            item = largest[0]
            text = (f"<b>{esc(r['dataset'])}:</b> largest absolute error {fmt(item['absolute_error'], 4)} at archived row {item['row_index']} "
                    f"(truth {fmt(item['actual'], 4)}, prediction {fmt(item['prediction'], 4)}). ")
            if "count" in outside:
                text += f"{outside['count']}/{r['n_test']} TEST targets lie outside the TRAIN target range. "
            report.paragraph(text+"This is descriptive error localization, not proof of an extrapolation failure mechanism. [E3]", "small", gap=6)
    if not any(e.errors.get(r["dataset"]) for r in e.reg_rows):
        report.paragraph("Regression residuals and TRAIN-range diagnostics are pending completed public evaluations.", "small", gap=0)


def search_diagnosis(report):
    e = report.e
    report.page("Search coverage and selection", "Catalogue breadth, validation evidence and completed search coverage are separate questions.", "06 / Selection diagnosis")
    rows = []
    for r in e.rows:
        cov = e.coverage.get(r["dataset"]) or {}
        model = family(r["selected_family"]) if r.get("selected_family") else ("Pending" if e.draft else "No model")
        view = r.get("selected_representation")
        if view:
            model += " <font color='#5D6B74'>/ "+esc(view).replace("_", "+")+"</font>"
        full = cov.get("full_cv_completed_configurations")
        attempts = cov.get("attempted_configurations")
        complete = f"{full} / {attempts}" if full is not None else "Pending" if e.draft else "Not scored"
        failure_count = str(len(cov.get("failures", []))) if cov else "Pending" if e.draft else "Unavailable"
        seconds = number(r.get("total_training_wall_s"))
        rows.append([label(r["dataset"]), model, complete, failure_count, fmt(seconds, 4)])
    report.table(["Dataset", "Selected learner / view", "Full CV / attempts", "Failed configs", "Train wall (s)"], rows,
                 [121, 155, 87, 65, WIDTH-428], small=True)
    report.paragraph("Counts are configurations, not unique algorithms. Full CV excludes screening; failed counts include deadline/memory/backend failures, with pruning separate. Wall times above use the harness's complete fit/export receipts. Engine search_wall_s stops before report assembly and final saving, despite an overbroad 'cleanup_and_reporting_seconds_included' label; it is not complete end-to-end time. [E4]", "small")
    if e.coverage:
        attempts = sum(int(d.get("attempted_configurations") or 0) for d in e.coverage.values())
        full = sum(int(d.get("full_cv_completed_configurations") or 0) for d in e.coverage.values())
        failures = [v for d in e.coverage.values() for v in d.get("failures", [])]
        failure_status = Counter(v.get("status", "unknown") for v in failures)
        failures_text = ", ".join(f"{count} {status.replace('_', ' ')}{'s' if count != 1 else ''}" for status,count in sorted(failure_status.items())) or "no recorded non-pruned failures"
        distinct = [int(d.get("full_cv_completed_distinct_pipeline_ids") or 0) for d in e.coverage.values()]
        report.paragraph(f"There were {full} full-CV configurations among {attempts} attempts, with {failures_text}. Only {min(distinct)}-{max(distinct)} distinct pipelines completed full CV per task. A large installed catalogue did not translate into equally broad validated choice. [E4]", "small")
    report.section("Evidence-supported explanations")
    if e.summary:
        regressions = [r for r in e.rows if number(r.get("v14_value")) is not None and
                       (float(r["v14_value"])-float(r["v13_value"]))* (1 if r["metric"]=="accuracy" else -1) < -1e-12]
        best_count = 0
        for row in regressions:
            complete = [t for t in e.traces.get(row["dataset"], []) if t.get("status")=="complete" and t.get("stage")!="screen"]
            scores = [float(t["score"]) for t in complete]
            best = max(scores) if row["metric"]=="accuracy" else min(scores)
            best_count += math.isclose(best, float(row["selection_cv_score"]), rel_tol=1e-10, abs_tol=1e-12)
        wind_report = e.bundle_reports.get("WindTurbinePower", {})
        shortlist = wind_report.get("catalogue", {}).get("shortlist", [])
        missed_ids = ["regression.signal_window.stats.extra_trees", "regression.signal_window.catch24.rotation_forest"]
        positions = [shortlist.index(identifier)+1 for identifier in missed_ids if identifier in shortlist]
        attempted = {t.get("pipeline_id") for t in e.traces.get("WindTurbinePower", [])}
        untried = len(positions)==2 and all(identifier not in attempted for identifier in missed_ids)
        text = f"<b>Selection followed completed CV:</b> all {best_count} tasks that worsened versus v0.13 selected their best completed CV candidate. "
        if untried:
            text += (f"Wind's summary-ExtraTrees and catch24-RotationForest were shortlisted at positions {positions[0]}/{positions[1]} but never attempted; "
                     "no summary/catch24 view reached full CV. That is a confirmed scheduling gap, not evidence that an untried model would win. ")
        report.paragraph(text+"[E4]", "small")
    wind = next((r for r in e.reg_rows if r["dataset"]=="WindTurbinePower"), None)
    if wind and number(wind.get("v14_value")) is not None:
        old = e.historical["WindTurbinePower"]
        finished = [r for r in e.traces.get("WindTurbinePower", []) if r.get("status")=="complete" and r.get("stage")!="screen"]
        best = min((float(r["score"]) for r in finished), default=float(wind["selection_cv_score"]))
        report.paragraph(f"<b>WindTurbinePower is a substantial regression.</b> RMSE rose from {fmt(wind['v13_value'], 5)} to {fmt(wind['v14_value'], 5)}. "
            f"The chosen raw Rotation Forest had the best completed CV RMSE ({fmt(best,5)}), and TEST was better than that CV estimate. "
            f"The older stacked policy took {float(old['train_wall_seconds']):,.1f} s versus {float(wind['total_training_wall_s']):.1f} s here. "
            "Different compute, candidate coverage and ensemble policy confound attribution; this is not evidence that the broader architecture alone caused the loss. [E2, E4]", "small")
        report.paragraph("<b>Runtime removed eligible alternatives.</b> Wind's DrCIF and MultiROCKET promotions timed out; SwedishLeaf's WEASEL2, DrCIF and DTW did too. CricketX completed only three full-CV pipelines, while MultiROCKET, WEASEL2 and DTW promotions timed out. Their unobserved TEST performance remains unknown. [E4]", "small")
    else:
        report.paragraph("Completed traces will identify validation coverage, promotion failures and historical compute differences; no explanation is filled in from assumed outcomes.", "small")
    report.paragraph("<b>Some reference methods are absent.</b> InceptionTime (CricketX), ResNet (Sony and Meat), Hydra variants, and the exact FreshPRINCE/TSF regression methods are not implemented. Catch24 plus Rotation Forest is not FreshPRINCE. Absence establishes a coverage gap, not a proven cause of a particular miss. [E1, E2]", "small")
    sony = next((r for r in e.class_rows if r["dataset"]=="SonyAIBORobotSurface2"), None)
    gas = next((r for r in e.reg_rows if r["dataset"]=="NaturalGasPricesSentiment"), None)
    if sony and number(sony.get("v14_value")) is not None:
        gap = 100*(float(sony["selection_cv_score"])-float(sony["v14_value"]))
        gas_search = e.bundle_reports.get("NaturalGasPricesSentiment", {}).get("search", {})
        report.paragraph(f"<b>More wall time is not the only lever.</b> Sony had {sony['n_train']} TRAIN rows, a {gap:.2f}-point CV-to-TEST drop, and {float(sony['total_training_wall_s']):.2f} s of fit/export time. "
            f"Gas stopped after {gas_search.get('n_trials', '?')} configurations in {float(gas['total_training_wall_s']):.2f} s, with {gas_search.get('optuna_trials', '?')} Optuna trials; its tested summary/catch24 alternatives had worse CV. "
            "Trial allocation, small-sample ranking and data shift need separate investigation. [E2-E4]", "small")
    report.paragraph("<b>Unresolved:</b> global selector regret and the causal benefit of routing. They require controlled routing/budget ablations, broader fixed-candidate audits and new independent tasks. The current run did not test a candidate TEST oracle. [E2]", "small", gap=0)


def verification(report):
    e = report.e
    report.page("Execution and runtime evidence", "Software checks establish operation; they do not substitute for predictive evaluation.", "07 / Verification")
    p = e.pytest
    report.table(["Evidence", "Observed result", "What it establishes"], [
        ["Final automated suite", f"{p['passed']} passed; {p['skipped']} skipped<br/>{p['failures']} failures; {p['errors']} errors<br/>{p['seconds']:.2f} seconds", "Regression checks across intake, validation, search, serialization, interface contracts and retained project functionality."],
        ["Template execution audit", f"{e.audit['passed']}/{e.audit['checked']} passed<br/>resource = {e.audit['resource']}", "Generated-data clone/fit/predict/serialization checks across core, wavelet and catch24 templates; advertised probabilities checked."],
        ["Optional signal adapters", f"{e.optional['complete']} completed signal cases", "Actual specialist backends ran under deadlines, including ROCKET variants, WEASEL2, RDST, STC, DrCIF, DTW and Rotation Forest."],
        ["Independent workflow probes", f"{sum(r['status']=='passed' for r in e.integration['records'])}/{len(e.integration['records'])} passed", "Mixed-table, signal and equation workflows exported/reloaded; frozen evaluation did not refit; finalists had full-fidelity CV."],
    ], [128, 131, WIDTH-259], small=True)
    report.paragraph("The skipped historical WFDB sample test reflects an unavailable optional wfdb dependency. Slow/optional tests are excluded by the default pytest selection; real PySR was checked separately below. The earlier failing test run is retained as pytest_initial.xml; the final suite above is the release result. [E5-E8]", "small")
    report.section("PySR: a real cold-start failure, followed by success")
    cold = next(r for r in e.optional["cases"] if r["id"].endswith(".pysr"))
    warm = e.pysr["cases"][0]
    report.table(["Attempt", "Wall time / status", "Peak worker-tree RSS"], [
        ["Initial Julia package setup", f"{float(cold['elapsed_s']):.2f} s / {esc(cold['status'])}", f"{float(cold['peak_worker_tree_rss_mb']):,.0f} MB"],
        ["Retry after precompilation", f"{float(warm['elapsed_s']):.2f} s / {esc(warm['status'])}", f"{float(warm['peak_worker_tree_rss_mb']):,.0f} MB"],
    ], [207, 162, WIDTH-369])
    report.paragraph(f"The first attempt reached its explicit deadline while Julia dependencies compiled. The later genuine PySR fit recovered <b>{esc(warm.get('equation', 'an exported expression'))}</b> on the generated check. Native-backend and portable NumPy predictions matched, and serialization/reload succeeded. Full-data refitting after worker warmup took {float(warm.get('refit_seconds', 0)):.3f} seconds. These are integration timings, not symbolic-regression benchmark results. [E7]")
    report.box("Operational implication", "Initialize and verify Julia explicitly before normal searches. The guide's starting allowances are 4,096 MB, at least 90 seconds per trial and at least 300 seconds overall when resources permit. A fresh worker still has startup/compilation cost; subsequent fits amortize it. These settings do not guarantee completion or a useful equation. [E1, E7]")
    report.section("Practical limits of this evidence")
    report.paragraph("Validation ran on Linux/Python 3.12. Native Windows operation and a live chosen Ollama model were not verified. Resource enforcement samples process-tree RSS and terminates workers; it is not an OS quota. Prediction latency is a warmed local-batch measurement, not a deployment service guarantee. Native class probabilities are not automatically calibrated. [E1, E5-E8]", "small", gap=0)


def reproduce(report):
    e = report.e
    report.page("Use, verify and reproduce", "Keep the fitted preprocessing, schema and integrity records with the estimator.", "08 / Reproducibility")
    report.section("A trained model is a complete pipeline")
    report.paragraph("The model ZIP includes fitted preprocessing and learner, original class labels, schema, routing decisions, candidate/Optuna traces, package versions, runtime source and a SHA256 manifest. Symbolic bundles add equation and coordinate details. Extract a trusted bundle, use its recorded prediction dependencies, then run: [E1]")
    report.code(["python -m pip install -r requirements-predict.txt", "python predict.py --data new_data.csv --out predictions.csv"])
    report.paragraph("The standalone script accepts CSV. Required columns are recorded in schema.json; prediction does not refit. Training files are not copied, but some estimators retain examples or support vectors. Joblib/pickle bundles must come from trusted sources; integrity hashes do not make arbitrary pickle files safe. [E1]", "small")
    report.section("What would justify a stronger model-selection claim?")
    report.paragraph("Use new dataset families withheld from development; register the information boundary, metric, seed repetitions and compute budgets first. Compare the same training data against strong fixed baselines, a uniform-routing ablation and the adaptive router. Report paired independent-test differences, uncertainty and budget curves, preserving failures. Audit selector regret against a fixed candidate set only as a post-selection diagnostic, without feeding those TEST results back into the selector.")
    report.paragraph("Improve catalogue coverage where the benchmark exposes missing methods, then test the change on new tasks. Measure whether routing saves compute without excluding strong models. For very small TRAIN sets, larger or better-labelled samples and stronger domain assumptions may matter more than another optimizer. This release does not promise universal parity with the best published method.", "small")
    report.section("Evidence index inside the project")
    paths = [
        ("E1", "ARCHITECTURE_V0_14.md; README_CESR_V0_14.md; WINDOWS_QUICKSTART_V0_14.md"),
        ("E2", "reports/v14_validation/public_protocol.json; sealed_models.json; public_summary.json; public_comparisons.csv"),
        ("E3", "reports/v14_validation/public_error_analysis.json; public_per_class_recall.csv; public_regression_errors.csv"),
        ("E4", "reports/v14_validation/public_coverage.json; public_compute_coverage.csv; public/&lt;dataset&gt;/bundle/search_trace.json"),
        ("E5", "reports/v14_validation/pytest.xml (final); pytest_initial.xml (earlier run)"),
        ("E6", "reports/v14_validation/registry_execution_audit.json"),
        ("E7", "reports/v14_validation/optional_backend_checks.json; pysr_ready_check.json"),
        ("E8", "reports/v14_validation/independent_integration_probes.json"),
    ]
    for key,path in paths:
        report.paragraph(f"<b>[{key}]</b> {path}", "small", gap=4)
    report.paragraph("Names following the first full report path in an entry are in that same folder. Publication-point provenance: reports/v13_fresh/sources/published_comparators.json. Historical score/runtime records: reports/v13_fresh/primary_v13.csv.", "small", gap=7)
    report.paragraph('<b>[P1]</b> Classification benchmark reference: <link href="https://doi.org/10.1007/s10618-024-01022-1" color="#087E85">doi:10.1007/s10618-024-01022-1</link><br/><b>[P2]</b> Regression benchmark reference: <link href="https://doi.org/10.1007/s10618-024-01027-w" color="#087E85">doi:10.1007/s10618-024-01027-w</link>', "small", gap=8)
    report.paragraph("<b>Frozen plan identity:</b> "+e.plan["plan_sha256"][:32]+"<br/>"+e.plan["plan_sha256"][32:]+"<br/><b>Report generator:</b> scripts/build_v14_validation_report.py. Its input hashes are recorded in reports/v14_validation/guide_report_build.json.", "small", gap=0)


def build(root, output, draft=False):
    evidence = Evidence(root, draft=draft)
    report = Report(output, evidence)
    for render in (overview, installation, architecture, public_results, error_analysis,
                   search_diagnosis, verification, reproduce):
        render(report)
    report.finish()
    build_record = {
        "report": Path(output).name,
        "draft": draft,
        "pages": 8,
        "evidence_class": "development_re_evaluation",
        "plan_sha256": evidence.plan["plan_sha256"],
        "input_sha256": evidence.inputs,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "pdf_sha256": hashlib.sha256(Path(output).read_bytes()).hexdigest(),
        "public_outcomes_fabricated": False,
    }
    record_path = Path(output).with_suffix(".inputs.json") if draft else evidence.folder / "guide_report_build.json"
    record_path.write_text(json.dumps(build_record, indent=2)+"\n", encoding="utf-8")
    return build_record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draft", action="store_true", help="Layout draft with pending cells; never invent public results.")
    args = parser.parse_args(argv)
    result = build(args.root, args.output, args.draft)
    print(json.dumps({k:v for k,v in result.items() if k != "input_sha256"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
