"""Optional offline PDF export of a saved direct benchmark.

Only the public score and a small sample of failure rows are read. In particular,
question text and model output are always treated as text, never HTML or URLs.
"""

import csv
from html import escape
from importlib.util import find_spec
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
import stat
import threading
import unicodedata


_REGULAR = "ChameleonSans"
_BOLD = "ChameleonSansBold"
_PDF_LOCK = threading.RLock()  # ReportLab's TrueType subset registry is process-wide.
_INSTALL = "PDF export requires ReportLab. Install it with pip install 'chameleon-eval[pdf]'."


def _font_files():
    import reportlab

    # The analysis extra (and Docker) ships DejaVu. Minimal installs can use
    # local system fonts or ReportLab's own bundled Bitstream Vera.
    matplotlib = find_spec("matplotlib")
    if matplotlib and matplotlib.origin:
        fonts = Path(matplotlib.origin).parent / "mpl-data" / "fonts" / "ttf"
        yield fonts / "DejaVuSans.ttf", fonts / "DejaVuSans-Bold.ttf"
    for directory, regular, bold in (
        ("/usr/share/fonts/truetype/dejavu", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
        ("/System/Library/Fonts/Supplemental", "Arial.ttf", "Arial Bold.ttf"),
        ("C:/Windows/Fonts", "arial.ttf", "arialbd.ttf"),
        (Path(reportlab.__file__).parent / "fonts", "Vera.ttf", "VeraBd.ttf"),
    ):
        yield Path(directory) / regular, Path(directory) / bold


def check_pdf_support():
    """Check optional PDF dependencies and fonts before starting paid work."""
    try:
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFError, TTFont
    except ImportError:
        raise ImportError(_INSTALL) from None
    with _PDF_LOCK:
        if {_REGULAR, _BOLD}.issubset(pdfmetrics.getRegisteredFontNames()):
            return
        for regular, bold in _font_files():
            if not (regular.is_file() and bold.is_file()):
                continue
            try:
                faces = (TTFont(_REGULAR, str(regular)), TTFont(_BOLD, str(bold)))
            except (OSError, TTFError):
                continue
            for font in faces:
                # Vera supplies the micro sign glyph but omits its Greek alias.
                # Map the glyph while preserving Greek mu in searchable PDF text.
                if 0x03BC not in font.face.charWidths and 0xB5 in font.face.charWidths:
                    font.face.charWidths[0x03BC] = font.face.charWidths[0xB5]
                    font.face.charToGlyph[0x03BC] = font.face.charToGlyph[0xB5]
                pdfmetrics.registerFont(font)
            return
    raise ValueError("PDF fonts are unavailable. Reinstall ReportLab with its bundled Vera fonts.")


def _evidence(directory):
    directory = Path(directory)
    root = directory.parent if directory.name == "final_report" else directory
    if directory.is_symlink() or root.is_symlink():
        raise ValueError("Select a regular run folder to create a PDF.")
    score = directory / "score.json"
    evidence = root / "failures.csv"
    for path in (score, evidence):
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if info.st_nlink > 1 or not stat.S_ISREG(info.st_mode):
            raise ValueError("PDF evidence files cannot be symbolic links, hard links or special files.")
    if not score.is_file():
        raise ValueError("Select a saved benchmark run containing score.json.")
    summary = json.loads(score.read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or not summary.get("accuracy_by_miu"):
        raise ValueError("The saved score.json contains no benchmark levels.")
    examples = []
    if evidence.is_file():
        try:
            with evidence.open(encoding="utf-8", newline="") as stream:
                examples = list(islice(csv.DictReader(stream), 4))
        except csv.Error:
            # Long answers can exceed csv's process-wide field limit. Leave it
            # untouched and retry only the sample with the pandas C parser.
            import pandas as pd

            examples = pd.read_csv(
                evidence, engine="c", nrows=4, dtype=str, keep_default_na=False,
            ).to_dict(orient="records")
    return summary, examples


def _percent(number):
    return "N/A" if number is None else f"{number:.2%}"


def _usd(number):
    return "unavailable" if number is None else f"USD {number:,.6f}"


def render_pdf(directory) -> bytes:
    """Render a direct run or its final_report folder without changing any files."""
    check_pdf_support()
    try:
        summary, examples = _evidence(directory)
        with _PDF_LOCK:
            return _draw_report(summary, examples)
    except (KeyError, TypeError, AttributeError, IndexError, json.JSONDecodeError) as exc:
        raise ValueError("Unable to read the saved benchmark report. Check score.json and failures.csv.") from exc


def _draw_report(summary, examples):
    from reportlab.lib.colors import HexColor
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.platypus import (
        BaseDocTemplate, Frame, KeepTogether, LongTable, PageTemplate, Paragraph, Spacer, Table,
    )

    black, muted, teal = "#122C38", "#435D67", "#006D64"
    pale, tint, line = "#E3F6EF", "#F2F6F7", "#CFDEE0"
    width, height = A4
    margin = 42
    usable = width - 2 * margin
    supported = {name: pdfmetrics.getFont(name).face.charWidths for name in (_REGULAR, _BOLD)}
    unsupported = set()

    def paragraph(value, size=9, color=black, *, bold=False, after=0, align=0, limit=1000):
        font = _BOLD if bold else _REGULAR
        value = " ".join(unicodedata.normalize("NFC", str(value)).split())
        if len(value) > limit:
            value = value[:limit].rstrip() + "..."
        # Preserve unknown characters as explicit Unicode escapes, never empty boxes.
        unsupported.update(c for c in value if ord(c) not in supported[font])
        value = "".join(c if ord(c) in supported[font] else f"[U+{ord(c):04X}]" for c in value)
        return Paragraph(escape(value), ParagraphStyle(
            "text", fontName=font, fontSize=size, leading=size * 1.37, textColor=HexColor(color),
            spaceAfter=after, alignment=align, splitLongWords=True,
        ))

    def page(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(HexColor(teal))
        canvas.rect(margin, height - 43, 9, 9, fill=1, stroke=0)
        canvas.setFont(_BOLD, 9)
        canvas.drawString(margin + 16, height - 42, "CHAMELEON")
        canvas.setFillColor(HexColor(muted))
        canvas.setFont(_REGULAR, 8)
        canvas.drawRightString(width - margin, height - 42, "MODEL ROBUSTNESS   /   BENCHMARK REPORT")
        canvas.setStrokeColor(HexColor(line))
        canvas.line(margin, 43, width - margin, 43)
        canvas.drawString(margin, 28, "Chameleon   /   Model evaluation")
        canvas.drawRightString(width - margin, 28, f"Page {doc.page}")
        canvas.restoreState()

    output = BytesIO()
    doc = BaseDocTemplate(output, pagesize=A4, title="Chameleon Benchmark Report",
                          author="Chameleon", invariant=1)
    frame = Frame(margin, 56, usable, height - 118, leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    doc.addPageTemplates(PageTemplate("report", [frame], onPage=page))
    story = []

    def heading(title):
        item = paragraph(title, 14, bold=True, after=6)
        item.keepWithNext = True
        item.spaceBefore = 16
        story.append(item)

    def note(value):
        story.append(paragraph(value, 9, muted, after=5))

    score = summary["chameleon_score"]
    levels, coverage = summary["accuracy_by_miu"], summary["coverage"]
    review, design = summary["semantic_review"], summary["experimental_design"]
    scoring, plan = summary["scoring"], summary["sample_plan"]
    execution = summary.get("execution") or {}
    provider = summary.get("run_metadata", {}).get("provider", "provider unavailable")
    status = summary["status"].replace("_", " ")
    if summary.get("synthetic_demo"):
        status = "SYNTHETIC DEMO / " + status
    elif review["approved"] != review["expected"] and score is not None:
        status = "PROVISIONAL / unapproved variants"
    story.append(paragraph(summary["model"], 23, bold=True, after=4, limit=200))
    note(f"{provider}   /   {design['modality']}   /   {design['axis']} axis   /   {status.upper()}")
    story.append(Spacer(1, 8))
    values = [
        ("Chameleon Score", "Withheld" if score is None else f"{score:.2f} / 100"),
        ("Baseline accuracy", _percent(summary.get("baseline_accuracy"))),
        ("Responses", f"{coverage['completed']:,} / {coverage['expected']:,}"),
    ]
    kpis = [[
        [paragraph(label, 8, teal if not i else muted, bold=True, after=3),
         paragraph(value, 16 if len(value) < 15 else 12, teal if not i else black, bold=True)]
        for i, (label, value) in enumerate(values)
    ]]
    story.append(Table(kpis, colWidths=[usable * x for x in (0.36, 0.31, 0.33)], style=[
        ("BACKGROUND", (0, 0), (-1, -1), HexColor(tint)),
        ("BACKGROUND", (0, 0), (0, 0), HexColor(pale)),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(Spacer(1, 10))
    from chameleon.benchmark import PAIR_LABELS, PAIR_NOTE, explain_responses
    if breakdown := explain_responses(summary):
        note(breakdown)
    interval = summary.get("confidence_interval_95")
    if score is None:
        note("The score is withheld for incomplete coverage or rejected variants. Failed requests remain unscored.")
    elif interval and summary.get("question_count") != 1:
        note(f"95% question-bootstrap interval: {interval[0]:.2f} to {interval[1]:.2f}. "
             f"Accuracy retained on baseline-correct questions: {_percent(summary.get('answer_retention_on_baseline_correct'))}.")
    note(f"Original questions: {plan['questions']:,}. Target requests per model: {plan['substitution']}. "
         f"Approved variants: {review['approved']:,} of {review['expected']:,}.")
    correct = sum(row["correct"] for row in levels)
    note(f"Correct: {correct:,}. Incorrect: {coverage['completed'] - correct:,}. "
         f"Unanswered: {coverage['expected'] - coverage['completed']:,}.")

    heading("Accuracy by distortion")
    note("Each row describes one distortion strength. The selected accuracy and weight determine its contribution in points.")
    labels = ["μ", "Trials", "Correct", "Answered", "Mean", "Median", "Selected", "Weight", "Points"]
    rows = [[paragraph(label, 7.7, "#FFFFFF", bold=True, align=2 if i else 0)
             for i, label in enumerate(labels)]]
    for row in levels:
        values = [
            row["miu"], row.get("trial_count") or "varies", f"{row['correct']}/{row['expected']}",
            f"{row['completed']}/{row['expected']}", _percent(row.get("mean_accuracy")),
            _percent(row.get("median_accuracy")), _percent(row["accuracy"]), _percent(row["weight"]),
            "N/A" if row["weighted_contribution"] is None else f"{row['weighted_contribution']:.2f}",
        ]
        rows.append([paragraph(v, 8, teal if i == 6 else black, bold=i == 6, align=2 if i else 0)
                     for i, v in enumerate(values)])
    table_style = [
        ("BACKGROUND", (0, 0), (-1, 0), HexColor(black)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor(tint), HexColor("#FFFFFF")]),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, HexColor(line)),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    story.append(LongTable(rows, repeatRows=1, colWidths=[usable * p / 100 for p in (12, 8, 11, 13, 11, 11, 12, 11, 11)],
                           style=table_style))
    story.append(Spacer(1, 7))
    note("Counts use the planned denominator. N/A means unavailable. Rounding can affect the displayed sum.")
    pairs = summary.get("response_diagnostics", {}).get("by_mu")
    if pairs:
        heading("Changes from baseline")
        note(PAIR_NOTE)
        changes = [[paragraph(label, 7.7, "#FFFFFF", bold=True, align=2 if i else 0)
                    for i, label in enumerate(PAIR_LABELS.values())]]
        for row in pairs:
            changes.append([paragraph(row[key], 8, black, align=2 if i else 0)
                            for i, key in enumerate(PAIR_LABELS)])
        story.append(LongTable(changes, repeatRows=1, style=table_style,
                               colWidths=[usable * p / 100 for p in (12, 18, 20, 20, 16, 14)]))
        story.append(Spacer(1, 7))
    if summary.get("wording_audit"):
        from chameleon.wording import audit_note
        audit = summary["wording_audit"]
        heading("Observed wording changes")
        note(audit_note(audit))
        note("Median character trigram distance at the highest μ: "
             f"{_percent(audit['by_mu'][-1]['median_distance'])}. The full curve is in the Markdown report.")
    heading("How the score works")
    calculation = summary["calculation"]
    note(f"Aggregation: {scoring['aggregation'].replace('_', ' ')}. Weighting: {scoring['weighting']}. "
         f"The baseline at μ = 0 runs once per question. Answer policy: {scoring['answer_policy']}.")
    for key in ("per_mu", "weights", "final"):
        story.append(paragraph(calculation[key], 9, teal, bold=True, after=3))
    if summary.get("question_types", {}).get("reference_answer"):
        note("Reference answers: " + summary["answer_rules"]["reference_answer"])
    if summary.get("warnings"):
        for warning in summary["warnings"]:
            if any(token in warning for token in ("small question sample", "semantic review", "demonstration")):
                note(warning)

    heading("Run and usage")
    usage = summary.get("usage") or {}
    costs = summary.get("cost") or {}
    measured = summary.get("usage_coverage") or {}
    tokens = ", ".join(f"{label} {usage.get(label + '_tokens') if usage.get(label + '_tokens') is not None else 'unavailable'}"
                       for label in ("input", "output", "total"))
    coverage_text = (f"Usage data covers {measured['reported_requests']} of {measured['requests']} attempts, "
                     "including retries." if "reported_requests" in measured and "requests" in measured else "")
    note(f"Target tokens: {tokens}. {coverage_text}")
    def cost_text(kind):
        amount = _usd(costs.get(kind + "_usd"))
        count = costs.get(kind + "_requests")
        return amount if count is None else f"{amount} ({count} attempts)"
    note(f"Provider-reported cost: {cost_text('reported')}. "
         f"Estimated from measured tokens: {cost_text('estimated')}.")
    note(f"Run: {execution.get('run_id', 'unrecorded')}   /   {summary.get('created_at', '')}   /   {summary['score_version']}")

    heading("Failure evidence")
    counts = summary.get("failure_counts") or {}
    if counts:
        for category, count in counts.items():
            note(f"{category.replace('_', ' ').capitalize()}: {count:,}")
        note(f"Showing {len(examples)} of {sum(counts.values()):,} failures. Long fields are shortened. "
             "The full responses and statuses are in results.csv and failures.csv.")
    else:
        note("No incorrect or missing responses were recorded.")
    for row in examples:
        slot = f"Trial {row['trial_index']}" if row.get("trial_index") else row.get("distortion_id", "")
        identity = (f"{row['question_id']}   /   μ = {row['miu']}   /   {slot}   /   "
                    f"{row['failure_type'].replace('_', ' ')}")
        fields = [paragraph(identity, 10, teal, bold=True, after=5, limit=160)]
        for label, key in (("Original", "original_question"), ("Presented", "distorted_question"),
                           ("Choices", "options_json")):
            if key == "options_json" and row.get(key) in ("{}", "", None):
                continue
            fields.append(paragraph(f"{label}: {row.get(key) or '(empty)'}", 9, after=3, limit=260))
        expected, received = row.get("correct_answer") or "(empty)", row.get("model_answer") or "(empty)"
        if len(expected) + len(received) < 65 and row.get("question_type") == "multiple_choice":
            fields.append(paragraph(f"Expected: {expected}   /   Model: {received}", 9, after=3))
        else:
            fields.append(paragraph(f"Expected: {expected}", 9, after=3, limit=260))
            fields.append(paragraph(f"Model: {received}", 9, after=3, limit=260))
        fields.append(paragraph(f"Raw response: {row.get('raw_model_answer') or '(empty)'}", 9, after=3, limit=260))
        story.append(KeepTogether([Spacer(1, 6), *fields]))
    # Keep the section title and both hashes together at a page boundary.
    start = len(story)
    heading("Scope and reproducibility")
    note("The score measures correctness under these specific perturbations. Inspect the original and presented inputs "
         "before drawing conclusions about a failure. Compare only matched designs and scoring versions.")
    for label, key in (("Dataset", "dataset_sha256"), ("Experiment", "experiment_sha256")):
        if summary.get(key):
            story.append(paragraph(f"{label} SHA-256: {summary[key]}", 8, muted, after=3))
    if unsupported:
        note("Characters unavailable in the embedded font are printed as [U+code] Unicode values.")
    story[start:] = [KeepTogether(story[start:])]
    doc.build(story)
    return output.getvalue()
