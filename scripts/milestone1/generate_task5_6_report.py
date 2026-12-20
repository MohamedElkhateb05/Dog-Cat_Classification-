import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


def add_header_footer(canvas, document):
    canvas.saveState()
    width, height = A4
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(1.8 * cm, 1.1 * cm, "CSE480 Machine Vision - Tasks 5 and 6 Report")
    canvas.drawRightString(width - 1.8 * cm, 1.1 * cm, f"Page {document.page}")
    canvas.restoreState()


def paragraph(text, style):
    return Paragraph(text.replace("&", "&amp;"), style)


def make_pdf():
    report_dir = ROOT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = report_dir / "Tasks_5_and_6_Report.pdf"

    all_dir = ROOT / "features" / "all"
    dictionary = json.loads(
        (all_dir / "feature_dictionary_all.json").read_text(encoding="utf-8")
    )
    selection = json.loads(
        (ROOT / "results" / "milestone1" / "feature_selection" / "task1_4_feature_selection.json").read_text(
            encoding="utf-8"
        )
    )

    with (ROOT / "results" / "milestone1" / "feature_selection" / "task1_4_feature_selection.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="TitleCustom",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#17365D"),
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Subtitle",
            parent=styles["Normal"],
            alignment=TA_CENTER,
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#555555"),
            spaceAfter=18,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionCustom",
            parent=styles["Heading2"],
            fontSize=13,
            leading=16,
            textColor=colors.HexColor("#17365D"),
            spaceBefore=8,
            spaceAfter=6,
        )
    )

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=1.7 * cm,
        leftMargin=1.7 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="CSE480 Tasks 5 and 6 Report",
        author="Dog-Cat_Classification Project",
    )

    story = []
    story.append(Paragraph("CSE480: Machine Vision", styles["TitleCustom"]))
    story.append(
        Paragraph(
            "<b>Tasks 5 and 6 Report</b><br/>Feature Matrix, Feature Dictionary, and mRMR Selection",
            styles["Subtitle"],
        )
    )
    story.append(Spacer(1, 0.4 * cm))

    story.append(Paragraph("Executive Summary", styles["SectionCustom"]))
    summary_data = [
        ["Item", "Result"],
        ["Task 5", "Completed: ALL matrices and feature dictionary generated"],
        ["ALL feature count", "3096 (2228 handcrafted + 768 backbone + 100 BoVW)"],
        ["Task 6", "Completed: mRMR fitted on TRAIN for k = 20, 50, 100"],
        ["K-NN setting", "K = 15, cosine distance"],
        ["Best VAL result", "k = 100: 89.9457% accuracy"],
        ["Corresponding TEST result", "89.5067% accuracy"],
        ["Selected-feature source", "100% transformer-backbone features"],
    ]
    table = Table(summary_data, colWidths=[4.3 * cm, 11.4 * cm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#A6A6A6")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(table)

    story.append(Paragraph("Task 5: Feature Matrix and Dictionary", styles["SectionCustom"]))
    story.append(
        paragraph(
            "Task 5 concatenated the three existing feature methods in a fixed column order:",
            styles["BodyText"],
        )
    )
    story.append(
        paragraph(
            "<b>handcrafted</b> (2228 columns), <b>transformer_backbone</b> "
            "(768 columns), then <b>bovw</b> (100 columns).",
            styles["BodyText"],
        )
    )

    task5_data = [["Split", "Matrix shape", "Label shape", "Dtype"]]
    for split in ("train", "val", "test"):
        matrix = np.load(all_dir / f"X_all_{split}.npy", mmap_mode="r")
        labels = np.load(all_dir / f"y_{split}.npy", mmap_mode="r")
        task5_data.append(
            [split.upper(), str(matrix.shape), str(labels.shape), str(matrix.dtype)]
        )

    table = Table(task5_data, colWidths=[2.5 * cm, 5.0 * cm, 4.5 * cm, 3.5 * cm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#A6A6A6")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(table)

    story.append(Spacer(1, 0.25 * cm))
    story.append(
        paragraph(
            f"The feature dictionary contains {dictionary['n_features']} entries, with "
            "one entry per ALL matrix column. Its schema records index, name, method, "
            "family, computation, preprocessing, and resolution.",
            styles["BodyText"],
        )
    )

    story.append(PageBreak())
    story.append(Paragraph("Task 6: mRMR Feature Selection", styles["SectionCustom"]))
    mrmr = selection["mrmr"]
    story.append(
        paragraph(
            f"<b>Package:</b> {mrmr['package']} {mrmr['version']}<br/>"
            f"<b>Relevance:</b> ANOVA F-statistic ({mrmr['relevance']})<br/>"
            f"<b>Redundancy:</b> absolute Pearson correlation ({mrmr['redundancy']})<br/>"
            f"<b>Combination:</b> ratio - relevance divided by mean redundancy",
            styles["BodyText"],
        )
    )
    story.append(
        paragraph(
            "The selector was fitted on TRAIN only. TEST was used only after the k value "
            "and K-NN setting were chosen. No TEST information was used for fitting or selection.",
            styles["BodyText"],
        )
    )

    task6_data = [["k", "VAL Acc.", "VAL Macro-F1", "TEST Acc.", "TEST Macro-F1", "Selection time"]]
    for row in rows:
        task6_data.append(
            [
                row["k"],
                f"{float(row['val_accuracy']):.2%}",
                f"{float(row['val_macro_f1']):.2%}",
                f"{float(row['test_accuracy']):.2%}",
                f"{float(row['test_macro_f1']):.2%}",
                f"{float(row['selection_time_s']):.2f} s",
            ]
        )
    table = Table(
        task6_data,
        colWidths=[1.2 * cm, 2.8 * cm, 3.2 * cm, 2.8 * cm, 3.2 * cm, 2.8 * cm],
        repeatRows=1,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#A6A6A6")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(table)

    story.append(Spacer(1, 0.3 * cm))
    story.append(
        paragraph(
            "<b>Interpretation:</b> increasing k from 20 to 100 improved VAL accuracy "
            "from 82.74% to 89.95%. The k = 100 selection also achieved 89.51% TEST "
            "accuracy. Every selected feature at all three k values came from the frozen "
            "transformer backbone.",
            styles["BodyText"],
        )
    )

    story.append(Paragraph("Selected Feature Breakdown", styles["SectionCustom"]))
    breakdown = [["k", "Handcrafted", "Transformer Backbone", "BoVW"]]
    for k in ("20", "50", "100"):
        counts = selection["method_counts"][k]
        breakdown.append(
            [
                k,
                str(counts.get("handcrafted", 0)),
                str(counts.get("transformer_backbone", 0)),
                str(counts.get("bovw", 0)),
            ]
        )
    table = Table(breakdown, colWidths=[2.0 * cm, 4.0 * cm, 5.5 * cm, 3.0 * cm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#A6A6A6")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(table)

    story.append(PageBreak())
    story.append(Paragraph("Added and Updated Files", styles["SectionCustom"]))
    files = [
        ("src/feature_matrix.py", "Combines existing feature matrices and creates the ALL feature dictionary."),
        ("scripts/milestone1/run_task5.py", "Generates the three ALL .npy matrices and labels."),
        ("features/all/feature_dictionary_all.json", "JSON description of all 3096 ALL feature columns."),
        ("features/all/X_all_train.npy", "TRAIN ALL matrix: (2944, 3096), float32."),
        ("features/all/X_all_val.npy", "VAL ALL matrix: (736, 3096), float32."),
        ("features/all/X_all_test.npy", "TEST ALL matrix: (3669, 3096), float32."),
        ("features/all/y_train.npy", "TRAIN labels: (2944,), int64."),
        ("features/all/y_val.npy", "VAL labels: (736,), int64."),
        ("features/all/y_test.npy", "TEST labels: (3669,), int64."),
        ("src/mrmr_selection.py", "mRMR package metadata and TRAIN-only feature selection."),
        ("scripts/milestone1/run_task6.py", "Runs mRMR, evaluates k = 20/50/100, and writes outputs."),
        ("features/all/X_mrmr_k20_{train,val,test}.npy", "20-feature selected matrices."),
        ("features/all/X_mrmr_k50_{train,val,test}.npy", "50-feature selected matrices."),
        ("features/all/X_mrmr_k100_{train,val,test}.npy", "100-feature selected matrices."),
        ("results/milestone1/feature_selection/task1_4_feature_selection.csv", "Required Task 6 metric table."),
        ("results/milestone1/feature_selection/task1_4_feature_selection.json", "mRMR metadata and complete selected indices/names."),
        ("tests/test_feature_matrix.py", "Tests ALL matrix dimensions and dictionary output."),
        ("tests/test_mrmr_selection.py", "Tests mRMR package metadata and settings."),
        ("scripts/milestone1/generate_task5_6_report.py", "Reproducible PDF report generator."),
        ("report/Tasks_5_and_6_Report.pdf", "This PDF report."),
    ]
    file_data = [["File", "Purpose"]]
    for path, purpose in files:
        file_data.append([path, purpose])
    table = Table(file_data, colWidths=[7.2 * cm, 8.5 * cm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#A6A6A6")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Courier"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(table)

    story.append(PageBreak())
    story.append(Paragraph("Selected Feature Names", styles["SectionCustom"]))
    story.append(
        paragraph(
            "The following 100 names are stored completely in "
            "<b>results/milestone1/feature_selection/task1_4_feature_selection.json</b>. "
            "The k = 20 and k = 50 selections are prefixes of this k = 100 selection.",
            styles["BodyText"],
        )
    )

    names = selection["selected_features"]["100"]["names"]
    name_data = [["Order", "ALL index", "Feature name"]]
    for position, index in enumerate(selection["selected_features"]["100"]["indices"], start=1):
        name_data.append([str(position), str(index), names[position - 1]])
    table = Table(name_data, colWidths=[1.5 * cm, 2.5 * cm, 11.5 * cm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#B0B0B0")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (2, 1), (2, -1), "Courier"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("ALIGN", (0, 1), (1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(table)

    story.append(PageBreak())
    story.append(Paragraph("Verification and Reproduction", styles["SectionCustom"]))
    verification_data = [
        ["Check", "Status"],
        ["Feature matrix test", "Passed: 2 tests"],
        ["mRMR metadata test", "Passed: 1 test"],
        ["ALL matrix shape", "Verified: TRAIN (2944, 3096), VAL (736, 3096), TEST (3669, 3096)"],
        ["mRMR matrices", "Verified: k = 20/50/100 in float32"],
        ["Leakage control", "mRMR fitted on TRAIN; VAL used to choose k and K-NN setting"],
        ["TEST protocol", "Evaluated once for each k after selection and setting decisions"],
    ]
    table = Table(verification_data, colWidths=[4.2 * cm, 11.5 * cm], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#A6A6A6")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6FA")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(table)

    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("Commands", styles["SectionCustom"]))
    for command in (
        "python scripts/milestone1/run_task5.py",
        "python scripts/milestone1/run_task6.py",
        "python -m pytest -q tests/test_feature_matrix.py",
        "python -m pytest -q tests/test_mrmr_selection.py",
        "python scripts/milestone1/generate_task5_6_report.py",
    ):
        story.append(paragraph(f"<b>{command}</b>", styles["Code"]))

    doc.build(story, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
    return pdf_path


if __name__ == "__main__":
    print(make_pdf())
