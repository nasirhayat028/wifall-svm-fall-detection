#!/usr/bin/env python3
"""Create the Phase 10 academic presentation from verified project results."""

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "presentation.pptx"
FIGURES = ROOT / "outputs" / "phase8" / "figures"

NAVY = RGBColor(24, 55, 96)
BLUE = RGBColor(41, 98, 168)
LIGHT = RGBColor(237, 243, 248)
WHITE = RGBColor(255, 255, 255)
DARK = RGBColor(38, 38, 38)
RED = RGBColor(180, 48, 48)


def set_slide_background(slide):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE


def add_title(slide, text):
    box = slide.shapes.add_textbox(Inches(0.6), Inches(0.25), Inches(12.1), Inches(0.6))
    frame = box.text_frame
    frame.clear()
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.size = Pt(28)
    paragraph.font.bold = True
    paragraph.font.color.rgb = NAVY


def add_footer(slide, number):
    box = slide.shapes.add_textbox(Inches(11.9), Inches(7.1), Inches(0.8), Inches(0.25))
    paragraph = box.text_frame.paragraphs[0]
    paragraph.text = str(number)
    paragraph.font.size = Pt(10)
    paragraph.font.color.rgb = RGBColor(120, 120, 120)
    paragraph.alignment = PP_ALIGN.RIGHT


def add_bullets(slide, title, bullets, left=0.7, top=1.1, width=11.9, height=5.7, font=22):
    add_title(slide, title)
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    for index, bullet in enumerate(bullets):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = bullet
        paragraph.level = 0
        paragraph.font.size = Pt(font)
        paragraph.font.color.rgb = DARK
        paragraph.space_after = Pt(10)


def add_image(slide, path, left, top, width, height):
    if path.is_file():
        slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(width), Inches(height))


def add_table(slide, title, headers, rows, font=14):
    add_title(slide, title)
    table = slide.shapes.add_table(
        len(rows) + 1,
        len(headers),
        Inches(0.7),
        Inches(1.2),
        Inches(12),
        Inches(5.6),
    ).table
    table.first_row = True
    for column, header in enumerate(headers):
        table.cell(0, column).text = header
    for row_number, row in enumerate(rows, start=1):
        for column, value in enumerate(row):
            table.cell(row_number, column).text = str(value)
    for row in table.rows:
        for cell in row.cells:
            cell.margin_left = Inches(0.05)
            cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.size = Pt(font)
                paragraph.font.color.rgb = DARK
    for cell in table.rows[0].cells:
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        for paragraph in cell.text_frame.paragraphs:
            paragraph.font.bold = True
            paragraph.font.color.rgb = WHITE
    return table


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    slide_number = 1

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    band = slide.shapes.add_shape(
        1, Inches(0), Inches(0), Inches(13.333), Inches(1.15)
    )
    band.fill.solid()
    band.fill.fore_color.rgb = NAVY
    band.line.fill.background()
    title = slide.shapes.add_textbox(Inches(0.8), Inches(1.65), Inches(11.7), Inches(1.5))
    title.text_frame.text = "WiFi CSI-Based Human Fall Detection\nUsing Support Vector Machine (SVM)"
    for paragraph in title.text_frame.paragraphs:
        paragraph.font.size = Pt(34)
        paragraph.font.bold = True
        paragraph.font.color.rgb = NAVY
        paragraph.alignment = PP_ALIGN.CENTER
    subtitle = slide.shapes.add_textbox(Inches(1.2), Inches(3.55), Inches(11), Inches(1.2))
    subtitle.text_frame.text = "Individual BS Computer Science Semester Project\nNigraan FYP problem domain"
    for paragraph in subtitle.text_frame.paragraphs:
        paragraph.font.size = Pt(20)
        paragraph.font.color.rgb = DARK
        paragraph.alignment = PP_ALIGN.CENTER
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_bullets(slide, "Problem Introduction", [
        "Fall detection is an important privacy-preserving monitoring problem.",
        "Existing recordings contain WiFi Channel State Information (CSI).",
        "Positive class: fall.",
        "Negative class: Jump, sit, stand, and walk.",
        "This project does not use live hardware or real-time deployment.",
    ])
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_bullets(slide, "Motivation and Objectives", [
        "Apply an individually implemented SVM to an FYP-related problem.",
        "Investigate participant-independent generalization.",
        "Compare raw and statistical CSI representations.",
        "Compare linear and approximate-RBF models.",
        "Report packet and recording outcomes without clinical or production claims.",
    ])
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_bullets(slide, "WiFi CSI Concept", [
        "CSI describes how radio signals change across packets and subcarriers.",
        "Each CSV packet contains a 104-value `data` field.",
        "Physical I/Q, amplitude, phase, or subcarrier meaning is undocumented.",
        "The project treats 104 values as positional numeric data.",
        "No CSI filtering or I/Q/phase conversion was assumed.",
    ])
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_table(slide, "WiFall Dataset Overview", [
        "Measure", "Fall", "Non-fall", "Total"
    ], [
        ["Recordings", "464", "464", "928"],
        ["Packet rows", "116,636", "116,305", "232,941"],
        ["Participants", "-", "-", "10"],
    ], font=16)
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_bullets(slide, "Dataset Challenges and Participant Imbalance", [
        "ID2 has 640 recordings: 320 fall and 320 non-fall.",
        "Each other participant has 32 recordings: 16 fall and 16 non-fall.",
        "ID2 contributes 68.97% of recordings and 68.64% of packets.",
        "Pooled metrics can be dominated by ID2.",
        "Participant macro metrics give each participant equal weight.",
    ])
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_bullets(slide, "Proposed Methodology", [
        "Validate labels and recording structure.",
        "Preserve recording and participant IDs.",
        "Create packet-level raw features.",
        "Create 16-value packet statistical features.",
        "Scale inside each training partition.",
        "Train and evaluate on participant-held-out folds.",
    ])
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_bullets(slide, "Participant-Aware LOPO Validation", [
        "Outer fold: hold out one of 10 participants.",
        "All packets from the held-out participant remain unseen.",
        "All packets from one recording remain in one partition.",
        "Inner 3-fold participant GroupKFold tunes C and gamma.",
        "Held-out participant is never used for tuning or fitting.",
        "Outer folds are Phase 7 independent evidence.",
    ])
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_bullets(slide, "Feature Extraction", [
        "Raw representation: 104 values per packet.",
        "Statistical representation: mean, variance, range, RMS, energy, percentiles, skewness, kurtosis.",
        "Raw representation preserves positional values but loses no source fields.",
        "Statistical representation loses subcarrier position.",
        "A 50-packet/25-packet window prototype was created but was not used for Phase 6 training.",
    ])
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_bullets(slide, "SVM Implementations", [
        "LinearSVC, 104 raw CSI features.",
        "LinearSVC, 16 statistical features.",
        "Nyström approximate RBF, 100 components, 16 statistical features, then LinearSVC.",
        "No exact RBF SVC run: full 232,941-row kernel method was considered excessively costly.",
        "Approximate RBF is not evidence for an exact RBF model.",
    ])
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_bullets(slide, "Experimental Setup", [
        "Random seed: 42.",
        "Inner score: balanced accuracy.",
        "C search: 0.01, 0.1, 1.0.",
        "Nyström gamma search: 0.001, 0.01, 0.1.",
        "Inner tuning sampled at most 32 packets per recording.",
        "Outer models used all outer-training packets.",
    ])
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_image(slide, FIGURES / "packet_model_comparison.png", 0.55, 1.2, 12.2, 5.6)
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_image(slide, FIGURES / "recording_model_comparison.png", 0.55, 1.2, 12.2, 5.6)
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_table(slide, "Packet-Level Pooled Results", [
        "Model", "Balanced accuracy", "Recall", "F1", "False negatives"
    ], [
        ["Raw LinearSVC", "0.503061", "0.504484", "0.504123", "57,795"],
        ["Statistical LinearSVC", "0.571889", "0.633981", "0.597308", "42,691"],
        ["Approximate RBF", "0.622726", "0.639502", "0.629297", "42,047"],
    ], font=16)
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_table(slide, "Recording-Level Majority-Vote Results", [
        "Model", "Balanced accuracy", "Recall", "Specificity", "False negatives"
    ], [
        ["Raw LinearSVC", "0.529095", "0.521552", "0.536638", "222"],
        ["Statistical LinearSVC", "0.711207", "0.795259", "0.627155", "95"],
        ["Approximate RBF", "0.795259", "0.840517", "0.750000", "74"],
    ], font=16)
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_image(slide, FIGURES / "packet_participant_recall_specificity.png", 0.55, 1.15, 12.2, 5.7)
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_bullets(slide, "Error Analysis", [
        "Approximate RBF recording false negatives: 74.",
        "Approximate RBF recording false positives: 116.",
        "ID2 dominated absolute packet errors and recording totals.",
        "Packet and recording units must not be mixed.",
        "Majority voting improved recording accuracy but was untrained.",
        "Participant-level class-direction bias remained highly visible.",
    ])
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_bullets(slide, "Limitations and Conclusion", [
        "No clinical or production validation.",
        "104 CSI values remain physically undocumented.",
        "Only 10 participants and correlated packet rows.",
        "Exact RBF and exact probability calibration were not performed.",
        "Approximate RBF was strongest in the existing results, but remains limited evidence.",
        "Future work: provenance, exact-RBF feasibility, event-level modeling, confidence intervals.",
    ])
    add_footer(slide, slide_number)

    slide_number += 1
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_slide_background(slide)
    add_bullets(slide, "References", [
        "[1] Wang, Wu, Ni, IEEE TMC 2017, DOI: 10.1109/TMC.2016.2557792.",
        "[2] Han, Wu, Wang, Ni, IEEE INFOCOM 2014, DOI: 10.1109/INFOCOM.2014.6847948.",
        "[3] Cortes and Vapnik, Support-vector networks, Machine Learning 1995.",
        "[4] Pedregosa et al., scikit-learn: Machine Learning in Python, JMLR 2011.",
        "[5] Williams and Seeger, Nyström kernel approximation, NIPS 2001.",
    ], font=18)
    add_footer(slide, slide_number)

    prs.save(OUTPUT)
    print("presentation:", OUTPUT)
    print("slides:", len(prs.slides))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
