"""
PDF Report Generation Module.

Uses ReportLab to generate a structured, downloadable PDF report containing
resume analysis, job description summary, match scores, skill gap results,
Explainable AI insights, and Gemini AI recommendations.
"""

import io
from datetime import datetime
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


NAVY = colors.HexColor("#1E3A8A")
PURPLE = colors.HexColor("#7C3AED")
SLATE = colors.HexColor("#334155")
LIGHT_BG = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")


def _safe(text: Any) -> str:
    """Escape XML special characters for ReportLab Paragraph safety."""
    return escape(str(text)) if text is not None else ""


def _add_bullet_list(
    story: List[Any],
    items: List[str],
    style: ParagraphStyle,
    empty_message: str = "None detected.",
    max_items: int = 15,
) -> None:
    """Append bulleted items or a clean fallback line to the PDF story."""
    if not items:
        story.append(Paragraph(f"<i>{_safe(empty_message)}</i>", style))
        return

    for item in items[:max_items]:
        story.append(Paragraph(f"• {_safe(item)}", style))


def generate_pdf_report(
    resume_data: Dict[str, Any],
    jd_data: Dict[str, Any],
    match_results: Dict[str, Any],
    xai_data: Dict[str, Any],
    recommendations_data: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Build a complete PDF evaluation report and return raw PDF bytes
    for direct download in Streamlit.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="AI Resume Match & Explainable AI Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        textColor=NAVY,
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10,
        textColor=SLATE,
        spaceAfter=14,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=NAVY,
        spaceBefore=14,
        spaceAfter=6,
    )
    subheading_style = ParagraphStyle(
        "SubHeading",
        parent=styles["Heading3"],
        fontSize=10.5,
        textColor=PURPLE,
        spaceBefore=8,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=3,
    )

    story: List[Any] = []

    # Header
    story.append(Paragraph("AI-Powered Resume Match Report", title_style))
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    filename = resume_data.get("filename", "Uploaded Resume")
    story.append(
        Paragraph(
            f"Resume File: <b>{_safe(filename)}</b> | Generated: {_safe(generated_at)}",
            subtitle_style,
        )
    )

    # 1. Score Summary Table
    scores = match_results.get("scores", {})
    final_score = scores.get("final_match_score", 0.0)
    keyword_score = scores.get("keyword_score", 0.0)
    semantic_score = scores.get("semantic_similarity_score", 0.0)

    story.append(Paragraph("1. Match Score Summary", heading_style))
    score_table_data = [
        ["Metric", "Score", "Weighted Contribution"],
        ["Final Job Match Score", f"{final_score:.2f} / 100", "Combined Total"],
        [
            "Keyword Matching Score",
            f"{keyword_score:.2f} / 100",
            f"+{scores.get('keyword_contribution', 0.0):.2f} pts",
        ],
        [
            "Semantic Similarity Score",
            f"{semantic_score:.2f} / 100",
            f"+{scores.get('semantic_contribution', 0.0):.2f} pts",
        ],
    ]
    score_table = Table(score_table_data, colWidths=[2.5 * inch, 1.8 * inch, 2.2 * inch])
    score_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("BACKGROUND", (0, 1), (-1, 1), LIGHT_BG),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("PADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(score_table)
    story.append(Spacer(1, 6))
    story.append(
        Paragraph(
            f"<i>{_safe(match_results.get('formula_note', ''))}</i>",
            body_style,
        )
    )

    # 2. Resume Analysis Summary
    story.append(Paragraph("2. Resume Analysis Summary", heading_style))
    sections = resume_data.get("sections", {})
    contact = sections.get("contact_info", {})
    contact_parts = [f"{k.title()}: {v}" for k, v in contact.items() if v]
    story.append(
        Paragraph(
            f"<b>Contact Details:</b> {_safe(' | '.join(contact_parts) if contact_parts else 'Not detected')}",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Extracted Technical Skills ({len(sections.get('technical_skills', []))}):</b> "
            f"{_safe(', '.join(sections.get('technical_skills', [])) or 'None detected')}",
            body_style,
        )
    )
    story.append(Paragraph("Education", subheading_style))
    _add_bullet_list(story, sections.get("education", []), body_style, "No education entries detected.", max_items=6)
    story.append(Paragraph("Work Experience", subheading_style))
    _add_bullet_list(story, sections.get("work_experience", []), body_style, "No work experience entries detected.", max_items=8)
    story.append(Paragraph("Projects", subheading_style))
    _add_bullet_list(story, sections.get("projects", []), body_style, "No project entries detected.", max_items=8)
    story.append(Paragraph("Certifications", subheading_style))
    _add_bullet_list(story, sections.get("certifications", []), body_style, "No certifications detected.", max_items=6)

    # 3. Job Description Analysis
    story.append(Paragraph("3. Job Description Analysis", heading_style))
    story.append(
        Paragraph(
            f"<b>Required Skills:</b> {_safe(', '.join(jd_data.get('required_skills', [])) or 'None specified')}",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Preferred Skills:</b> {_safe(', '.join(jd_data.get('preferred_skills', [])) or 'None specified')}",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Important Keywords:</b> {_safe(', '.join(jd_data.get('important_keywords', [])) or 'None extracted')}",
            body_style,
        )
    )
    story.append(Paragraph("Educational Qualifications", subheading_style))
    _add_bullet_list(story, jd_data.get("educational_qualifications", []), body_style, "None explicitly specified.", max_items=5)
    story.append(Paragraph("Experience Requirements", subheading_style))
    _add_bullet_list(story, jd_data.get("experience_requirements", []), body_style, "None explicitly specified.", max_items=5)

    # 4. Skill Gap Analysis
    story.append(Paragraph("4. Skill Gap Analysis", heading_style))
    skill_gap = match_results.get("skill_gap", {})
    story.append(
        Paragraph(
            f"<b>Matched Skills ({len(skill_gap.get('matched_skills', []))}):</b> "
            f"{_safe(', '.join(skill_gap.get('matched_skills', [])) or 'None')}",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Missing Skills ({len(skill_gap.get('missing_skills', []))}):</b> "
            f"{_safe(', '.join(skill_gap.get('missing_skills', [])) or 'None')}",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Additional Resume Skills ({len(skill_gap.get('additional_skills', []))}):</b> "
            f"{_safe(', '.join(skill_gap.get('additional_skills', [])) or 'None')}",
            body_style,
        )
    )

    # 5. Explainable AI (XAI) Results
    story.append(Paragraph("5. Explainable AI (XAI) Breakdown", heading_style))
    story.append(Paragraph("Positive Factors", subheading_style))
    _add_bullet_list(story, xai_data.get("positive_factors", []), body_style, "No positive factors recorded.")
    story.append(Paragraph("Score-Reducing Factors", subheading_style))
    _add_bullet_list(story, xai_data.get("negative_factors", []), body_style, "No negative factors recorded.")

    sem_interp = xai_data.get("semantic_interpretation", {})
    story.append(
        Paragraph(
            f"Semantic Alignment: {_safe(sem_interp.get('level', 'N/A'))}",
            subheading_style,
        )
    )
    _add_bullet_list(story, sem_interp.get("reasons", []), body_style)

    # 6. AI-Generated Recommendations
    story.append(Paragraph("6. AI-Powered Recommendations", heading_style))
    if recommendations_data and recommendations_data.get("success"):
        rec_sections = [
            ("Skills to Learn", "skills_to_learn"),
            ("Important Missing Keywords", "missing_keywords_to_add"),
            ("Resume Bullet Point Improvements", "bullet_point_improvements"),
            ("Project Description Improvements", "project_description_improvements"),
            ("Relevant Existing Strengths", "relevant_strengths"),
        ]
        has_structured = any(recommendations_data.get(key) for _, key in rec_sections)
        if has_structured:
            for label, key in rec_sections:
                story.append(Paragraph(label, subheading_style))
                _add_bullet_list(story, recommendations_data.get(key, []), body_style, "No suggestions generated.")
        elif recommendations_data.get("raw_text"):
            story.append(Paragraph(_safe(recommendations_data["raw_text"]), body_style))
    else:
        reason = (
            recommendations_data.get("error")
            if recommendations_data
            else "AI recommendations were not generated for this session."
        )
        story.append(Paragraph(f"<i>{_safe(reason)}</i>", body_style))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
