"""
Explainable AI (XAI) Module.

Provides transparent, deterministic explanations for why a resume received
a given Job Match Score:
- Exact mathematical score contribution decomposition
- Positive and negative matching factors derived from real metrics
- Verbatim matched skill evidence and missing skill details
- Relevance of projects and work experience to the job description
- Reasons behind semantic similarity levels
- Plotly charts for visual explanation
- Optional Gemini natural-language summary grounded in actual results
"""

from typing import Any, Dict, List, Optional, Tuple

import plotly.graph_objects as go

from modules.ai_recommendations import generate_gemini_text


def _interpret_semantic_similarity(
    semantic_score: float,
    matched_count: int,
    missing_count: int,
    exp_sim: Optional[float],
    proj_sim: Optional[float],
) -> Tuple[str, List[str]]:
    """Explain why semantic similarity is high, moderate, or low using observed metrics."""
    if semantic_score >= 75:
        level = "High Semantic Alignment"
    elif semantic_score >= 50:
        level = "Moderate Semantic Alignment"
    else:
        level = "Low Semantic Alignment"

    reasons: List[str] = [
        f"Overall document cosine similarity between your resume and the job description is {semantic_score:.2f}%."
    ]

    if matched_count > 0:
        reasons.append(
            f"Shared domain vocabulary across {matched_count} matched skill(s) strengthens embedding alignment."
        )
    if missing_count > 0:
        reasons.append(
            f"{missing_count} skill(s) mentioned in the job description were not detected in your resume, "
            "which reduces contextual overlap."
        )

    if exp_sim is not None:
        reasons.append(
            f"Work Experience section semantic similarity to the JD is {exp_sim:.2f}%."
        )
    else:
        reasons.append(
            "No dedicated Work Experience section was detected, so experience phrasing could not contribute separately."
        )

    if proj_sim is not None:
        reasons.append(
            f"Projects section semantic similarity to the JD is {proj_sim:.2f}%."
        )
    else:
        reasons.append(
            "No dedicated Projects section was detected, reducing domain-specific project context in the embeddings."
        )

    return level, reasons


def generate_xai_explanation(
    resume_data: Dict[str, Any],
    jd_data: Dict[str, Any],
    match_results: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Build a transparent, mathematically consistent explanation of the Job Match Score.
    """
    if not match_results or not match_results.get("success"):
        return {"success": False, "error": "Matching results are required for XAI analysis."}

    scores = match_results["scores"]
    weights = match_results["weights"]
    keywords = match_results["keywords"]
    skill_gap = match_results["skill_gap"]
    section_sim = match_results["section_similarity"]

    final_score = scores["final_match_score"]
    keyword_score = scores["keyword_score"]
    semantic_score = scores["semantic_similarity_score"]
    kw_weight = weights["keyword_weight"]
    sem_weight = weights["semantic_weight"]

    kw_contrib = scores["keyword_contribution"]
    sem_contrib = scores["semantic_contribution"]
    kw_gap = round(max(0.0, (kw_weight * 100.0) - kw_contrib), 2)
    sem_gap = round(max(0.0, (sem_weight * 100.0) - sem_contrib), 2)

    matched_skills = skill_gap["matched_skills"]
    missing_skills = skill_gap["missing_skills"]
    missing_required = skill_gap["missing_required_skills"]
    missing_preferred = skill_gap["missing_preferred_skills"]
    additional_skills = skill_gap["additional_skills"]
    matched_evidence = skill_gap["matched_skill_evidence"]

    matched_kw = keywords["matched_keywords"]
    missing_kw = keywords["missing_keywords"]
    total_kw = keywords["total_target_keywords"]

    exp_sim = section_sim.get("work_experience")
    proj_sim = section_sim.get("projects")
    edu_sim = section_sim.get("education")

    # 1. Positive Factors (strictly observed)
    positive_factors: List[str] = []
    if total_kw > 0 and len(matched_kw) > 0:
        positive_factors.append(
            f"Matched {len(matched_kw)} out of {total_kw} target JD keywords/skills "
            f"({keyword_score:.2f}% keyword score), contributing +{kw_contrib:.2f} points."
        )
    if matched_skills:
        sample = ", ".join(matched_skills[:8])
        suffix = f" (+{len(matched_skills) - 8} more)" if len(matched_skills) > 8 else ""
        positive_factors.append(
            f"Verified {len(matched_skills)} job-relevant skill(s) in your resume: {sample}{suffix}."
        )
    if semantic_score >= 50:
        positive_factors.append(
            f"Semantic similarity of {semantic_score:.2f}% shows meaningful contextual alignment, "
            f"contributing +{sem_contrib:.2f} points."
        )
    elif sem_contrib > 0:
        positive_factors.append(
            f"Contextual overlap from overall resume phrasing contributed +{sem_contrib:.2f} points "
            f"({semantic_score:.2f}% semantic similarity)."
        )
    if proj_sim is not None and proj_sim >= 45:
        positive_factors.append(
            f"Your Projects section aligns with the job description at {proj_sim:.2f}% semantic similarity."
        )
    if exp_sim is not None and exp_sim >= 45:
        positive_factors.append(
            f"Your Work Experience section aligns with the job description at {exp_sim:.2f}% semantic similarity."
        )
    if additional_skills:
        positive_factors.append(
            f"You bring {len(additional_skills)} additional technical skill(s) beyond the JD "
            f"(e.g., {', '.join(additional_skills[:5])})."
        )

    # 2. Negative / Score-Reducing Factors (strictly observed)
    negative_factors: List[str] = []
    if kw_gap > 0 and missing_kw:
        sample_kw = ", ".join(missing_kw[:8])
        suffix = f" (+{len(missing_kw) - 8} more)" if len(missing_kw) > 8 else ""
        negative_factors.append(
            f"Missing {len(missing_kw)} of {total_kw} target JD keywords reduced the weighted score by "
            f"-{kw_gap:.2f} points (missing: {sample_kw}{suffix})."
        )
    if missing_required:
        negative_factors.append(
            f"Missing {len(missing_required)} required skill(s) from the JD: {', '.join(missing_required)}."
        )
    if missing_preferred:
        negative_factors.append(
            f"Missing {len(missing_preferred)} preferred/bonus skill(s): {', '.join(missing_preferred)}."
        )
    if sem_gap > 0:
        negative_factors.append(
            f"Semantic distance between resume text and JD reduced the weighted score by -{sem_gap:.2f} points "
            f"(out of {sem_weight * 100:.0f} maximum semantic points)."
        )
    if exp_sim is None:
        negative_factors.append(
            "No Work Experience section was parsed from the resume."
        )
    elif exp_sim < 45:
        negative_factors.append(
            f"Work Experience section has relatively low semantic similarity ({exp_sim:.2f}%) to the JD."
        )
    if proj_sim is None:
        negative_factors.append(
            "No Projects section was parsed from the resume."
        )
    elif proj_sim < 45:
        negative_factors.append(
            f"Projects section has relatively low semantic similarity ({proj_sim:.2f}%) to the JD."
        )

    semantic_level, semantic_reasons = _interpret_semantic_similarity(
        semantic_score, len(matched_skills), len(missing_skills), exp_sim, proj_sim
    )

    # 3. Transparent Contribution Breakdown Table
    contribution_breakdown = [
        {
            "component": f"Keyword Match ({kw_weight * 100:.0f}% weight)",
            "raw_score": keyword_score,
            "earned_points": kw_contrib,
            "missed_points": kw_gap,
            "max_points": round(kw_weight * 100.0, 2),
        },
        {
            "component": f"Semantic Similarity ({sem_weight * 100:.0f}% weight)",
            "raw_score": semantic_score,
            "earned_points": sem_contrib,
            "missed_points": sem_gap,
            "max_points": round(sem_weight * 100.0, 2),
        },
    ]

    return {
        "success": True,
        "error": None,
        "final_score": final_score,
        "positive_factors": positive_factors,
        "negative_factors": negative_factors,
        "contribution_breakdown": contribution_breakdown,
        "matched_skill_evidence": matched_evidence,
        "missing_required_skills": missing_required,
        "missing_preferred_skills": missing_preferred,
        "section_relevance": {
            "work_experience": exp_sim,
            "projects": proj_sim,
            "education": edu_sim,
        },
        "semantic_interpretation": {
            "level": semantic_level,
            "reasons": semantic_reasons,
        },
    }


def create_contribution_breakdown_chart(xai_data: Dict[str, Any]) -> go.Figure:
    """Create a stacked horizontal bar chart showing earned vs missed points by component."""
    rows = xai_data.get("contribution_breakdown", [])
    components = [r["component"] for r in rows]
    earned = [r["earned_points"] for r in rows]
    missed = [r["missed_points"] for r in rows]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Earned Contribution",
            y=components,
            x=earned,
            orientation="h",
            marker_color="#1E3A8A",
            text=[f"+{v:.1f}" for v in earned],
            textposition="inside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Unclaimed Potential (Gap)",
            y=components,
            x=missed,
            orientation="h",
            marker_color="#CBD5E1",
            text=[f"-{v:.1f}" for v in missed],
            textposition="inside",
        )
    )
    fig.update_layout(
        barmode="stack",
        title="Transparent Score Contribution Breakdown (Out of 100 Points)",
        xaxis_title="Points",
        xaxis=dict(range=[0, 65]),
        height=300,
        margin=dict(l=20, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_section_relevance_chart(xai_data: Dict[str, Any]) -> go.Figure:
    """Create a bar chart showing semantic relevance of resume sections to the JD."""
    rel = xai_data.get("section_relevance", {})
    labels = ["Work Experience", "Projects", "Education"]
    keys = ["work_experience", "projects", "education"]
    values = [rel.get(k) if rel.get(k) is not None else 0.0 for k in keys]
    colors = ["#1E3A8A", "#7C3AED", "#0EA5E9"]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=[
                f"{rel.get(k):.1f}%" if rel.get(k) is not None else "Not Detected"
                for k in keys
            ],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Resume Section Semantic Relevance to Job Description",
        yaxis_title="Cosine Similarity (%)",
        yaxis=dict(range=[0, 105]),
        height=320,
        margin=dict(l=20, r=20, t=50, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def generate_gemini_xai_summary(
    match_results: Dict[str, Any],
    xai_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Use Gemini API to produce a plain-English explanation strictly from calculated XAI numbers.
    Gracefully returns an error message if Gemini API is unconfigured or fails.
    """
    scores = match_results.get("scores", {})
    skill_gap = match_results.get("skill_gap", {})

    prompt = f"""
Explain the following Resume Match Score clearly to a BTech student in 4-6 concise bullet points.

STRICT RULES:
- Use ONLY the exact numbers and facts below.
- Do NOT invent scores, skills, evidence, or claim SHAP/LIME was used.
- Keep the tone encouraging, factual, and clear.

DATA:
- Final Match Score: {scores.get("final_match_score")}/100
- Keyword Match Score: {scores.get("keyword_score")}/100 (contributed {scores.get("keyword_contribution")} points)
- Semantic Similarity Score: {scores.get("semantic_similarity_score")}/100 (contributed {scores.get("semantic_contribution")} points)
- Matched Skills: {skill_gap.get("matched_skills", [])}
- Missing Required Skills: {skill_gap.get("missing_required_skills", [])}
- Missing Preferred Skills: {skill_gap.get("missing_preferred_skills", [])}
- Section Relevance (%): {xai_data.get("section_relevance", {})}
- Positive Factors: {xai_data.get("positive_factors", [])}
- Score-Reducing Factors: {xai_data.get("negative_factors", [])}
"""
    text, error = generate_gemini_text(prompt)
    if error:
        return {"success": False, "summary": None, "error": error}
    return {"success": True, "summary": text, "error": None}
