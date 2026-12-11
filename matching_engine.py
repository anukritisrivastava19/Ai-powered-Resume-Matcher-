"""
Resume Matching Engine and Skill Gap Analysis Module.

Performs:
- Keyword and skill matching between a parsed resume and analyzed job description.
- Semantic similarity scoring using Sentence Transformers and Scikit-learn cosine similarity.
- Final Job Match Score calculation using the project-defined configurable formula:
    Final Match Score = (0.60 * Keyword Score) + (0.40 * Semantic Similarity Score)
- Skill gap categorization into Matched, Missing, and Additional skills.
"""

import re
from typing import Any, Dict, List, Optional

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from modules.resume_parser import normalize_skill


DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_KEYWORD_WEIGHT = 0.60
DEFAULT_SEMANTIC_WEIGHT = 0.40

_EMBEDDING_MODEL_INSTANCE: Optional[SentenceTransformer] = None


def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model."""
    global _EMBEDDING_MODEL_INSTANCE
    if _EMBEDDING_MODEL_INSTANCE is None:
        _EMBEDDING_MODEL_INSTANCE = SentenceTransformer(model_name)
    return _EMBEDDING_MODEL_INSTANCE


def _term_in_text(term: str, text_lower: str) -> bool:
    """Check whether a skill or keyword appears in text with safe word boundaries."""
    term_lower = term.lower().strip()
    if not term_lower:
        return False

    # Escape special regex chars (e.g., C++, C#, .NET, Node.js)
    escaped = re.escape(term_lower)
    pattern = rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])"
    return bool(re.search(pattern, text_lower))


def _find_evidence_lines(skill: str, raw_text: str, max_lines: int = 2) -> List[str]:
    """Return verbatim lines from the resume where a matched skill appears."""
    evidence: List[str] = []
    skill_lower = skill.lower()
    for line in raw_text.splitlines():
        cleaned = re.sub(r"\s+", " ", line).strip()
        if not cleaned:
            continue
        if _term_in_text(skill_lower, cleaned.lower()):
            evidence.append(cleaned)
            if len(evidence) >= max_lines:
                break
    return evidence


def compute_semantic_similarity(text_a: str, text_b: str) -> float:
    """
    Compute semantic similarity (0 to 100) between two texts using
    Sentence Transformers embeddings and Scikit-learn cosine similarity.
    """
    if not text_a or not text_a.strip() or not text_b or not text_b.strip():
        return 0.0

    model = get_embedding_model()
    embeddings = model.encode([text_a, text_b])
    sim_matrix = cosine_similarity([embeddings[0]], [embeddings[1]])
    raw_sim = float(sim_matrix[0][0])

    # Clamp to [0.0, 1.0] before scaling to 0-100
    clamped = max(0.0, min(1.0, raw_sim))
    return round(clamped * 100.0, 2)


def run_matching(
    resume_data: Dict[str, Any],
    jd_data: Dict[str, Any],
    keyword_weight: float = DEFAULT_KEYWORD_WEIGHT,
    semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
) -> Dict[str, Any]:
    """
    Compare a parsed resume against an analyzed job description and compute
    keyword match score, semantic similarity score, final match score, and skill gaps.
    """
    if not resume_data or not resume_data.get("success"):
        return {"success": False, "error": "Valid parsed resume data is required."}
    if not jd_data or not jd_data.get("success"):
        return {"success": False, "error": "Valid analyzed job description data is required."}

    if abs((keyword_weight + semantic_weight) - 1.0) > 1e-6:
        return {
            "success": False,
            "error": "Keyword weight and semantic weight must sum to 1.0.",
        }

    resume_text = resume_data.get("raw_text", "")
    resume_text_lower = resume_text.lower()
    resume_sections = resume_data.get("sections", {})
    resume_skills: List[str] = resume_sections.get("technical_skills", [])

    # Normalize resume skills lookup map (lowercase -> display)
    resume_skills_map: Dict[str, str] = {}
    for skill in resume_skills:
        norm = normalize_skill(skill)
        if norm:
            resume_skills_map[norm.lower()] = norm

    jd_required_skills: List[str] = jd_data.get("required_skills", [])
    jd_preferred_skills: List[str] = jd_data.get("preferred_skills", [])
    jd_all_skills: List[str] = jd_data.get("all_skills", [])
    jd_keywords: List[str] = jd_data.get("important_keywords", [])

    # 1. Skill Gap Analysis (Matched, Missing, Additional)
    matched_skills: List[str] = []
    missing_required_skills: List[str] = []
    missing_preferred_skills: List[str] = []

    jd_all_skills_lower = set()
    for skill in jd_required_skills:
        low = skill.lower()
        jd_all_skills_lower.add(low)
        if low in resume_skills_map or _term_in_text(skill, resume_text_lower):
            matched_skills.append(skill)
        else:
            missing_required_skills.append(skill)

    for skill in jd_preferred_skills:
        low = skill.lower()
        if low in jd_all_skills_lower:
            continue
        jd_all_skills_lower.add(low)
        if low in resume_skills_map or _term_in_text(skill, resume_text_lower):
            matched_skills.append(skill)
        else:
            missing_preferred_skills.append(skill)

    missing_skills = missing_required_skills + missing_preferred_skills

    # Additional skills in resume not listed in JD skills
    matched_lower = {s.lower() for s in matched_skills}
    additional_skills = [
        display
        for low, display in sorted(resume_skills_map.items(), key=lambda x: x[0])
        if low not in jd_all_skills_lower and low not in matched_lower
    ]

    # Collect verbatim resume evidence lines for matched skills
    matched_skill_evidence: Dict[str, List[str]] = {
        skill: _find_evidence_lines(skill, resume_text)
        for skill in matched_skills
    }

    # 2. Keyword Matching Score (0-100)
    # Build unified target keyword list from JD skills + important keywords
    target_keywords_map: Dict[str, str] = {}
    for term in jd_all_skills + jd_keywords:
        norm = normalize_skill(term)
        if norm:
            target_keywords_map[norm.lower()] = norm

    matched_keywords: List[str] = []
    missing_keywords: List[str] = []
    for low, display in target_keywords_map.items():
        if low in resume_skills_map or _term_in_text(display, resume_text_lower):
            matched_keywords.append(display)
        else:
            missing_keywords.append(display)

    total_target_keywords = len(target_keywords_map)
    if total_target_keywords > 0:
        keyword_score = round((len(matched_keywords) / total_target_keywords) * 100.0, 2)
    else:
        keyword_score = 0.0

    # 3. Semantic Similarity Score (0-100)
    jd_text = jd_data.get("raw_text", "")
    try:
        semantic_score = compute_semantic_similarity(resume_text, jd_text)

        # Compute section-level semantic relevance for transparent XAI
        exp_text = "\n".join(resume_sections.get("work_experience", []))
        proj_text = "\n".join(resume_sections.get("projects", []))
        edu_text = "\n".join(resume_sections.get("education", []))

        experience_similarity = (
            compute_semantic_similarity(exp_text, jd_text) if exp_text.strip() else None
        )
        projects_similarity = (
            compute_semantic_similarity(proj_text, jd_text) if proj_text.strip() else None
        )
        education_similarity = (
            compute_semantic_similarity(edu_text, jd_text) if edu_text.strip() else None
        )
    except Exception as exc:
        return {
            "success": False,
            "error": f"Failed to compute semantic similarity using Sentence Transformers: {exc}",
        }

    # 4. Final Job Match Score (Project-defined configurable formula)
    keyword_contribution = round(keyword_weight * keyword_score, 2)
    semantic_contribution = round(semantic_weight * semantic_score, 2)
    final_match_score = round(
        max(0.0, min(100.0, keyword_contribution + semantic_contribution)),
        2,
    )

    return {
        "success": True,
        "error": None,
        "formula_note": (
            f"Final Match Score = ({keyword_weight:.2f} x Keyword Score) + "
            f"({semantic_weight:.2f} x Semantic Similarity Score). "
            "Note: This is a project-defined formula and not a universal industry-standard scoring method."
        ),
        "weights": {
            "keyword_weight": keyword_weight,
            "semantic_weight": semantic_weight,
        },
        "scores": {
            "final_match_score": final_match_score,
            "keyword_score": keyword_score,
            "semantic_similarity_score": semantic_score,
            "keyword_contribution": keyword_contribution,
            "semantic_contribution": semantic_contribution,
        },
        "section_similarity": {
            "work_experience": experience_similarity,
            "projects": projects_similarity,
            "education": education_similarity,
        },
        "keywords": {
            "total_target_keywords": total_target_keywords,
            "matched_keywords": matched_keywords,
            "missing_keywords": missing_keywords,
        },
        "skill_gap": {
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "missing_required_skills": missing_required_skills,
            "missing_preferred_skills": missing_preferred_skills,
            "additional_skills": additional_skills,
            "matched_skill_evidence": matched_skill_evidence,
        },
    }
