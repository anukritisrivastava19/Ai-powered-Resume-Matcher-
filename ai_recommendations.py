"""
AI-Powered Recommendations Module.

Integrates the Google Gemini API (via google-genai) to provide personalized,
honest resume improvement recommendations grounded strictly in the uploaded
resume, job description, and calculated matching results.
Gracefully handles missing API keys or API failures without crashing the app.
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"


def get_gemini_api_key() -> Optional[str]:
    """Load GEMINI_API_KEY from .env or environment variables."""
    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    return api_key


def generate_gemini_text(
    prompt: str,
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Shared helper to call the Gemini API safely.

    Returns (response_text, error_message).
    """
    api_key = get_gemini_api_key()
    if not api_key:
        return None, (
            "Gemini API key is not configured. Copy `.env.example` to `.env` and add "
            "your `GEMINI_API_KEY` to enable Gemini-powered features. All core matching "
            "and XAI features continue to work without it."
        )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
        text = getattr(response, "text", None)
        if not text or not text.strip():
            return None, "Gemini API returned an empty response. Please try again."
        return text.strip(), None
    except Exception as exc:
        return None, f"Gemini API request failed: {exc}"


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON from a Gemini response, stripping optional markdown fences."""
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return None


def _ensure_list(value: Any) -> List[str]:
    """Normalize a JSON field into a clean list of non-empty strings."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def generate_recommendations(
    resume_data: Dict[str, Any],
    jd_data: Dict[str, Any],
    match_results: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Generate personalized, non-fabricated recommendations using the Gemini API
    based on the actual resume, job description, and calculated match results.
    """
    if not resume_data or not resume_data.get("success"):
        return {"success": False, "error": "Please upload and parse a resume first."}
    if not jd_data or not jd_data.get("success"):
        return {"success": False, "error": "Please analyze a job description first."}
    if not match_results or not match_results.get("success"):
        return {"success": False, "error": "Please run the matching analysis first."}

    sections = resume_data.get("sections", {})
    scores = match_results.get("scores", {})
    skill_gap = match_results.get("skill_gap", {})
    keywords = match_results.get("keywords", {})

    prompt = f"""
You are a career coach and technical recruiter helping a candidate tailor their resume honestly.

STRICT RULES:
1. Base every recommendation ONLY on the provided resume, job description, and calculated match results.
2. NEVER fabricate or suggest claiming fake skills, experience, projects, certifications, or metrics.
3. For bullet point and project improvements, reference actual items present in the resume (if any) and show how to phrase or highlight real work more clearly.
4. Keep suggestions practical, specific, and concise.
5. When a bullet point or project improvement rewrites an actual resume line, format that item exactly as: Original: <exact resume text> | Improved: <rewritten version using only facts already in the resume>. If there is no suitable resume line to rewrite, give a plain tip instead.

CALCULATED MATCH RESULTS:
- Final Match Score: {scores.get("final_match_score", 0)}/100
- Keyword Score: {scores.get("keyword_score", 0)}/100
- Semantic Similarity Score: {scores.get("semantic_similarity_score", 0)}/100
- Matched Skills: {skill_gap.get("matched_skills", [])}
- Missing Skills: {skill_gap.get("missing_skills", [])}
- Additional Resume Skills: {skill_gap.get("additional_skills", [])}
- Missing Keywords: {keywords.get("missing_keywords", [])}

EXTRACTED RESUME SECTIONS:
- Technical Skills: {sections.get("technical_skills", [])}
- Work Experience: {sections.get("work_experience", [])[:25]}
- Projects: {sections.get("projects", [])[:25]}
- Education: {sections.get("education", [])[:10]}
- Certifications: {sections.get("certifications", [])[:10]}

JOB DESCRIPTION EXCERPT:
{jd_data.get("raw_text", "")[:3500]}

Return a valid JSON object with EXACTLY these 5 keys, each mapping to a list of 3 to 5 concise string items:
{{
  "skills_to_learn": ["..."],
  "missing_keywords_to_add": ["..."],
  "bullet_point_improvements": ["..."],
  "project_description_improvements": ["..."],
  "relevant_strengths": ["..."]
}}
"""

    raw_response, error = generate_gemini_text(prompt)
    if error:
        return {
            "success": False,
            "error": error,
            "api_configured": get_gemini_api_key() is not None,
        }

    parsed = _extract_json_block(raw_response or "")
    if parsed:
        return {
            "success": True,
            "error": None,
            "api_configured": True,
            "skills_to_learn": _ensure_list(parsed.get("skills_to_learn")),
            "missing_keywords_to_add": _ensure_list(parsed.get("missing_keywords_to_add")),
            "bullet_point_improvements": _ensure_list(parsed.get("bullet_point_improvements")),
            "project_description_improvements": _ensure_list(parsed.get("project_description_improvements")),
            "relevant_strengths": _ensure_list(parsed.get("relevant_strengths")),
            "raw_text": raw_response,
        }

    # Graceful fallback if model returned readable prose instead of strict JSON
    return {
        "success": True,
        "error": None,
        "api_configured": True,
        "skills_to_learn": [],
        "missing_keywords_to_add": [],
        "bullet_point_improvements": [],
        "project_description_improvements": [],
        "relevant_strengths": [],
        "raw_text": raw_response,
    }
