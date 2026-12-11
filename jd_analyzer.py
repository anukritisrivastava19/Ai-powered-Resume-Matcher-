"""
Job Description Analysis Module.

Analyzes pasted job descriptions to extract required skills, preferred skills,
educational qualifications, experience requirements, job responsibilities,
and important keywords using spaCy NLP and rule-based section parsing.
"""

import re
from collections import Counter
from typing import Any, Dict, List

from modules.resume_parser import (
    extract_skills_from_text,
    get_spacy_nlp,
    normalize_skill,
)


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with", "you", "your", "we", "our", "they", "their",
    "this", "these", "those", "such", "able", "using", "use", "work", "working",
    "role", "team", "company", "candidate", "position", "job", "looking", "join",
    "strong", "good", "excellent", "experience", "skills", "knowledge", "ability",
    "required", "preferred", "plus", "requirements", "responsibilities", "including",
    "well", "also", "must", "should", "would", "can", "may", "etc", "year", "years",
}

EDUCATION_PATTERN = re.compile(
    r"\b(?:b\.?tech|m\.?tech|b\.?e\.?|m\.?e\.?|b\.?sc|m\.?sc|bca|mca|phd|"
    r"bachelor'?s?|master'?s?|degree|diploma|graduate|undergraduate|"
    r"computer science|information technology|software engineering|cgpa|gpa)\b",
    flags=re.IGNORECASE,
)

EXPERIENCE_PATTERN = re.compile(
    r"(?:\b\d+\s*(?:\+|-\s*\d+)?\s*(?:years?|yrs?)\b|"
    r"\b(?:fresher|entry[- ]level|junior|mid[- ]level|senior|internship|intern)\b|"
    r"\bexperience\s+(?:in|with|building|developing|working)\b)",
    flags=re.IGNORECASE,
)

PREFERRED_SECTION_HINTS = (
    "preferred",
    "nice to have",
    "good to have",
    "bonus",
    "desired",
    "optional",
    "plus",
    "advantageous",
)

REQUIRED_SECTION_HINTS = (
    "required",
    "requirements",
    "must have",
    "minimum qualifications",
    "basic qualifications",
    "essential",
    "what we are looking for",
    "qualifications",
)

RESPONSIBILITY_SECTION_HINTS = (
    "responsibilities",
    "key responsibilities",
    "role and responsibilities",
    "role & responsibilities",
    "duties",
    "what you will do",
    "what you'll do",
    "your impact",
    "day to day",
)

ACTION_VERBS = (
    "develop", "design", "build", "implement", "collaborate", "maintain",
    "analyze", "deploy", "optimize", "manage", "lead", "create", "write",
    "test", "debug", "integrate", "research", "train", "evaluate", "support",
    "monitor", "document", "architect", "automate", "improve", "deliver",
)


def _clean_line(line: str) -> str:
    """Strip bullet markers and extra whitespace from a line."""
    cleaned = re.sub(r"^[\s•▪◦●\-\*\u2022]+", "", line).strip()
    return re.sub(r"\s+", " ", cleaned)


def _detect_jd_block(line: str) -> str:
    """Identify whether a short heading line starts a preferred, required, or responsibility block."""
    lower = line.lower().strip(" :")
    if len(lower.split()) > 8:
        return ""

    if any(hint in lower for hint in PREFERRED_SECTION_HINTS):
        return "preferred"
    if any(hint in lower for hint in RESPONSIBILITY_SECTION_HINTS):
        return "responsibilities"
    if any(hint in lower for hint in REQUIRED_SECTION_HINTS):
        return "required"
    return ""


def _extract_keywords(jd_text: str, extracted_skills: List[str], max_keywords: int = 20) -> List[str]:
    """
    Extract important domain keywords from the job description.
    Combines detected technical skills with frequent meaningful terms.
    """
    keywords: Dict[str, str] = {}
    for skill in extracted_skills:
        keywords[skill.lower()] = skill

    nlp = get_spacy_nlp()
    doc = nlp(jd_text)

    term_counts: Counter = Counter()

    # Use noun chunks if parser/POS tagger is available; otherwise filter tokens
    if doc.has_annotation("POS"):
        for token in doc:
            word = token.text.strip(".,:;()[]{}\"'")
            low = word.lower()
            if (
                token.pos_ in {"NOUN", "PROPN"}
                and len(word) >= 3
                and low not in STOPWORDS
                and not word.isdigit()
            ):
                term_counts[word] += 1
    else:
        for token in doc:
            word = token.text.strip(".,:;()[]{}\"'")
            low = word.lower()
            if (
                len(word) >= 3
                and low not in STOPWORDS
                and re.match(r"^[A-Za-z][A-Za-z0-9.+#/-]*$", word)
            ):
                term_counts[word] += 1

    # Merge case variants while preserving the most readable casing
    canonical_terms: Dict[str, int] = {}
    display_map: Dict[str, str] = {}
    for term, count in term_counts.items():
        low = term.lower()
        canonical_terms[low] = canonical_terms.get(low, 0) + count
        if low not in display_map or term[0].isupper():
            display_map[low] = normalize_skill(term) if low in keywords else term

    for low, _ in sorted(canonical_terms.items(), key=lambda x: (-x[1], x[0])):
        if len(keywords) >= max_keywords:
            break
        if low not in keywords:
            keywords[low] = display_map[low]

    return list(keywords.values())[:max_keywords]


def analyze_job_description(jd_text: str) -> Dict[str, Any]:
    """
    Analyze a raw job description string and extract structured requirements.
    Never fabricates requirements not present in the input text.
    """
    if not jd_text or not jd_text.strip():
        return {"success": False, "error": "Please enter a job description to analyze."}

    cleaned_text = jd_text.strip()
    if len(cleaned_text.split()) < 5:
        return {
            "success": False,
            "error": "Job description is too short. Please paste a complete job description.",
        }

    required_lines: List[str] = []
    preferred_lines: List[str] = []
    education_reqs: List[str] = []
    experience_reqs: List[str] = []
    responsibilities: List[str] = []

    current_block = "general"

    for raw_line in cleaned_text.splitlines():
        line = _clean_line(raw_line)
        if not line:
            continue

        detected_block = _detect_jd_block(line)
        if detected_block:
            current_block = detected_block
            continue

        line_lower = line.lower()

        # Check line-level preferred hints even inside general blocks
        is_preferred_line = (
            current_block == "preferred"
            or any(hint in line_lower for hint in ("nice to have", "preferred", "bonus", "is a plus", "good to have"))
        )

        if is_preferred_line:
            preferred_lines.append(line)
        else:
            required_lines.append(line)

        if EDUCATION_PATTERN.search(line):
            education_reqs.append(line)

        if EXPERIENCE_PATTERN.search(line):
            experience_reqs.append(line)

        # Responsibility capture: either inside responsibilities block or starts with action verb
        first_word = line_lower.split()[0].rstrip("s:,") if line_lower.split() else ""
        if current_block == "responsibilities" or first_word in ACTION_VERBS:
            if len(line.split()) >= 4:
                responsibilities.append(line)

    required_text = "\n".join(required_lines)
    preferred_text = "\n".join(preferred_lines)

    required_skills = extract_skills_from_text(required_text)
    raw_preferred_skills = extract_skills_from_text(preferred_text)

    required_lower = {s.lower() for s in required_skills}
    preferred_skills = [s for s in raw_preferred_skills if s.lower() not in required_lower]

    all_skills = sorted(
        {s.lower(): s for s in required_skills + preferred_skills}.values(),
        key=lambda s: s.lower(),
    )

    important_keywords = _extract_keywords(cleaned_text, all_skills)

    # Deduplicate lists while preserving order
    education_reqs = list(dict.fromkeys(education_reqs))
    experience_reqs = list(dict.fromkeys(experience_reqs))
    responsibilities = list(dict.fromkeys(responsibilities))

    return {
        "success": True,
        "error": None,
        "raw_text": cleaned_text,
        "word_count": len(cleaned_text.split()),
        "required_skills": required_skills,
        "preferred_skills": preferred_skills,
        "all_skills": all_skills,
        "educational_qualifications": education_reqs,
        "experience_requirements": experience_reqs,
        "job_responsibilities": responsibilities,
        "important_keywords": important_keywords,
    }
