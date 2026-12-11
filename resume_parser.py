"""
Resume Upload and Parsing Module.

Extracts text from PDF (PyMuPDF) and DOCX (python-docx) resumes,
identifies standard resume sections, and extracts contact details
and technical skills using regex and spaCy NLP without fabricating data.
"""

import io
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import docx
import pymupdf as fitz  # PyMuPDF
import spacy
from spacy.matcher import PhraseMatcher


# Curated list of common technical skills across software engineering,
# data science, AI/ML, web development, databases, and cloud/DevOps.
TECHNICAL_SKILLS = [
    # Programming Languages
    "Python", "Java", "C", "C++", "C#", "JavaScript", "TypeScript", "Go", "Golang",
    "Rust", "Ruby", "PHP", "Swift", "Kotlin", "Scala", "R", "MATLAB", "SQL",
    "Bash", "Shell Scripting", "PowerShell", "HTML", "HTML5", "CSS", "CSS3",
    # Web & Backend Frameworks
    "React", "React.js", "Next.js", "Angular", "Vue.js", "Node.js", "Express.js",
    "Django", "Flask", "FastAPI", "Spring Boot", "Spring", "ASP.NET", "Streamlit",
    "Gradio", "Tailwind CSS", "Bootstrap", "jQuery", "REST API", "RESTful APIs",
    "GraphQL", "gRPC", "Microservices",
    # Data Science, AI & ML
    "Machine Learning", "Deep Learning", "Natural Language Processing", "NLP",
    "Computer Vision", "Reinforcement Learning", "Generative AI", "LLMs",
    "Large Language Models", "Prompt Engineering", "RAG", "Explainable AI",
    "TensorFlow", "PyTorch", "Keras", "Scikit-learn", "XGBoost", "LightGBM",
    "Pandas", "NumPy", "SciPy", "Matplotlib", "Seaborn", "Plotly",
    "OpenCV", "spaCy", "NLTK", "Hugging Face", "Transformers",
    "Sentence Transformers", "LangChain", "OpenAI API", "Gemini API",
    "Feature Engineering", "Data Analysis", "Data Visualization", "EDA",
    "Statistical Modeling", "Time Series", "SHAP", "LIME",
    # Databases & Big Data
    "MySQL", "PostgreSQL", "SQLite", "MongoDB", "Redis", "Oracle", "SQL Server",
    "Firebase", "DynamoDB", "Cassandra", "Elasticsearch", "Snowflake",
    "Apache Spark", "PySpark", "Hadoop", "Kafka", "Airflow", "ETL",
    # Cloud, DevOps & Tools
    "AWS", "Amazon Web Services", "Azure", "Google Cloud", "GCP", "Docker",
    "Kubernetes", "Jenkins", "GitHub Actions", "CI/CD", "Terraform", "Ansible",
    "Linux", "Git", "GitHub", "GitLab", "Bitbucket", "Postman", "Jira",
    "VS Code", "Jupyter Notebook", "Tableau", "Power BI", "Excel",
    "ReportLab", "PyMuPDF", "BeautifulSoup", "Selenium", "Playwright",
    # Core CS & Testing
    "Data Structures", "Algorithms", "Object-Oriented Programming", "OOP",
    "DBMS", "Operating Systems", "Computer Networks", "System Design",
    "Unit Testing", "Pytest", "JUnit", "Agile", "Scrum",
]

# Canonical display mapping for common variations (lowercase -> display name)
SKILL_CANONICAL_MAP: Dict[str, str] = {
    skill.lower(): skill for skill in TECHNICAL_SKILLS
}
SKILL_CANONICAL_MAP.update({
    "js": "JavaScript",
    "ts": "TypeScript",
    "py": "Python",
    "reactjs": "React",
    "react.js": "React",
    "nodejs": "Node.js",
    "expressjs": "Express.js",
    "vuejs": "Vue.js",
    "nextjs": "Next.js",
    "sklearn": "Scikit-learn",
    "scikit learn": "Scikit-learn",
    "ml": "Machine Learning",
    "dl": "Deep Learning",
    "nlp": "NLP",
    "cv": "Computer Vision",
    "oop": "OOP",
    "oops": "OOP",
    "ci/cd": "CI/CD",
    "rest": "REST API",
    "rest api": "REST API",
    "restful api": "RESTful APIs",
    "postgres": "PostgreSQL",
    "mongo": "MongoDB",
    "gcp": "GCP",
    "aws": "AWS",
    "xai": "Explainable AI",
    "genai": "Generative AI",
})

# Section header keyword mappings
SECTION_HEADERS: Dict[str, List[str]] = {
    "contact_info": [
        "contact", "contact info", "contact information",
        "personal details", "personal information",
    ],
    "summary": [
        "summary", "professional summary", "career summary", "objective",
        "career objective", "profile", "about me", "about",
    ],
    "education": [
        "education", "academic background", "academic qualifications",
        "educational qualifications", "qualifications", "academics",
    ],
    "technical_skills": [
        "skills", "technical skills", "core competencies", "competencies",
        "technologies", "tech stack", "tools and technologies",
        "tools & technologies", "programming languages", "key skills",
    ],
    "work_experience": [
        "experience", "work experience", "professional experience",
        "employment history", "work history", "internships", "internship",
        "industry experience",
    ],
    "projects": [
        "projects", "academic projects", "personal projects", "key projects",
        "notable projects", "major projects", "project work",
    ],
    "certifications": [
        "certifications", "certificates", "licenses and certifications",
        "licenses & certifications", "courses and certifications",
        "courses & certifications", "training and certifications",
    ],
}

_NLP_INSTANCE = None
_SKILL_MATCHER = None


def get_spacy_nlp():
    """Load spaCy English model, falling back to blank English pipeline if unavailable."""
    global _NLP_INSTANCE
    if _NLP_INSTANCE is None:
        try:
            _NLP_INSTANCE = spacy.load("en_core_web_sm")
        except OSError:
            _NLP_INSTANCE = spacy.blank("en")
    return _NLP_INSTANCE


def _get_skill_matcher() -> PhraseMatcher:
    """Build and cache a case-insensitive spaCy PhraseMatcher for technical skills."""
    global _SKILL_MATCHER
    if _SKILL_MATCHER is None:
        nlp = get_spacy_nlp()
        matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
        patterns = [nlp.make_doc(skill) for skill in TECHNICAL_SKILLS]
        matcher.add("TECH_SKILL", patterns)
        _SKILL_MATCHER = matcher
    return _SKILL_MATCHER


def normalize_skill(skill: str) -> str:
    """Normalize a skill string to a clean canonical display name."""
    cleaned = re.sub(r"\s+", " ", skill).strip(" .,:;•|-/")
    if not cleaned:
        return ""
    return SKILL_CANONICAL_MAP.get(cleaned.lower(), cleaned)


def extract_skills_from_text(text: str) -> List[str]:
    """
    Extract known technical skills from arbitrary text using spaCy PhraseMatcher
    plus boundary-safe regex checks for short/symbol skills (e.g., C++, C#, R, C).
    """
    if not text or not text.strip():
        return []

    nlp = get_spacy_nlp()
    matcher = _get_skill_matcher()
    doc = nlp(text)

    found: Dict[str, str] = {}
    for _, start, end in matcher(doc):
        span_text = doc[start:end].text
        # Avoid matching single-letter 'C' or 'R' unless isolated clearly
        if span_text.upper() in {"C", "R"}:
            continue
        canonical = normalize_skill(span_text)
        if canonical:
            found[canonical.lower()] = canonical

    # Explicitly handle symbol-heavy or single-letter programming languages safely
    special_patterns = {
        "C++": r"(?<![A-Za-z0-9_])C\+\+(?![A-Za-z0-9_])",
        "C#": r"(?<![A-Za-z0-9_])C#(?![A-Za-z0-9_])",
        ".NET": r"(?<![A-Za-z0-9_])\.NET(?![A-Za-z0-9_])",
        "C": r"(?:^|[\s,;|/(\[])C(?:$|[\s,;|/)\]])",
        "R": r"(?:^|[\s,;|/(\[])R(?:$|[\s,;|/)\]])",
        "CI/CD": r"(?<![A-Za-z0-9])CI/CD(?![A-Za-z0-9])",
        "Node.js": r"(?<![A-Za-z0-9])Node\.?js(?![A-Za-z0-9])",
        "Next.js": r"(?<![A-Za-z0-9])Next\.?js(?![A-Za-z0-9])",
        "Vue.js": r"(?<![A-Za-z0-9])Vue\.?js(?![A-Za-z0-9])",
        "React.js": r"(?<![A-Za-z0-9])React\.?js(?![A-Za-z0-9])",
        "Express.js": r"(?<![A-Za-z0-9])Express\.?js(?![A-Za-z0-9])",
    }
    for skill_name, pattern in special_patterns.items():
        if re.search(pattern, text):
            canonical = normalize_skill(skill_name)
            found[canonical.lower()] = canonical

    return sorted(found.values(), key=lambda s: s.lower())


def _extract_text_from_pdf(file_bytes: bytes) -> Tuple[str, Optional[str]]:
    """Extract text from PDF bytes using PyMuPDF."""
    try:
        pdf_doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        return "", f"Could not open PDF file. It may be corrupted or invalid ({exc})."

    if pdf_doc.page_count == 0:
        pdf_doc.close()
        return "", "The uploaded PDF has no pages."

    pages_text: List[str] = []
    try:
        for page in pdf_doc:
            page_text = page.get_text("text")
            if page_text:
                pages_text.append(page_text)
    except Exception as exc:
        pdf_doc.close()
        return "", f"Error reading PDF content: {exc}"
    finally:
        pdf_doc.close()

    full_text = "\n".join(pages_text).strip()
    if not full_text:
        return "", (
            "No readable text was found in the PDF. "
            "If it is a scanned image PDF, please upload a text-based PDF or DOCX file."
        )
    return full_text, None


def _extract_text_from_docx(file_bytes: bytes) -> Tuple[str, Optional[str]]:
    """Extract text from DOCX paragraphs and tables using python-docx."""
    try:
        document = docx.Document(io.BytesIO(file_bytes))
    except Exception as exc:
        return "", f"Could not open DOCX file. It may be corrupted or invalid ({exc})."

    lines: List[str] = []
    for para in document.paragraphs:
        text = para.text.strip()
        if text:
            lines.append(text)

    # Many resumes place contact details or two-column layouts inside tables
    for table in document.tables:
        for row in table.rows:
            seen_cells = set()
            row_parts = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                if cell_text and cell_text not in seen_cells:
                    seen_cells.add(cell_text)
                    row_parts.append(cell_text)
            if row_parts:
                lines.append(" | ".join(row_parts))

    full_text = "\n".join(lines).strip()
    if not full_text:
        return "", "The uploaded DOCX file appears to be empty."
    return full_text, None


def _identify_section_header(line: str) -> Optional[str]:
    """Return canonical section key if a line represents a known section heading."""
    cleaned = re.sub(r"[^a-zA-Z&\s]", "", line).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or len(cleaned.split()) > 5:
        return None

    for section_key, aliases in SECTION_HEADERS.items():
        if cleaned in aliases:
            return section_key
    return None


def _extract_contact_info(text: str) -> Dict[str, Any]:
    """Extract verifiable contact information (email, phone, LinkedIn, GitHub, URLs)."""
    emails = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    phones = re.findall(
        r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}",
        text,
    )
    linkedin_urls = re.findall(
        r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_-]+/?",
        text,
        flags=re.IGNORECASE,
    )
    github_urls = re.findall(
        r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_-]+/?",
        text,
        flags=re.IGNORECASE,
    )
    other_urls = re.findall(r"https?://[^\s,;|)]+", text, flags=re.IGNORECASE)

    # Filter out LinkedIn/GitHub from generic URLs
    extra_links = []
    for url in other_urls:
        low = url.lower()
        if "linkedin.com" not in low and "github.com" not in low:
            extra_links.append(url.rstrip(".,;"))

    contact: Dict[str, Any] = {}
    if emails:
        contact["email"] = emails[0]
    if phones:
        contact["phone"] = phones[0].strip()
    if linkedin_urls:
        contact["linkedin"] = linkedin_urls[0]
    if github_urls:
        contact["github"] = github_urls[0]
    if extra_links:
        contact["other_links"] = list(dict.fromkeys(extra_links))

    return contact


def _parse_skills_section_items(skill_lines: List[str]) -> List[str]:
    """Extract explicitly listed skills from the resume's Technical Skills section."""
    extracted: Dict[str, str] = {}
    for line in skill_lines:
        # Remove category prefixes like "Languages: Python, Java"
        content = line.split(":", 1)[1] if ":" in line else line
        parts = re.split(r"[,|•;/]+", content)
        for part in parts:
            item = normalize_skill(part)
            # Only accept concise skill-like tokens (1 to 4 words)
            if item and 1 <= len(item.split()) <= 4 and len(item) <= 40:
                if not item.lower().startswith(("http", "www.")):
                    extracted[item.lower()] = item
    return list(extracted.values())


def _split_into_sections(raw_text: str) -> Dict[str, List[str]]:
    """Split raw resume text into structured section line lists."""
    sections: Dict[str, List[str]] = {
        "summary": [],
        "education": [],
        "technical_skills": [],
        "work_experience": [],
        "projects": [],
        "certifications": [],
    }
    current_section: Optional[str] = None

    for raw_line in raw_text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue

        detected = _identify_section_header(line)
        if detected:
            current_section = detected
            continue

        if current_section in sections:
            sections[current_section].append(line)

    return sections


def parse_resume_bytes(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """
    Parse resume bytes (PDF or DOCX) and return structured extracted information.

    Never invents missing fields; returns an error message if file is invalid/empty/corrupted.
    """
    if not filename:
        return {"success": False, "error": "Missing filename."}

    ext = os.path.splitext(filename)[1].lower()
    if ext not in {".pdf", ".docx"}:
        return {
            "success": False,
            "error": f"Unsupported file format '{ext or 'unknown'}'. Please upload a PDF or DOCX file.",
        }

    if not file_bytes or len(file_bytes) == 0:
        return {"success": False, "error": "The uploaded file is empty."}

    if ext == ".pdf":
        raw_text, error = _extract_text_from_pdf(file_bytes)
        file_type = "PDF"
    else:
        raw_text, error = _extract_text_from_docx(file_bytes)
        file_type = "DOCX"

    if error:
        return {"success": False, "error": error}

    sections = _split_into_sections(raw_text)
    contact_info = _extract_contact_info(raw_text)

    # Combine NLP PhraseMatcher skills across full resume + explicit skills section items
    nlp_skills = extract_skills_from_text(raw_text)
    section_skills = _parse_skills_section_items(sections["technical_skills"])

    combined_skills: Dict[str, str] = {}
    for skill in nlp_skills + section_skills:
        norm = normalize_skill(skill)
        if norm:
            combined_skills[norm.lower()] = norm

    sorted_skills = sorted(combined_skills.values(), key=lambda s: s.lower())

    return {
        "success": True,
        "error": None,
        "filename": filename,
        "file_type": file_type,
        "raw_text": raw_text,
        "word_count": len(raw_text.split()),
        "sections": {
            "contact_info": contact_info,
            "education": sections["education"],
            "technical_skills": sorted_skills,
            "work_experience": sections["work_experience"],
            "projects": sections["projects"],
            "certifications": sections["certifications"],
            "summary": sections["summary"],
        },
    }


def parse_resume(uploaded_file: Any) -> Dict[str, Any]:
    """
    Convenience wrapper for Streamlit UploadedFile, file-like objects, or file paths.
    """
    if uploaded_file is None:
        return {"success": False, "error": "No file was uploaded."}

    if isinstance(uploaded_file, (str, os.PathLike)):
        path = str(uploaded_file)
        if not os.path.exists(path):
            return {"success": False, "error": f"File not found: {path}"}
        try:
            with open(path, "rb") as f:
                return parse_resume_bytes(f.read(), os.path.basename(path))
        except Exception as exc:
            return {"success": False, "error": f"Unable to read file: {exc}"}

    filename = getattr(uploaded_file, "name", "")
    try:
        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
    except Exception as exc:
        return {"success": False, "error": f"Failed to read uploaded file: {exc}"}

    return parse_resume_bytes(file_bytes, filename)
