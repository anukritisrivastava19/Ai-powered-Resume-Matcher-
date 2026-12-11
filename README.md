# AI-Powered Resume Matcher with Explainable AI (XAI)

An interactive, modular Python and Streamlit web application that compares a candidate's resume against a target job description using NLP, Sentence Transformer embeddings, transparent Explainable AI (XAI), Google Gemini recommendations, and downloadable PDF reporting.

---

## Features

- **Resume Upload & Parsing**: Upload `.pdf` or `.docx` resumes and extract Contact Information, Education, Technical Skills, Work Experience, Projects, and Certifications without fabricating missing details.
- **Job Description Analysis**: Paste any job description to extract Required Skills, Preferred Skills, Educational Qualifications, Experience Requirements, Job Responsibilities, and Important Keywords.
- **Matching Engine & Skill Gap Analysis**:
  - Keyword matching score and missing keyword detection.
  - Semantic similarity using Sentence Transformers (`all-MiniLM-L6-v2`) and Scikit-learn cosine similarity.
  - Skill gap categorization into **Matched**, **Missing**, and **Additional** skills.
- **Explainable AI (XAI)**:
  - Mathematical score contribution breakdown.
  - Observed positive and score-reducing factors.
  - Verbatim resume evidence lines for matched skills.
  - Section-level semantic relevance (Work Experience, Projects, Education).
  - Optional plain-English summary via Gemini API.
- **AI-Powered Recommendations**: Personalized suggestions (skills to learn, missing keywords, bullet point improvements, project description improvements, and existing strengths) powered by the Gemini API, with graceful fallback if no API key is configured.
- **Interactive Dashboard**: Plotly donut chart, score comparison bar chart, XAI breakdown chart, score cards, and progress bars.
- **PDF Report Generation**: Export a clean, structured ReportLab PDF report directly from the app.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web interface |
| PyMuPDF (`fitz`) | PDF resume text extraction |
| python-docx | DOCX resume text extraction |
| spaCy | NLP & skill phrase matching |
| Sentence Transformers | Dense semantic text embeddings |
| Scikit-learn | Cosine similarity calculations |
| Pandas | Tabular data formatting |
| Plotly | Interactive charts & visualizations |
| Gemini API (`google-genai`) | Personalized AI recommendations & XAI summaries |
| ReportLab | Downloadable PDF report generation |
| python-dotenv | Secure `.env` API key loading |

---

## Project Folder Structure

```text
resume_matcher/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── modules/
│   ├── resume_parser.py
│   ├── jd_analyzer.py
│   ├── matching_engine.py
│   ├── explainable_ai.py
│   ├── ai_recommendations.py
│   └── report_generator.py
```

---


   ```
