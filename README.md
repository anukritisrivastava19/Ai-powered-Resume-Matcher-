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

## Installation Instructions

1. **Navigate to the project directory:**
   ```bash
   cd resume_matcher
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. *(Optional)* **Download the spaCy English pipeline model:**
   ```bash
   python -m spacy download en_core_web_sm
   ```
   *(The application automatically falls back to `spacy.blank("en")` if `en_core_web_sm` is not installed.)*

---

## Gemini API Configuration

1. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` and add your Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   ```
3. Never commit `.env` to version control (it is already listed in `.gitignore`).

> **Note:** If `GEMINI_API_KEY` is not set or an API call fails, all core features (Resume Parsing, JD Analysis, Keyword & Semantic Matching, Skill Gap Analysis, XAI Breakdown, Dashboard, and PDF Export) continue to work normally.

---

## How to Run the Application

From inside the `resume_matcher/` folder, run:

```bash
streamlit run app.py
```

Then open the local URL shown in your terminal (typically `http://localhost:8501`) in your browser.

---

## Matching Formula Explanation

The application uses the following initial configurable formula:

$$\text{Final Match Score} = (0.60 \times \text{Keyword Score}) + (0.40 \times \text{Semantic Similarity Score})$$

- **Keyword Score (0–100):** Percentage of target job description skills and important keywords found in the uploaded resume.
- **Semantic Similarity Score (0–100):** Cosine similarity (scaled to 0–100) between Sentence Transformer embeddings (`all-MiniLM-L6-v2`) of the full resume and the job description.
- **Configurable Weights:** Default weights are `0.60` (keyword) and `0.40` (semantic), adjustable from the sidebar.

> **Disclaimer:** This is a project-defined formula designed for transparent educational and portfolio evaluation, and is not a universal industry-standard hiring metric.
