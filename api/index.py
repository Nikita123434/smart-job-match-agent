"""Smart Job Match Agent — FastAPI Application"""

import hashlib
import json
import os
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, field_validator
from typing import Optional
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# ── Gemini Client ─────────────────────────────────────────────────────────────

_api_key = os.environ.get("GEMINI_API_KEY", "")
_client: Optional[genai.Client] = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        if not _api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        _client = genai.Client(api_key=_api_key)
    return _client


# ── App Setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Smart Job Match Agent",
    description="AI-powered job recommendation API using semantic embeddings and LLM reasoning",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Job Data ──────────────────────────────────────────────────────────────────

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(_BASE_DIR, "jobs.json")) as _f:
    JOBS: list[dict] = json.load(_f)


def _job_to_text(job: dict) -> str:
    return (
        f"Job Title: {job['title']}. Company: {job['company']}. "
        f"Domain: {job['domain']}. Location: {job['location']}. "
        f"Remote: {job['remote']}. "
        f"Required skills: {', '.join(job['skills'])}. "
        f"Experience required: {job['experience_years']} years. "
        f"{job['description']}"
    )


_JOB_TEXTS = [_job_to_text(j) for j in JOBS]

# ── Embedding Utils ───────────────────────────────────────────────────────────

def _embed(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
    result = _get_client().models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
        config=types.EmbedContentConfig(task_type=task_type),
    )
    return np.array([e.values for e in result.embeddings], dtype=np.float32)


# Lazy-loaded job embeddings — computed once per server instance
_JOB_EMBEDDINGS: Optional[np.ndarray] = None

# In-memory response cache keyed by hash of (resume_text + filters)
_RECOMMEND_CACHE: dict[str, dict] = {}


def _get_job_embeddings() -> np.ndarray:
    global _JOB_EMBEDDINGS
    if _JOB_EMBEDDINGS is None:
        _JOB_EMBEDDINGS = _embed(_JOB_TEXTS, task_type="RETRIEVAL_DOCUMENT")
    return _JOB_EMBEDDINGS


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def _skills_match_score(resume_text: str, job_skills: list[str]) -> float:
    """Count how many of the job's required skills appear in the resume text."""
    resume_lower = resume_text.lower()
    if not job_skills:
        return 0.0
    matched = sum(1 for skill in job_skills if skill.lower() in resume_lower)
    return matched / len(job_skills)


def _apply_filters(
    jobs: list[dict],
    remote_only: bool = False,
    min_salary: float = 0,
    domains: Optional[list[str]] = None,
    location: str = "",
) -> list[dict]:
    if domains is None:
        domains = []
    filtered = jobs
    if remote_only:
        filtered = [j for j in filtered if j["remote"]]
    if min_salary > 0:
        filtered = [j for j in filtered if j["salary_lpa"] >= min_salary]
    if domains:
        domains_lower = [d.lower() for d in domains]
        filtered = [j for j in filtered if j["domain"].lower() in domains_lower]
    if location and location.lower() != "any":
        filtered = [j for j in filtered if location.lower() in j["location"].lower() or j["remote"]]
    return filtered if filtered else jobs  # fallback to all jobs if filters too strict


def _rank_jobs(
    resume_text: str,
    top_n: int = 5,
    remote_only: bool = False,
    min_salary: float = 0,
    domains: Optional[list[str]] = None,
    location: str = "",
) -> list[dict]:
    job_pool = _apply_filters(JOBS, remote_only, min_salary, domains, location)
    pool_indices = [i for i, j in enumerate(JOBS) if j in job_pool]

    resume_emb = _embed([resume_text], task_type="RETRIEVAL_QUERY")[0]
    all_job_embs = _get_job_embeddings()

    results = []
    for idx in pool_indices:
        job = JOBS[idx]
        emb = all_job_embs[idx]
        sem_score   = _cosine_similarity(resume_emb, emb)
        skill_score = _skills_match_score(resume_text, job["skills"])
        hybrid      = round(0.7 * sem_score + 0.3 * skill_score, 4)
        results.append({
            **job,
            "similarity_score": hybrid,
            "semantic_score":   round(sem_score, 4),
            "skills_match":     round(skill_score, 4),
        })

    results.sort(key=lambda x: x["similarity_score"], reverse=True)
    return results[:top_n]


# ── Tool Definitions ──────────────────────────────────────────────────────────

_PARSE_RESUME_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="parse_resume",
            description="Extract structured professional information from raw resume text",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "name": types.Schema(
                        type=types.Type.STRING,
                        description="Candidate's full name",
                    ),
                    "skills": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="All technical and professional skills mentioned",
                    ),
                    "experience_years": types.Schema(
                        type=types.Type.NUMBER,
                        description="Total years of professional work experience",
                    ),
                    "preferred_roles": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(type=types.Type.STRING),
                        description="Job titles the candidate is targeting or qualified for",
                    ),
                    "education": types.Schema(
                        type=types.Type.STRING,
                        description="Highest education qualification with field of study",
                    ),
                },
                required=["name", "skills", "experience_years", "preferred_roles", "education"],
            ),
        )
    ]
)

_REASONING_TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="generate_match_reasoning",
            description="Generate concise reasoning for how well each job matches the candidate",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "reasonings": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "job_id": types.Schema(
                                    type=types.Type.INTEGER,
                                    description="The job's numeric ID",
                                ),
                                "explanation": types.Schema(
                                    type=types.Type.STRING,
                                    description="2-3 sentence explanation of fit or mismatch",
                                ),
                            },
                            required=["job_id", "explanation"],
                        ),
                        description="One reasoning entry per job",
                    )
                },
                required=["reasonings"],
            ),
        )
    ]
)

# ── Agent Functions ───────────────────────────────────────────────────────────

def _parse_resume(resume_text: str) -> dict:
    """Agent Tool Call 1: extract structured candidate data from resume."""
    response = _get_client().models.generate_content(
        model="gemini-2.5-flash",
        contents=f"Parse the following resume and call parse_resume with the extracted data:\n\n{resume_text}",
        config=types.GenerateContentConfig(
            tools=[_PARSE_RESUME_TOOL],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY",
                    allowed_function_names=["parse_resume"],
                )
            ),
        ),
    )
    for part in response.candidates[0].content.parts:
        if part.function_call and part.function_call.name == "parse_resume":
            args = dict(part.function_call.args)
            return {
                "name": str(args.get("name", "Unknown")),
                "skills": [str(s) for s in args.get("skills", [])],
                "experience_years": float(args.get("experience_years", 0)),
                "preferred_roles": [str(r) for r in args.get("preferred_roles", [])],
                "education": str(args.get("education", "")),
            }
    raise ValueError("LLM did not invoke parse_resume tool")


def _generate_reasoning(candidate: dict, top_jobs: list[dict]) -> dict[int, str]:
    """Agent Tool Call 2: generate per-job match explanations."""
    jobs_block = "\n\n".join(
        f"[Job ID {j['id']}] {j['title']} at {j['company']}\n"
        f"Domain: {j['domain']} | Remote: {j['remote']}\n"
        f"Skills required: {', '.join(j['skills'])}\n"
        f"Description: {j['description']}"
        for j in top_jobs
    )
    prompt = (
        f"Candidate Profile:\n"
        f"Name: {candidate['name']}\n"
        f"Skills: {', '.join(candidate['skills'])}\n"
        f"Experience: {candidate['experience_years']} years\n"
        f"Target roles: {', '.join(candidate['preferred_roles'])}\n"
        f"Education: {candidate['education']}\n\n"
        f"Top matched jobs:\n{jobs_block}\n\n"
        f"Call generate_match_reasoning with a 2-3 sentence explanation for each job, "
        f"covering why it is or isn't a strong fit for this specific candidate."
    )
    response = _get_client().models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[_REASONING_TOOL],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY",
                    allowed_function_names=["generate_match_reasoning"],
                )
            ),
        ),
    )
    for part in response.candidates[0].content.parts:
        if part.function_call and part.function_call.name == "generate_match_reasoning":
            reasonings = part.function_call.args.get("reasonings", [])
            return {int(r["job_id"]): str(r["explanation"]) for r in reasonings}
    raise ValueError("LLM did not invoke generate_match_reasoning tool")


def _generate_clarifying_question(candidate: dict, top_jobs: list[dict]) -> str:
    """Generate one smart follow-up question based on profile gaps and matched jobs."""
    jobs_summary = "\n".join(
        f"- {j['title']} at {j['company']} (domain: {j['domain']}, remote: {j['remote']})"
        for j in top_jobs
    )
    prompt = (
        f"A job recommender matched these top 5 jobs to a candidate:\n{jobs_summary}\n\n"
        f"Candidate profile:\n"
        f"Skills: {', '.join(candidate['skills'])}\n"
        f"Experience: {candidate['experience_years']} years\n"
        f"Target roles: {', '.join(candidate['preferred_roles'])}\n"
        f"Education: {candidate['education']}\n\n"
        f"Generate exactly ONE specific, insightful follow-up question to ask the candidate "
        f"that would resolve a real ambiguity or gap — for example about remote work preference, "
        f"a missing skill, domain preference, or experience level. "
        f"Do NOT ask generic questions like 'Tell me more about yourself'. "
        f"Return only the question text, nothing else."
    )
    return (
        _get_client()
        .models.generate_content(model="gemini-2.5-flash", contents=prompt)
        .text.strip()
        .strip('"')
        .strip("'")
    )


def _generate_rerank_reasoning(question: str, answer: str, top_jobs: list[dict]) -> str:
    """Explain in natural language why the ranking changed after the candidate's answer."""
    new_top = ", ".join(f"{j['title']} at {j['company']}" for j in top_jobs[:3])
    prompt = (
        f"A candidate answered a clarifying question:\n"
        f"Q: {question}\n"
        f"A: {answer}\n\n"
        f"After incorporating this answer, the updated top recommendations are: {new_top}.\n\n"
        f"In 2-3 sentences, explain how the candidate's answer influenced the re-ranking."
    )
    return (
        _get_client()
        .models.generate_content(model="gemini-2.5-flash", contents=prompt)
        .text.strip()
    )


# ── Request / Response Models ─────────────────────────────────────────────────

class RecommendRequest(BaseModel):
    resume_text: str
    remote_only: bool = False
    min_salary: float = 0
    domains: list[str] = []
    location: str = ""

    @field_validator("resume_text")
    @classmethod
    def validate_resume(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("resume_text cannot be empty")
        if len(v.strip()) < 30:
            raise ValueError("resume_text is too short to be a valid resume")
        return v.strip()


class RefineRequest(BaseModel):
    resume_text: str
    clarifying_question: str
    candidate_answer: str
    remote_only: bool = False
    min_salary: float = 0
    domains: list[str] = []
    location: str = ""

    @field_validator("resume_text", "clarifying_question", "candidate_answer")
    @classmethod
    def validate_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Field cannot be empty")
        return v.strip()


class CandidateOut(BaseModel):
    name: str
    skills: list[str]
    experience_years: float


class RankedJobOut(BaseModel):
    id: int
    title: str
    company: str
    similarity_score: float
    semantic_score: float
    skills_match: float
    explanation: str


class RecommendResponse(BaseModel):
    candidate: CandidateOut
    ranked_jobs: list[RankedJobOut]
    clarifying_question: str


class RefineResponse(BaseModel):
    ranked_jobs: list[RankedJobOut]
    reasoning: str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "service": "Smart Job Match Agent"}


@app.get("/filters")
def get_filters():
    """Return unique filter values derived from the jobs dataset."""
    locations = sorted(set(j["location"] for j in JOBS if j["location"].lower() != "remote"))
    domains   = sorted(set(j["domain"]   for j in JOBS))
    salaries  = sorted(set(j["salary_lpa"] for j in JOBS))
    return {
        "locations": locations,
        "domains":   domains,
        "salaries":  salaries,
        "remote_count": sum(1 for j in JOBS if j["remote"]),
        "total_jobs": len(JOBS),
    }


@app.get("/", response_class=HTMLResponse)
def ui():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Smart Job Match Agent</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #f0f2f5; color: #1a1a2e; min-height: 100vh; }

  header {
    background: linear-gradient(135deg, #1a1a2e, #16213e);
    color: white; padding: 24px 40px;
    display: flex; align-items: center; gap: 14px;
  }
  header h1 { font-size: 1.6rem; font-weight: 700; }
  header span { font-size: 2rem; }
  header p { font-size: 0.85rem; opacity: 0.7; margin-top: 2px; }

  .container { max-width: 900px; margin: 36px auto; padding: 0 20px; }

  .card {
    background: white; border-radius: 16px;
    padding: 28px; margin-bottom: 24px;
    box-shadow: 0 2px 16px rgba(0,0,0,0.07);
  }
  .card h2 { font-size: 1.1rem; color: #1a1a2e; margin-bottom: 20px; display: flex; align-items: center; gap: 8px; }

  /* Tabs */
  .tabs { display: flex; gap: 0; margin-bottom: 24px; border-bottom: 2px solid #e2e8f0; }
  .tab-btn {
    padding: 10px 24px; background: none; border: none; border-radius: 0;
    font-size: 0.95rem; font-weight: 600; color: #888; cursor: pointer;
    border-bottom: 3px solid transparent; margin-bottom: -2px; transition: all 0.2s; width: auto;
    margin-top: 0;
  }
  .tab-btn.active { color: #6c63ff; border-bottom-color: #6c63ff; }
  .tab-btn:hover { color: #6c63ff; }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }

  /* Form fields */
  .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  .form-group { display: flex; flex-direction: column; gap: 6px; }
  .form-group.full { grid-column: 1 / -1; }
  label { font-size: 0.82rem; font-weight: 600; color: #444; text-transform: uppercase; letter-spacing: 0.05em; }
  input, select, textarea {
    width: 100%; padding: 11px 14px;
    border: 2px solid #e2e8f0; border-radius: 10px;
    font-size: 0.93rem; font-family: inherit;
    transition: border 0.2s; background: #fafafa;
  }
  input:focus, select:focus, textarea:focus { outline: none; border-color: #6c63ff; background: white; }
  textarea { height: 120px; resize: vertical; }
  .hint { font-size: 0.75rem; color: #aaa; margin-top: 2px; }

  /* Skills tag input */
  .tags-input-wrap {
    display: flex; flex-wrap: wrap; gap: 6px; padding: 8px 10px;
    border: 2px solid #e2e8f0; border-radius: 10px; background: #fafafa;
    min-height: 48px; cursor: text; transition: border 0.2s;
  }
  .tags-input-wrap:focus-within { border-color: #6c63ff; background: white; }
  .tag-item {
    background: #6c63ff; color: white;
    padding: 3px 10px 3px 12px; border-radius: 20px;
    font-size: 0.8rem; display: flex; align-items: center; gap: 6px;
  }
  .tag-item button {
    background: rgba(255,255,255,0.3); border: none; color: white;
    width: 16px; height: 16px; border-radius: 50%; font-size: 0.7rem;
    cursor: pointer; padding: 0; margin: 0; display: flex; align-items: center; justify-content: center;
  }
  .tags-input-wrap input {
    border: none; outline: none; background: transparent;
    font-size: 0.9rem; min-width: 120px; flex: 1; padding: 4px 4px;
  }

  /* Submit button */
  .submit-btn {
    margin-top: 20px; padding: 14px 32px;
    background: linear-gradient(135deg, #6c63ff, #4f46e5);
    color: white; border: none; border-radius: 10px;
    font-size: 1rem; font-weight: 700; cursor: pointer;
    transition: opacity 0.2s; width: 100%;
  }
  .submit-btn:hover { opacity: 0.9; }
  .submit-btn:disabled { opacity: 0.6; cursor: not-allowed; }

  .loader {
    display: none; text-align: center; padding: 40px;
    color: #6c63ff; font-size: 0.95rem;
  }
  .loader::before {
    content: ''; display: block; width: 44px; height: 44px;
    border: 4px solid #e2e8f0; border-top-color: #6c63ff;
    border-radius: 50%; animation: spin 0.8s linear infinite;
    margin: 0 auto 14px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  .results { display: none; }

  .candidate-card {
    background: linear-gradient(135deg, #6c63ff0d, #4f46e50d);
    border: 1.5px solid #6c63ff33;
    border-radius: 12px; padding: 20px;
  }
  .candidate-card h3 { color: #4f46e5; font-size: 1.25rem; margin-bottom: 4px; }
  .candidate-card .meta { font-size: 0.85rem; color: #666; margin-bottom: 12px; }
  .skills-wrap { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 10px; }
  .skill-tag {
    background: #6c63ff; color: white;
    padding: 4px 12px; border-radius: 20px; font-size: 0.78rem; font-weight: 500;
  }

  .job-card {
    border: 1.5px solid #e2e8f0; border-radius: 12px;
    padding: 18px; margin-bottom: 14px; transition: box-shadow 0.2s;
    position: relative;
  }
  .job-card:hover { box-shadow: 0 4px 20px rgba(0,0,0,0.09); }
  .job-rank {
    position: absolute; top: 16px; right: 16px;
    background: #f0f2f5; border-radius: 8px;
    padding: 4px 10px; font-size: 0.8rem; font-weight: 700; color: #4f46e5;
  }
  .job-title { font-size: 1.05rem; font-weight: 700; color: #1a1a2e; padding-right: 70px; }
  .job-company { font-size: 0.88rem; color: #666; margin: 4px 0 12px; }
  .score-row { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin: 12px 0; }
  .score-block { background: #f8f9fc; border-radius: 8px; padding: 10px 12px; }
  .score-label { font-size: 0.75rem; color: #888; margin-bottom: 6px; font-weight: 600; }
  .score-bar { background: #e2e8f0; border-radius: 10px; height: 6px; margin-bottom: 5px; }
  .score-fill { background: linear-gradient(90deg, #6c63ff, #4f46e5); border-radius: 10px; height: 6px; transition: width 0.7s ease; }
  .score-fill.sem   { background: linear-gradient(90deg, #06b6d4, #0891b2); }
  .score-fill.skill { background: linear-gradient(90deg, #10b981, #059669); }
  .score-num { font-size: 0.82rem; font-weight: 700; color: #4f46e5; }
  .job-explanation { font-size: 0.88rem; color: #444; line-height: 1.6; }

  .question-box {
    background: linear-gradient(135deg, #fff7ed, #fef3c7);
    border: 1.5px solid #fbbf24; border-radius: 12px;
    padding: 20px; display: flex; gap: 14px; align-items: flex-start;
  }
  .question-box .icon { font-size: 1.6rem; }
  .question-box p { font-size: 0.95rem; color: #92400e; font-weight: 500; line-height: 1.6; }

  .error-box {
    background: #fff0f0; border: 1.5px solid #fca5a5;
    border-radius: 10px; padding: 14px 18px; color: #b91c1c;
    font-size: 0.88rem; margin-top: 14px; display: none;
  }
  .section-label {
    font-size: 0.75rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.08em; color: #999; margin-bottom: 10px;
  }

  /* Filters */
  .filter-section {
    margin-top: 24px; border-top: 2px solid #e2e8f0; padding-top: 20px;
  }
  .filter-section-title {
    display: flex; align-items: center; gap: 8px;
    font-size: 0.9rem; font-weight: 700; color: #4f46e5;
    text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 14px;
  }
  .filter-badge {
    background: #6c63ff; color: white;
    font-size: 0.7rem; padding: 2px 8px; border-radius: 20px; font-weight: 700;
  }

  /* Toggle switch */
  .toggle-wrap { display: flex; align-items: center; gap: 10px; margin-top: 4px; }
  .toggle { position: relative; display: inline-block; width: 44px; height: 24px; }
  .toggle input { opacity: 0; width: 0; height: 0; }
  .slider {
    position: absolute; cursor: pointer; top: 0; left: 0; right: 0; bottom: 0;
    background: #e2e8f0; border-radius: 24px; transition: .3s;
  }
  .slider:before {
    position: absolute; content: ""; height: 18px; width: 18px;
    left: 3px; bottom: 3px; background: white; border-radius: 50%; transition: .3s;
  }
  .toggle input:checked + .slider { background: #6c63ff; }
  .toggle input:checked + .slider:before { transform: translateX(20px); }
  .toggle-label { font-size: 0.88rem; color: #555; }

  /* Refine section */
  .refine-answer {
    margin-top: 8px; width: 100%; padding: 11px 14px;
    border: 2px solid #e2e8f0; border-radius: 10px;
    font-size: 0.93rem; font-family: inherit;
    height: 90px; resize: vertical; background: #fafafa;
  }
  .refine-answer:focus { outline: none; border-color: #f59e0b; background: white; }
  .refine-btn { background: linear-gradient(135deg, #f59e0b, #d97706); margin-top: 12px; }
  .refine-reasoning { color: #065f46; }
</style>
</head>
<body>

<header>
  <span>🤖</span>
  <div>
    <h1>Smart Job Match Agent</h1>
    <p>AI-powered job recommendations using semantic embeddings + LLM reasoning</p>
  </div>
</header>

<div class="container">

  <div class="card">
    <h2>📋 Tell Us About Yourself</h2>

    <!-- Tabs -->
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('form')">✍️ Fill Form</button>
      <button class="tab-btn" onclick="switchTab('paste')">📄 Paste Resume</button>
    </div>

    <!-- Tab 1: Form -->
    <div class="tab-panel active" id="tab-form">
      <div class="form-grid">

        <div class="form-group">
          <label>Full Name *</label>
          <input type="text" id="f-name" placeholder="e.g. Nikita Kolpe"/>
        </div>

        <div class="form-group">
          <label>Years of Experience *</label>
          <select id="f-exp">
            <option value="">-- Select --</option>
            <option value="0">0 (Fresher)</option>
            <option value="0.5">0.5 years</option>
            <option value="1">1 year</option>
            <option value="1.5">1.5 years</option>
            <option value="2">2 years</option>
            <option value="3">3 years</option>
            <option value="4">4 years</option>
            <option value="5">5 years</option>
            <option value="6">6 years</option>
            <option value="8">8 years</option>
            <option value="10">10+ years</option>
          </select>
        </div>

        <div class="form-group">
          <label>Education *</label>
          <input type="text" id="f-edu" placeholder="e.g. B.Tech Computer Science, SPPU 2023"/>
        </div>

        <div class="form-group">
          <label>Location</label>
          <input type="text" id="f-loc" placeholder="e.g. Pune, Maharashtra"/>
        </div>

        <div class="form-group full">
          <label>Skills * <span style="font-weight:400;text-transform:none;letter-spacing:0">(type a skill and press Enter or comma)</span></label>
          <div class="tags-input-wrap" id="skillsWrap" onclick="document.getElementById('skillInput').focus()">
            <input type="text" id="skillInput" placeholder="e.g. Python, NLP, FastAPI..." onkeydown="handleSkillKey(event)" oninput="handleSkillInput(event)"/>
          </div>
          <input type="hidden" id="f-skills"/>
        </div>

        <div class="form-group full">
          <label>Preferred Job Roles *</label>
          <input type="text" id="f-roles" placeholder="e.g. ML Engineer, NLP Engineer, AI Developer"/>
          <span class="hint">Separate multiple roles with commas</span>
        </div>

        <div class="form-group full">
          <label>Brief Summary <span style="font-weight:400;text-transform:none;letter-spacing:0">(optional)</span></label>
          <textarea id="f-summary" placeholder="e.g. Built a RAG chatbot for document QA. Fine-tuned BERT for text classification. Interested in generative AI and LLM applications."></textarea>
        </div>

      </div>

      <!-- Filters -->
      <div class="filter-section">
        <div class="filter-section-title">
          🔧 Job Filters
          <span class="filter-badge" id="filterBadge" style="display:none"></span>
        </div>
        <div class="filter-body" id="filterBody">
          <div class="form-grid">

            <div class="form-group">
              <label>Remote Only</label>
              <div class="toggle-wrap">
                <label class="toggle">
                  <input type="checkbox" id="f-remote"/>
                  <span class="slider"></span>
                </label>
                <span class="toggle-label" id="remoteLabel">No preference</span>
              </div>
            </div>

            <div class="form-group">
              <label>Minimum Salary (LPA)</label>
              <select id="f-salary">
                <option value="0">No minimum</option>
                <option value="5">5+ LPA</option>
                <option value="8">8+ LPA</option>
                <option value="10">10+ LPA</option>
                <option value="12">12+ LPA</option>
                <option value="15">15+ LPA</option>
                <option value="18">18+ LPA</option>
                <option value="20">20+ LPA</option>
              </select>
            </div>

            <div class="form-group">
              <label>Preferred Location</label>
              <select id="f-location">
                <option value="">Any Location</option>
              </select>
            </div>

            <div class="form-group">
              <label>Domain</label>
              <select id="f-domain">
                <option value="">All Domains</option>
              </select>
            </div>

          </div>
        </div>
      </div>

    </div>

    <!-- Tab 2: Paste -->
    <div class="tab-panel" id="tab-paste">
      <div class="form-group">
        <label>Resume Text *</label>
        <textarea id="p-resume" style="height:200px" placeholder="Paste your full resume text here...

Example:
Jane Doe — ML Engineer
B.Tech Computer Science, SPPU 2023
Skills: Python, NLP, HuggingFace, LangChain, FastAPI, PyTorch, LLMs
1.5 years experience building NLP pipelines and LLM applications.
Built a RAG chatbot for document QA. Fine-tuned BERT for text classification.
Looking for roles in AI engineering or generative AI."></textarea>
      </div>
    </div>

    <div class="error-box" id="errorBox"></div>
    <button class="submit-btn" id="submitBtn" onclick="getRecommendations()">🔍 Find Matching Jobs</button>
  </div>

  <!-- Loader -->
  <div class="loader" id="loader">Analyzing your profile and matching jobs...<br/><small style="color:#aaa;font-size:0.8rem">This takes 10–20 seconds</small></div>

  <!-- Results -->
  <div class="results" id="results">

    <div class="card">
      <h2>👤 Your Profile</h2>
      <div class="candidate-card">
        <h3 id="candName"></h3>
        <div class="meta" id="candMeta"></div>
        <div class="section-label">Skills Detected</div>
        <div class="skills-wrap" id="candSkills"></div>
      </div>
    </div>

    <div class="card">
      <h2>💼 Top 5 Job Matches</h2>
      <div id="jobsList"></div>
    </div>

    <div class="card">
      <h2>💬 Smart Follow-up Question</h2>
      <div class="question-box">
        <div class="icon">💡</div>
        <p id="clarifyQ"></p>
      </div>
      <div style="margin-top:18px">
        <label style="font-size:0.82rem;font-weight:600;color:#444;text-transform:uppercase;letter-spacing:0.05em">Your Answer</label>
        <textarea id="refineAnswer" class="refine-answer" placeholder="Type your answer here..."></textarea>
        <button class="submit-btn refine-btn" id="refineBtn" onclick="refineResults()">
          🔄 Refine My Results
        </button>
      </div>
    </div>

    <!-- Refine loader -->
    <div class="loader" id="refineLoader" style="display:none">Re-ranking jobs based on your answer...<br/><small style="color:#aaa;font-size:0.8rem">This takes 10–15 seconds</small></div>

    <!-- Refined Results -->
    <div id="refinedResults" style="display:none">
      <div class="card">
        <h2>✅ Updated Job Rankings</h2>
        <div class="question-box" style="background:linear-gradient(135deg,#ecfdf5,#d1fae5);border-color:#6ee7b7;margin-bottom:18px">
          <div class="icon">🔁</div>
          <p id="refineReasoning" class="refine-reasoning"></p>
        </div>
        <div id="refinedJobsList"></div>
      </div>
    </div>

  </div>
</div>

<script>
  let skills = [];
  let activeTab = 'form';
  let lastResumeText = '';
  let lastClarifyingQuestion = '';

  document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('f-remote').addEventListener('change', function() {
      document.getElementById('remoteLabel').textContent = this.checked ? 'Remote only' : 'No preference';
      updateFilterBadge();
    });
    ['f-salary','f-location','f-domain'].forEach(id => {
      document.getElementById(id).addEventListener('change', updateFilterBadge);
    });

    // Load filter options from dataset
    fetch('/filters').then(r => r.json()).then(data => {
      const locSel = document.getElementById('f-location');
      data.locations.forEach(loc => {
        const opt = document.createElement('option');
        opt.value = loc; opt.textContent = loc;
        locSel.appendChild(opt);
      });

      const domSel = document.getElementById('f-domain');
      data.domains.forEach(dom => {
        const opt = document.createElement('option');
        opt.value = dom; opt.textContent = dom;
        domSel.appendChild(opt);
      });

      // Update remote toggle label with count
      document.querySelector('.toggle-label').textContent =
        `No preference (${data.remote_count} remote jobs available)`;
    });
  });

  function updateFilterBadge() {
    let count = 0;
    if (document.getElementById('f-remote').checked) count++;
    if (document.getElementById('f-salary').value !== '0') count++;
    if (document.getElementById('f-location').value !== '') count++;
    if (document.getElementById('f-domain').value !== '') count++;
    const badge = document.getElementById('filterBadge');
    badge.style.display = count > 0 ? 'inline' : 'none';
    badge.textContent = count + ' active';
  }

  function getFilters() {
    return {
      remote_only: document.getElementById('f-remote').checked,
      min_salary: parseFloat(document.getElementById('f-salary').value) || 0,
      location: document.getElementById('f-location').value,
      domains: document.getElementById('f-domain').value ? [document.getElementById('f-domain').value] : [],
    };
  }

  function switchTab(tab) {
    activeTab = tab;
    document.querySelectorAll('.tab-btn').forEach((b,i) => b.classList.toggle('active', (i===0 && tab==='form') || (i===1 && tab==='paste')));
    document.getElementById('tab-form').classList.toggle('active', tab === 'form');
    document.getElementById('tab-paste').classList.toggle('active', tab === 'paste');
  }

  function addSkill(val) {
    val = val.trim().replace(/,+$/, '').trim();
    if (!val || skills.includes(val)) return;
    skills.push(val);
    const wrap = document.getElementById('skillsWrap');
    const inp = document.getElementById('skillInput');
    const tag = document.createElement('div');
    tag.className = 'tag-item';
    tag.dataset.skill = val;
    tag.innerHTML = val + '<button type="button" onclick="removeSkill(this)">✕</button>';
    wrap.insertBefore(tag, inp);
  }

  function removeSkill(btn) {
    const tag = btn.parentElement;
    skills = skills.filter(s => s !== tag.dataset.skill);
    tag.remove();
  }

  function handleSkillKey(e) {
    if (e.key === 'Enter' || e.key === ',') {
      e.preventDefault();
      addSkill(e.target.value);
      e.target.value = '';
    } else if (e.key === 'Backspace' && e.target.value === '' && skills.length > 0) {
      const last = document.querySelectorAll('#skillsWrap .tag-item');
      if (last.length) { removeSkill(last[last.length-1].querySelector('button')); }
    }
  }

  function handleSkillInput(e) {
    if (e.target.value.endsWith(',')) {
      addSkill(e.target.value);
      e.target.value = '';
    }
  }

  function buildResumeText() {
    if (activeTab === 'paste') {
      return document.getElementById('p-resume').value.trim();
    }
    const name    = document.getElementById('f-name').value.trim();
    const exp     = document.getElementById('f-exp').value.trim();
    const edu     = document.getElementById('f-edu').value.trim();
    const loc     = document.getElementById('f-loc').value.trim();
    const roles   = document.getElementById('f-roles').value.trim();
    const summary = document.getElementById('f-summary').value.trim();
    if (!name || !exp || !edu || skills.length === 0 || !roles) return null;
    let text = name + '.\\n';
    if (edu) text += edu + '.\\n';
    if (loc) text += 'Location: ' + loc + '.\\n';
    text += 'Skills: ' + skills.join(', ') + '.\\n';
    text += exp + ' years of professional experience.\\n';
    text += 'Looking for roles in: ' + roles + '.\\n';
    if (summary) text += summary;
    return text;
  }

  function renderJobCards(jobs, containerId) {
    const container = document.getElementById(containerId);
    container.innerHTML = '';
    jobs.forEach((job, i) => {
      const hybridPct = Math.round(job.similarity_score * 100);
      const semPct    = Math.round(job.semantic_score * 100);
      const skillPct  = Math.round(job.skills_match * 100);
      container.innerHTML += `
        <div class="job-card">
          <div class="job-rank">#${i+1} Match</div>
          <div class="job-title">${job.title}</div>
          <div class="job-company">🏢 ${job.company}</div>
          <div class="score-row">
            <div class="score-block">
              <div class="score-label">⚡ Hybrid Score</div>
              <div class="score-bar"><div class="score-fill" style="width:${Math.min(hybridPct*1.4,100)}%"></div></div>
              <div class="score-num">${job.similarity_score.toFixed(4)}</div>
            </div>
            <div class="score-block">
              <div class="score-label">🧠 Semantic</div>
              <div class="score-bar"><div class="score-fill sem" style="width:${Math.min(semPct*1.4,100)}%"></div></div>
              <div class="score-num">${job.semantic_score.toFixed(4)}</div>
            </div>
            <div class="score-block">
              <div class="score-label">🎯 Skills Match</div>
              <div class="score-bar"><div class="score-fill skill" style="width:${skillPct}%"></div></div>
              <div class="score-num">${skillPct}%</div>
            </div>
          </div>
          <div class="job-explanation">${job.explanation}</div>
        </div>`;
    });
  }

  async function refineResults() {
    const answer = document.getElementById('refineAnswer').value.trim();
    if (!answer) {
      alert('Please type your answer before refining.');
      return;
    }
    if (!lastResumeText) {
      alert('Please get initial recommendations first.');
      return;
    }

    const btn = document.getElementById('refineBtn');
    btn.disabled = true;
    btn.textContent = '⏳ Refining...';
    document.getElementById('refineLoader').style.display = 'block';
    document.getElementById('refinedResults').style.display = 'none';

    try {
      const res = await fetch('/refine', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          resume_text: lastResumeText,
          clarifying_question: lastClarifyingQuestion,
          candidate_answer: answer,
          ...getFilters(),
        })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Something went wrong');

      document.getElementById('refineReasoning').textContent = data.reasoning;
      renderJobCards(data.ranked_jobs, 'refinedJobsList');
      document.getElementById('refinedResults').style.display = 'block';
      document.getElementById('refinedResults').scrollIntoView({ behavior: 'smooth' });

    } catch (err) {
      alert('❌ Error: ' + err.message);
    } finally {
      document.getElementById('refineLoader').style.display = 'none';
      btn.disabled = false;
      btn.textContent = '🔄 Refine My Results';
    }
  }

  async function getRecommendations() {
    const errorBox = document.getElementById('errorBox');
    errorBox.style.display = 'none';

    const resumeText = buildResumeText();

    if (!resumeText) {
      errorBox.textContent = activeTab === 'form'
        ? 'Please fill in Name, Experience, Education, at least one Skill, and Preferred Roles.'
        : 'Please paste your resume text.';
      errorBox.style.display = 'block';
      return;
    }
    if (resumeText.length < 30) {
      errorBox.textContent = 'Please provide more details.';
      errorBox.style.display = 'block';
      return;
    }

    document.getElementById('submitBtn').disabled = true;
    document.getElementById('submitBtn').textContent = '⏳ Analyzing...';
    document.getElementById('loader').style.display = 'block';
    document.getElementById('results').style.display = 'none';

    try {
      const res = await fetch('/recommend', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ resume_text: resumeText, ...getFilters() })
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Something went wrong');

      // Candidate
      document.getElementById('candName').textContent = data.candidate.name;
      document.getElementById('candMeta').textContent = data.candidate.experience_years + ' years of experience';
      const skillsWrap = document.getElementById('candSkills');
      skillsWrap.innerHTML = '';
      data.candidate.skills.forEach(s => {
        const tag = document.createElement('span');
        tag.className = 'skill-tag';
        tag.textContent = s;
        skillsWrap.appendChild(tag);
      });

      // Jobs
      renderJobCards(data.ranked_jobs, 'jobsList');

      // Clarifying question
      lastResumeText = resumeText;
      lastClarifyingQuestion = data.clarifying_question;
      document.getElementById('clarifyQ').textContent = data.clarifying_question;
      document.getElementById('refineAnswer').value = '';
      document.getElementById('refinedResults').style.display = 'none';
      document.getElementById('results').style.display = 'block';
      document.getElementById('results').scrollIntoView({ behavior: 'smooth' });

    } catch (err) {
      errorBox.textContent = '❌ Error: ' + err.message;
      errorBox.style.display = 'block';
    } finally {
      document.getElementById('loader').style.display = 'none';
      document.getElementById('submitBtn').disabled = false;
      document.getElementById('submitBtn').textContent = '🔍 Find Matching Jobs';
    }
  }

</script>
</body>
</html>
"""


def _cache_key(req: "RecommendRequest") -> str:
    raw = json.dumps({
        "resume": req.resume_text.strip().lower(),
        "remote_only": req.remote_only,
        "min_salary": req.min_salary,
        "domains": sorted(req.domains),
        "location": req.location.strip().lower(),
    }, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    if not _api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured")
    try:
        key = _cache_key(req)
        if key in _RECOMMEND_CACHE:
            return _RECOMMEND_CACHE[key]

        # Part 1: semantic similarity ranking
        top_jobs = _rank_jobs(
            req.resume_text, top_n=5,
            remote_only=req.remote_only,
            min_salary=req.min_salary,
            domains=req.domains,
            location=req.location,
        )

        # Part 2a — Agent Tool Call 1: parse resume
        candidate = _parse_resume(req.resume_text)

        # Part 2b — Agent Tool Call 2: generate per-job reasoning
        reasoning_map = _generate_reasoning(candidate, top_jobs)

        # Part 3: clarifying question
        clarifying_question = _generate_clarifying_question(candidate, top_jobs)

        ranked_jobs = [
            RankedJobOut(
                id=j["id"],
                title=j["title"],
                company=j["company"],
                similarity_score=j["similarity_score"],
                semantic_score=j["semantic_score"],
                skills_match=j["skills_match"],
                explanation=reasoning_map.get(j["id"], "Strong alignment with your profile."),
            )
            for j in top_jobs
        ]

        response = RecommendResponse(
            candidate=CandidateOut(
                name=candidate["name"],
                skills=candidate["skills"],
                experience_years=candidate["experience_years"],
            ),
            ranked_jobs=ranked_jobs,
            clarifying_question=clarifying_question,
        )
        _RECOMMEND_CACHE[key] = response
        return response
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@app.post("/refine", response_model=RefineResponse)
def refine(req: RefineRequest):
    if not _api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured")
    try:
        augmented = (
            f"{req.resume_text}\n\n"
            f"--- Additional Context ---\n"
            f"Q: {req.clarifying_question}\n"
            f"A: {req.candidate_answer}"
        )

        top_jobs = _rank_jobs(
            augmented, top_n=5,
            remote_only=req.remote_only,
            min_salary=req.min_salary,
            domains=req.domains,
            location=req.location,
        )
        candidate = _parse_resume(augmented)
        reasoning_map = _generate_reasoning(candidate, top_jobs)
        rerank_reasoning = _generate_rerank_reasoning(
            req.clarifying_question, req.candidate_answer, top_jobs
        )

        ranked_jobs = [
            RankedJobOut(
                id=j["id"],
                title=j["title"],
                company=j["company"],
                similarity_score=j["similarity_score"],
                semantic_score=j["semantic_score"],
                skills_match=j["skills_match"],
                explanation=reasoning_map.get(j["id"], "Strong alignment with your updated profile."),
            )
            for j in top_jobs
        ]

        return RefineResponse(ranked_jobs=ranked_jobs, reasoning=rerank_reasoning)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")
