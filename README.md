# Smart Job Match Agent

An AI-powered job recommendation API that combines semantic embeddings and an LLM agent to match resumes to relevant job openings.

## Setup (5 commands)

```bash
git clone <your-repo-url>
cd smart-job-match-agent
cp .env.example .env        # then add your GEMINI_API_KEY
pip install -r requirements.txt
uvicorn api.index:app --reload
```

The API will be live at `http://localhost:8000`.

## Environment Variables

| Variable | Description |
|---|---|
| `GEMINI_API_KEY` | Get free at https://aistudio.google.com/app/apikey |

## Endpoints

### `POST /recommend`

Accepts a resume and returns ranked job matches with AI reasoning.

**Request:**
```json
{
  "resume_text": "Your resume text here..."
}
```

**Response:**
```json
{
  "candidate": {
    "name": "Jane Doe",
    "skills": ["Python", "ML", "NLP"],
    "experience_years": 2
  },
  "ranked_jobs": [
    {
      "id": 8,
      "title": "NLP Engineer",
      "company": "LinguaTech",
      "similarity_score": 0.82,
      "explanation": "Strong match — your NLP and Transformers experience aligns directly..."
    }
  ],
  "clarifying_question": "Several top matches are remote — are you open to remote work?"
}
```

### `POST /refine`

Re-ranks jobs after the candidate answers the clarifying question.

**Request:**
```json
{
  "resume_text": "Your resume...",
  "clarifying_question": "Are you open to remote work?",
  "candidate_answer": "Yes, I prefer fully remote positions."
}
```

**Response:**
```json
{
  "ranked_jobs": [...],
  "reasoning": "Your preference for remote work elevated remote-only roles..."
}
```

## Architecture

```
Resume Text
    │
    ▼
[text-embedding-004]  ←── RETRIEVAL_QUERY task type
    │
    │   Cosine similarity against pre-embedded job pool
    │   (50 jobs embedded at startup with RETRIEVAL_DOCUMENT task type)
    ▼
Top-5 Ranked Jobs
    │
    ├── Agent Tool Call 1: parse_resume  →  structured candidate data
    │
    ├── Agent Tool Call 2: generate_match_reasoning  →  per-job explanations
    │
    └── LLM prompt: generate clarifying question
    │
    ▼
Final JSON Response
```

## Tech Stack

- **Embeddings**: `text-embedding-004` (Google Gemini) — API-based, no local model
- **LLM Agent**: `gemini-2.0-flash` with native function/tool calling
- **Similarity**: Cosine similarity via NumPy
- **API**: FastAPI + Pydantic v2
- **Deployment**: Vercel (serverless Python)

## Local Testing

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"resume_text": "Python developer with 2 years of NLP experience. Skilled in HuggingFace, Transformers, spaCy, and FastAPI. B.Tech in Computer Science."}'
```

## Deployment (Vercel)

```bash
npm i -g vercel
vercel login
vercel --prod
```

Set `GEMINI_API_KEY` in Vercel Dashboard → Project → Settings → Environment Variables.
