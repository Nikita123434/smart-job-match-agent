# Technical Write-up — Smart Job Match Agent

## 1. Design Choices

**Embedding model: `text-embedding-004` (Google Gemini)**

I chose Google's `text-embedding-004` for three reasons. First, it is API-based — this eliminates the need to load a local model, which matters because Vercel's free tier has a 1024 MB memory limit and models like `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) push that limit further when combined with the rest of the runtime. Second, it supports a `task_type` parameter that distinguishes between `RETRIEVAL_DOCUMENT` (for job descriptions stored in the index) and `RETRIEVAL_QUERY` (for the incoming resume). This asymmetric embedding is a meaningful quality improvement over treating both sides identically — the model is explicitly optimised for the retrieval use case. Third, since I am already using the Gemini API for the LLM layer, a single API key handles both embeddings and reasoning, simplifying deployment.

**Alternatives considered:**
- `sentence-transformers/all-MiniLM-L6-v2`: Fast and free, but risks the 1 GB Vercel memory limit and adds a ~2–3 second model load on cold start.
- `OpenAI text-embedding-3-small`: Excellent quality, but requires a second API key alongside Gemini, adding unnecessary complexity for this scope.
- `Cohere embed-english-v3`: Good quality with `input_type` support similar to Gemini, but again a third-party key.

**Trade-offs made:** API-based embedding adds ~300–500 ms of network latency per call versus a local model, but eliminates memory and cold-start issues entirely. The 50-job dataset is embedded in a single batch call at startup and cached in the Lambda instance's memory, so subsequent requests only pay the cost of embedding the resume (one call).

---

## 2. Agentic Architecture

The agent follows a strict two-step tool-calling flow using Gemini's native function calling API (`FunctionCallingConfig.Mode.ANY` forces a tool call — no free-text fallback):

```
User Input (resume_text)
        │
        ▼
  [Embedding + Cosine Similarity]
        │
        ▼  Top-5 jobs
  ┌─────────────────────────────┐
  │  LLM Call 1                 │
  │  Tool: parse_resume         │
  │  Input: raw resume text     │
  │  Output: { name, skills,    │
  │    experience_years,        │
  │    preferred_roles,         │
  │    education }              │
  └─────────────────────────────┘
        │
        ▼  structured candidate
  ┌─────────────────────────────┐
  │  LLM Call 2                 │
  │  Tool: generate_match_      │
  │        reasoning            │
  │  Input: candidate + jobs    │
  │  Output: [{ job_id,         │
  │    explanation }]           │
  └─────────────────────────────┘
        │
        ▼
  [LLM Prompt — no tool]
  clarifying_question
        │
        ▼
  Final API Response
```

**Why split into two tool calls instead of one large prompt?**

Each tool has a single, focused responsibility. `parse_resume` does extraction — it only needs to read the resume. `generate_match_reasoning` does reasoning — it needs the structured candidate profile and the job list. If these were combined in one call, the LLM would have to extract AND reason in a single response, which increases the chance of hallucination and makes the output schema harder to validate. The separation also makes failures debuggable: if reasoning is wrong, I know which call produced it.

**Failure modes:**
- The LLM ignores `Mode.ANY` and returns text instead of a function call (rare with Gemini 2.0 Flash, handled by raising `ValueError` and returning HTTP 500).
- The `experience_years` field is ambiguous in resumes (internships vs full-time). The LLM may over-count or under-count. This is a known limitation.
- Proto argument conversion: nested repeated fields in the `reasonings` array are accessed as `MapComposite` objects. If a job ID is missing from the response, the fallback explanation is used silently.

---

## 3. Honest Weaknesses

**With noisy or poorly written resumes:**
The embedding model will still produce a vector, but it will be less discriminative — a very short resume ("Python developer, 2 years experience") will produce high cosine similarity with almost every Python-adjacent job. The `parse_resume` tool may return empty or incorrect `preferred_roles` if the resume has no clear career objective. The clarifying question will tend to be generic in this case.

**At scale (10,000 concurrent requests):**
The current design has two bottlenecks. First, job embeddings are computed once per Lambda instance — Vercel will spin up new instances under load, each paying the 2–3 second cold-start embedding cost. The fix is a shared cache (Redis/Upstash) storing pre-computed embeddings as a JSON blob. Second, each `/recommend` request makes three sequential Gemini API calls. Under high load this saturates rate limits on the free tier (15 RPM for Gemini 2.0 Flash). Upgrading to a paid tier and adding a request queue (e.g. BullMQ) would be necessary.

**Corners cut due to time:**
- No retry logic for transient Gemini API failures (HTTP 429, 503). A production system would use exponential backoff.
- Resume response cache is implemented (SHA-256 keyed in-memory dict), but does not persist across server restarts. A Redis/Upstash cache would be needed for multi-instance deployments.
- The `/refine` endpoint re-embeds and re-parses the resume on every call. Storing the original embedding in a short-lived session cache would halve the API calls.
- No structured logging or request tracing.

**Vercel cold start:** The first request after a period of inactivity takes ~4–6 seconds due to Python runtime initialisation + job embedding computation. This is documented behaviour for serverless Python.

---

## 4. Next Steps

**Highest-impact single improvement: pre-computed job embeddings + embedding cache.**

Currently, every cold-start instance recomputes all 50 job embeddings (one batch Gemini API call, ~1–2 seconds). As the job dataset grows, this cost grows linearly. The fix is simple: run a one-time script that embeds all jobs, serialises the vectors to a `job_embeddings.json` file committed to the repository, and loads that file at startup instead of calling the API. This eliminates the startup embedding call entirely and makes the system's only variable cost per request a single resume embedding call. Combined with a Redis cache keyed on a hash of the resume text, repeated resumes (e.g. a candidate who re-submits with a minor edit) would be served from cache with zero LLM calls. This would reduce median latency from ~8–10 seconds to ~3–5 seconds and cut API costs by 40–60% at scale.
