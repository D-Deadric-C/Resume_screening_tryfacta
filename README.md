# Fair Screening — blind, explainable, auditable resume ranking

A full-stack demo for **US federal and healthcare hiring** (the work Tryfacta does: NIH, military
treatment facilities, state health contracts). It ranks applicants by **skills, experience and
context — not keywords** — using embeddings, exact vector search and an LLM reranker, while
meeting the rules that make US hiring AI different: anti-discrimination law, bias audits,
candidate notice, human decisions and an audit trail.

**Live demo:** https://fair-screening.onrender.com &nbsp;·&nbsp; API docs: https://fair-screening.onrender.com/docs
<br><sub>Free hosting: the first visit after ~15 idle minutes takes about a minute to wake up. All candidate data is synthetic.</sub>

### Tech stack and skills

| Area | Used here |
|---|---|
| Backend | Python 3.12, FastAPI, Pydantic, SQLAlchemy 2 |
| Database | PostgreSQL + pgvector (exact cosine search, one store for data and vectors) |
| AI / NLP | Local embeddings (BAAI/bge-small via fastembed/ONNX), structure-aware chunking, semantic retrieval, LLM reranking with Gemini structured JSON output, rubric design and calibration |
| Responsible AI | PII blinding, encrypted identity vault (Fernet), human-in-the-loop decisions, four-fifths adverse-impact audit with significance test, append-only audit log |
| Engineering | Rule-based verification (NPI check digit, OIG exclusion list, license expiry), LLM answer caching, rate-limit retry with time budget, row locking for concurrent runs |
| Frontend | Vanilla HTML/CSS/JavaScript, no build step |
| DevOps | Docker Compose, Render Blueprint (infrastructure as code), pytest |

> **Pitch:** *Not just AI ranking — verified, explainable, auditable hiring built for US federal and healthcare compliance.*

---

## Contents
1. [Quick start](#1-quick-start)
2. [How it works (end to end)](#2-how-it-works-end-to-end)
3. [Design decisions and the reasons behind them](#3-design-decisions-and-the-reasons-behind-them)
4. [US legal context the design answers](#4-us-legal-context-the-design-answers)
5. [Project structure](#5-project-structure)
6. [Data model](#6-data-model)
7. [API reference](#7-api-reference)
8. [Configuration](#8-configuration)
9. [Demo data](#9-demo-data)
10. [Calibration (measured, not guessed)](#10-calibration-measured-not-guessed)
11. [Testing](#11-testing)
12. [Limitations and what's next](#12-limitations-and-whats-next)

---

## 1. Quick start

**Needs:** Docker, Python 3.12 (via [uv](https://docs.astral.sh/uv/) or plain venv).

```bash
# 1. Database: Postgres 17 + pgvector, on host port 5433
docker compose up -d --wait

# 2. Python environment
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env            # defaults work as-is

# 3. Demo data: 100 healthcare + 100 federal synthetic resumes, 2 openings, screened
.venv/bin/python -m scripts.seed_demo

# 4. Run the app
.venv/bin/uvicorn app.main:app --port 8000
```

Open **http://localhost:8000** (UI) or **http://localhost:8000/docs** (interactive API docs).

The first run downloads the `BAAI/bge-small-en-v1.5` embedding model (~130 MB, once).

### Turning on the LLM rerank (optional)
Without a Gemini API key the system uses a **deterministic fallback scorer** and labels every
result `scored_by: fallback`, so the demo works fully offline. To use Gemini for the rerank step,
put your key in `.env` (never commit it; `.env` is git-ignored):

```bash
GEMINI_API_KEY=your-key-here
LLM_MODEL=gemini-3.5-flash-lite
```

Then press **Close & screen** again (re-screening is allowed and replaces the previous results).

### Live demo: apply in front of an audience
1. **Ranking tab** → pick an opening → **Reopen for applications** (the seeded jobs start closed).
2. **Apply tab** → choose the opening → upload a resume (PDF/DOCX/TXT) → Submit. You get a code like `C-0201`.
3. **Ranking tab** → **Close & screen**. The uploaded resume is outlined in gold with a `live upload` pill,
   ranked together with the 100 seeded applicants. Open its card to show the evidence, badges and score.

Tip: knockouts are hard rules. An **expired** required license or certification (e.g. ACLS) fails the
knockout and sorts the candidate below everyone who passes, whatever their score.

### Run the tests
```bash
.venv/bin/python -m pytest -q
```
Tests need no database, model download or API key (they use the offline `hash` embedder).

---

## 2. How it works (end to end)

```
① Recruiter posts a job
   requirements (must / nice) + knockouts (license, cert, clearance, citizenship, min years)

② Candidate applies  ── INDEX phase, once per resume, immediately ──
   PDF/DOCX/TXT → text
     ├─ PII + ORIGINAL text ──► identity_vault (Fernet-encrypted)        ← nothing is lost
     └─ blinded text → credentials (structured) → section chunks
                     → bullet sub-chunks → embed (bge-small, 384-d) → pgvector

③ Opening closes  ── SCREEN phase ──
   each requirement → embed query → EXACT (flat) search among this job's bullets
   → best bullet per candidate per requirement (= score AND evidence)
   → weighted semantic score → shortlist k = clamp(slots × 10, 20, 50)

④ Knockouts (rules)       must-have license / cert / clearance / citizenship / years
⑤ Verification (rules)    license expiry, NPI check digit (+ live NPPES), OIG exclusion list,
                          timeline consistency, claimed vs computed years → ✅ ⚠️ ❌ badges
⑥ LLM rerank (pointwise)  one candidate per call, fixed rubric, blinded evidence + badges
                          → validated JSON: score 0-100, verdict per requirement citing chunk ids
⑦ Score fusion            final = 0.4·LLM + 0.4·semantic + 0.2·verification
⑧ Human decision          recruiter sees evidence → may reveal identity (logged)
                          → advance / reject with a required reason (AI overrides are flagged)
⑨ Compliance              four-fifths rule + significance test, CSV audit export, right-to-delete
```

### The UI
| Tab | What it does |
|---|---|
| **Jobs** | Post an opening: requirements (`nice:` prefix = nice-to-have) and knockouts. Leave requirements empty to extract them from the description's bullets. |
| **Apply** | Upload a resume, AI-use notice, optional accommodation request (routes to human review), voluntary self-ID. |
| **Ranking** | Close & screen; ranked blinded candidates with score breakdown bars, badges, per-requirement evidence with the matched line highlighted, reveal/decide actions. |
| **Bias audit** | Selection rate and impact ratio per group, at shortlisted / recommended / advanced stage. |
| **Audit log** | Every index, screening run, reveal, decision and deletion; CSV export. |

---

## 3. Design decisions and the reasons behind them

### 3.1 Chunking: structure-based + recursive fallback + contextual headers + bullet sub-chunks
- **Why chunk at all:** one vector for a 3-page resume averages everything together; "5 years ICU" gets diluted by education and hobbies.
- **Why not fixed-size chunks:** they cut a job entry in half and lose which employer and dates a bullet belongs to.
- **What we do** (`app/services/chunking.py`):
  1. Split by the resume's own **sections** (Summary, Experience, Skills, Education, Certifications…).
  2. **Experience → one chunk per job** (a new job starts at a non-bullet line containing a date range).
  3. Anything over ~400 tokens is split **recursively** (paragraph → line → sentence → word), keeping the header.
  4. Every chunk carries a **contextual header**, e.g. `[Section: Experience | Role: ICU Registered Nurse | Dates: Jan 2019 - Present | Years: 7.9]`, so it makes sense on its own.
  5. **Bullet sub-chunks:** each line of a unit chunk is also embedded on its own, with the same header. **Bullets do the matching; the parent unit is the context** the LLM and recruiter see. We measured why (see [§10](#10-calibration-measured-not-guessed)): AUC 0.97 vs 0.67.

### 3.2 Blinding + identity vault (no data loss)
`app/services/blinding.py` removes, **before chunking, embedding or the LLM**: name, email,
phone, URLs, street address, city/state/zip, DOB, SSN, NPI and license numbers, **federal
supervisor names**, graduation years (an age proxy), gendered pronouns, and affinity words
(religious, ethnic or gendered organisations).

It **keeps** job dates (needed for experience) and license *types and states* (job-relevant).

Everything removed, plus the **original resume text**, goes into `identity_vault`, encrypted
with Fernet. The only link is `candidate_id`; the AI and UI see a code like `C-0042`. Identity
is revealed only after ranking, by a named reviewer with a stated purpose, and every reveal is
audit-logged. The verification step reads the vault and passes **only badges** to the LLM,
never identity.

### 3.3 Embeddings: `BAAI/bge-small-en-v1.5`, 384 dimensions, local
- Runs on CPU through **fastembed** (ONNX), so there is no PyTorch download and **resume text never leaves the server for search**. That is a strong point for government and healthcare clients.
- Uses the bge **query prefix** on the requirement side (measured: removing it hurts separation).
- Every vector stores its `model_version`, and search filters on it. Changing the model means re-indexing, because vectors from different models aren't comparable.
- For more quality: switch to `bge-base` (768-d) by changing `EMBEDDING_MODEL` and `EMBEDDING_DIM`, then reset the DB and reseed.

### 3.4 Why pgvector (not Chroma, Qdrant, Pinecone or FAISS)
| Need | pgvector |
|---|---|
| Jobs, candidates, vault, credentials, decisions, audit **and** vectors | One database, joins, foreign keys |
| "Only this job's applicants" | `WHERE job_id = …` |
| Right-to-delete across everything | `ON DELETE CASCADE`, one transaction |
| A half-indexed resume can never exist | Candidate, vault, chunks and credentials commit together |
| Exact search now, HNSW later | Both supported |
| Data stays on our infrastructure | Self-hosted Postgres |

With Chroma or Pinecone we would run **two** stores and have to keep them in sync. A failed
delete in one of them would be a compliance incident. FAISS is just a search library: no
filtering, persistence or transactions.

### 3.5 Flat (exact) search
There is **deliberately no vector index** on `resume_chunks`, so Postgres compares the query
with every bullet of that job: exact cosine similarity and 100% recall. One job's applicants
are a few thousand bullets, which takes milliseconds. Above ~100k chunks per query you would
add `CREATE INDEX … USING hnsw (embedding vector_cosine_ops)`.

The query (`app/services/search.py`) returns, per candidate, the **best bullet** and its
**parent unit chunk** using `DISTINCT ON (candidate_id)`. That one row is both the score and
the evidence.

### 3.6 Two kinds of "k"
- **Search:** no limit. `DISTINCT ON` gives every applicant's best match, and flat search is cheap.
- **Shortlist sent to verification and the LLM:** `k = clamp(slots × 10, 20, 50)`. The minimum of 20 avoids missing good people; the cap of 50 controls LLM cost and time.

### 3.7 Rules for facts, AI for judgement
- **Knockouts** (`knockouts.py`) are rules: a license, clearance or citizenship requirement is a fact, not a similarity. A failed knockout **flags** the candidate and sorts them below passers; it never silently rejects.
- **Verification** (`verification.py`) uses real data and rules, because an LLM cannot verify facts:
  - license/cert **expiry** (expired ❌, within 60 days ⚠️)
  - **NPI** check digit (the real CMS Luhn-with-80840 algorithm), plus an optional live lookup in the public **NPPES registry** (`VERIFY_ONLINE=true`)
  - **OIG LEIE** exclusion list, matched by name from the vault (a ❌ means "human must confirm identity")
  - **timeline**: overlapping jobs (may be PRN, so a question rather than a penalty) and future dates
  - **claimed vs computed years**: "15+ years" when the dates show 9 gives ⚠️
  - **gaps** are `info` only and **never scored**, because gaps can be a proxy for caregiving or disability

### 3.8 Pointwise LLM rerank
Sending 50 resumes in one prompt causes **position bias** and huge context. Instead,
`llm_rerank.py` scores **one candidate per call** against a **fixed rubric** (60 must-haves,
20 depth/recency, 10 nice-to-haves, 10 verification). It sends only blinded parent chunks,
retrieval hints and badges, and uses Gemini structured output (`responseSchema` +
`responseMimeType: application/json`, then validated with a Pydantic model), so the reply is validated JSON that cites chunk ids. The calls run 5 in
parallel.

If credentials are missing, the call fails or the model declines, the deterministic fallback
scores the candidate instead. The audit trail records which scorer ran, plus the rubric and
model versions.

**Every shortlisted candidate gets LLM review, with a cache.** Each answer is saved in `llm_cache`
under sha256(model + rubric + system prompt + candidate prompt). The prompt depends only on that
candidate's blinded evidence and the job, so a re-screen reuses the saved answer: same input, same
score, zero API calls. Only new applicants cost a call (a live upload is ~10 s). Free-tier 429s are
retried after the delay Gemini asks for; 503s back off. `LLM_TOP_N` can cap reviews if needed.
A row lock on the job stops two concurrent "Close & screen" runs from doubling results.

### 3.9 Score fusion
`final = 0.4·LLM + 0.4·semantic + 0.2·verification` (weights are configurable). The semantic
score is rescaled with a **fixed** mapping (0.55→0, 0.80→1), not per batch, so a candidate's
score doesn't change because of who else applied. The deterministic part is also something
auditors can follow.

### 3.10 Humans decide, everything is logged
- AI output is a **recommendation**. Advance or reject needs a reviewer name and a **reason**; decisions that contradict the AI are flagged `overrode_ai`.
- `audit_log` is append-only and stores candidate *codes*, not foreign keys, so it survives deletion.

---

## 4. US legal context the design answers

> Summary for engineering decisions, not legal advice. These laws change often; check them before relying on this.

| Rule | What it asks | Where the app answers |
|---|---|---|
| **Title VII, ADEA, ADA** (federal) | No discrimination by AI either; the employer is liable | Blinding, proxy removal, bias audit |
| **UGESP / four-fifths rule** (EEOC, OFCCP) | Selection rate < 80% of the top group = adverse-impact signal | `bias.py`, plus a significance test |
| **NYC Local Law 144** | Annual independent bias audit, candidate notice; applies even when a human decides from AI scores | Bias dashboard, CSV audit export, AI-use notice |
| **Illinois HB 3773** (2026) | AI must not discriminate (incl. proxies like zip code); notice required | Zip/address removal, notice checkbox |
| **Colorado ADMT / AI Act** | High-risk employment AI duties (dates in flux) | Same controls; check status |
| **ADA accommodation** | Alternative process on request | "Request human review" routes around AI |
| **OFCCP, Section 503 / VEVRAA** (federal contractors) | Track applicant data, solicit veteran/disability status | Voluntary self-ID stored separately, never scored |
| **FCRA** | Background checks need consent | Only public license/exclusion checks; no background checks |
| **CCPA** and similar | Delete on request | `DELETE /api/candidates/{id}` cascades everywhere |
| **Healthcare** | Valid license, not federally excluded | License expiry, NPI, OIG LEIE badges |
| **Section 508** (federal) | Accessible UI | Semantic HTML; a full audit is still to do |

---

## 5. Project structure

```
app/
  main.py               FastAPI app, static UI, startup (enables pgvector, creates tables)
  config.py             settings (.env), dev vault key handling
  db.py, models.py      SQLAlchemy engine and tables
  schemas.py            request bodies
  routers/
    jobs.py             create/list jobs, close & screen
    candidates.py       apply, results, reveal, decision, delete
    compliance.py       bias report, audit log, CSV export
  services/
    parsing.py          PDF / DOCX / TXT → text
    blinding.py         PII and proxy removal
    vault.py            Fernet encrypt/decrypt
    chunking.py         sections → units → recursive → bullet sub-chunks
    credentials.py      licenses, certs, clearance, citizenship
    embeddings.py       bge-small via fastembed (+ offline hash embedder)
    search.py           flat pgvector search, aggregation, shortlist k
    knockouts.py        hard requirements
    verification.py     badges (expiry, NPI, OIG, timeline, claims)
    llm_rerank.py       Gemini pointwise rubric + deterministic fallback
    scoring.py          fusion
    bias.py             four-fifths + z-test
    jd.py               requirements from a pasted JD
    pipeline.py         index_application() and run_screening()
    audit.py            log_event()
  static/               index.html, app.js, style.css (no build step)
scripts/
  generate_synthetic.py 100 + 100 synthetic resumes + manifest + demo exclusion CSV
  seed_demo.py          two openings, apply all, screen
tests/                  21 unit tests (no DB / network needed)
docker-compose.yml      pgvector/pgvector:pg17 on port 5433
```

---

## 6. Data model

| Table | Holds | PII? |
|---|---|---|
| `jobs` | title, description, slots, `requirements` JSON, `knockouts` JSON, status | no |
| `candidates` | `code` (C-0042), status, computed years, notice ack, accommodation flag | no |
| `identity_vault` | **encrypted** name, contacts, NPI/license numbers, supervisors, original + blinded text | **yes (encrypted)** |
| `self_id` | voluntary gender / race / age band / veteran / disability (bias audit only) | sensitive, separate |
| `credentials` | kind, name, state, expiry (numbers stay in the vault) | no |
| `resume_chunks` | `granularity` (unit/bullet), `parent_index`, header, blinded text, `embedding vector(384)`, `model_version` | no |
| `screening_results` | semantic / LLM / verification / final scores, rank, evidence, badges, LLM JSON, versions | no |
| `decisions` | human decision, reason, reviewer, `overrode_ai` | no |
| `audit_log` | append-only events (codes, not FKs) | no |

Every candidate table uses `ON DELETE CASCADE`.

---

## 7. API reference

Interactive docs: `/docs`.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/jobs` | Create an opening `{title, description, slots, location_state, requirements[], knockouts[]}` |
| `GET` | `/api/jobs` / `/api/jobs/{id}` | List jobs / get one |
| `POST` | `/api/jobs/{id}/apply` | Multipart: `resume`, `ai_notice_ack`, `accommodation_requested`, optional self-ID fields |
| `POST` | `/api/jobs/{id}/close` | Close and run the screening pipeline (can be re-run) |
| `GET` | `/api/jobs/{id}/results` | Blinded ranking with scores, evidence, badges, LLM verdicts |
| `POST` | `/api/candidates/{id}/reveal` | `{reviewer, purpose}`: unblind (only after screening; logged) |
| `POST` | `/api/candidates/{id}/decision` | `{decision: advance|reject, reason, reviewer}` |
| `DELETE` | `/api/candidates/{id}` | Right to delete (cascades) |
| `GET` | `/api/jobs/{id}/bias?stage=shortlisted|recommended|advanced` | Four-fifths report |
| `GET` | `/api/audit?job_id=` / `/api/audit/export.csv` | Audit log, JSON or CSV |
| `GET` | `/api/health` | Status and active models |

Example knockouts:
```json
[{"type": "license", "value": "RN", "state": "MD"},
 {"type": "cert", "value": "ACLS"},
 {"type": "clearance", "value": "Secret"},
 {"type": "citizenship", "value": "US Citizen"},
 {"type": "min_years", "value": 3}]
```
A multistate-compact RN license (`NLC`) satisfies a state-specific RN knockout.

---

## 8. Configuration

All settings live in `.env` (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | `postgresql+psycopg://screening:screening@localhost:5433/screening` | Postgres + pgvector |
| `VAULT_KEY` | *(empty)* | Fernet key. If empty, a dev key is created in `.vault_key` (git-ignored). **Set it in production**, from a secrets manager. |
| `EMBEDDING_BACKEND` | `fastembed` | `hash` = offline stand-in for tests only |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `BAAI/bge-small-en-v1.5` / `384` | Changing these requires resetting the DB and re-indexing |
| `LLM_ENABLED` / `LLM_MODEL` | `true` / `gemini-3.5-flash-lite` | LLM rerank (falls back automatically when unavailable) |
| `GEMINI_API_KEY` | *(empty)* | Google AI Studio key; empty = deterministic fallback |
| `LLM_TOP_N` / `LLM_MAX_WORKERS` | `50` / `3` | Candidates sent to Gemini per screening / parallel calls |
| `W_LLM`, `W_SEMANTIC`, `W_VERIFICATION` | `0.4`, `0.4`, `0.2` | Fusion weights |
| `VERIFY_ONLINE` | `false` | Live NPPES NPI Registry lookups |
| `LEIE_CSV_PATH` | `sample_data/leie_demo.csv` | OIG exclusion list. Download the real one from oig.hhs.gov (LEIE database); it uses the same columns. |

Reset everything: `docker compose down -v && docker compose up -d --wait && .venv/bin/python -m scripts.seed_demo`

---

## 9. Demo data

`scripts/generate_synthetic.py` writes **100 healthcare + 100 federal** resumes to
`sample_data/generated/` (git-ignored, regenerated by the seed script):

- **All people, contacts and license numbers are fictional.** Employers are generic or fictional; agencies appear only as employer names.
- Healthcare resumes: RN/NP roles (ICU, ED, Med-Surg, Peds), state licenses (some multistate compact, some **expired**), BLS/ACLS/PALS/CCRN, valid-checksum NPIs for NPs, occasional inflated "years" claims, overlapping jobs and gaps.
- Federal resumes: the real federal format (GS grade, hours per week, salary, **supervisor and phone**, citizenship, clearance, veterans' preference) for INFOSEC, sysadmin, analyst and help-desk roles.
- Quality (strong / medium / weak) is chosen at random, and **demographics are assigned independently of quality**, so a fair system should show no significant adverse impact.
- `sample_data/leie_demo.csv` is a **fictional** exclusion record in the real LEIE column layout, naming one generated person, so the OIG check has something to find.

For real resumes, the Kaggle "Resume Dataset" has a HEALTHCARE category (check its license),
and federal job postings are available from the public USAJOBS API.

---

## 10. Calibration (measured, not guessed)

On the 200-resume demo set, we labelled "does this resume really contain the skill?" by
keyword (e.g. `RMF`, `ventilat`, `code blue`) and compared the best-match similarity:

| Matching level | AUC (has skill vs not) | Median sim: has / not |
|---|---|---|
| Whole job chunk, with bge query prefix | 0.67 | 0.63 / 0.59 |
| Whole job chunk, no prefix | 0.54 | 0.64 / 0.64 |
| **Bullet sub-chunk, with prefix (used)** | **0.97** | 0.73 / 0.61 |
| Bullet sub-chunk, no prefix | 0.93 | 0.74 / 0.65 |

Thresholds picked from bullet-level data:
- **"Requirement met" cutoff 0.68**: recall 0.94, false-positive rate 0.09 (`MET_THRESHOLD` in the fallback scorer).
- **Semantic rescale 0.55–0.80**: observed p10 0.61, p90 0.74.

Ranking check (fallback scorer, no LLM): the top 10 were 7/10 "strong" for the ICU RN job and
10/10 "strong" for the INFOSEC job. A PII-leak scan found **0** names, emails or phone numbers in
the 5,232 stored chunks (1,129 units + 4,103 bullets).

Re-run these checks whenever you change the model, chunking or prompts. This labelling is
synthetic and keyword-based, so it is a sanity check, not a validation study.

---

## 11. Testing

```bash
.venv/bin/python -m pytest -q        # 21 tests, ~1 s
```
Covered: blinding (identifiers removed, job content kept), section and job splitting, contextual
headers, bullet sub-chunks and parents, recursive split, experience-years union, credential
extraction (incl. compact licenses), knockouts, NPI check digit, verification badges, info
badges not scored, fusion bounds, shortlist k, four-fifths flags and significance.

End to end (manual, done for this build): seed → screen both jobs → UI ranking, evidence,
badges → apply via API → accommodation routed to human review → missing notice rejected →
reveal logged → decision with override flag → delete cascades (0 chunks left) → audit CSV export.

---

## 12. Limitations and what's next

**Known limitations**
- Blinding is regex + heuristics. A name not on the first line, or unusual formats, can slip through. Next step: add Microsoft Presidio / spaCy NER and a redaction QA step.
- Section and job detection assume common resume layouts. Scanned PDFs need OCR.
- Credential expiry is **self-reported**. Real verification needs state board / Nursys lookups (APIs need agreements). OIG matching by name needs human confirmation (DOB/NPI in production).
- Blinding reduces bias but doesn't remove it; proxies can survive. That's why the bias audit exists. The four-fifths dashboard is a monitor, not the independent audit NYC LL144 requires.
- The LLM rerank was exercised only through its fallback in this build (no API credentials available). The request shape was checked against the API, but rubric quality with Gemini still needs an evaluation set before production.
- No authentication or roles yet. Anyone with UI access can reveal identities (though it is logged).

**Next steps**
1. Auth and roles (recruiter, hiring manager, compliance auditor, admin).
2. Background jobs (indexing, screening) with a queue for bulk uploads.
3. An evaluation set of 50 labelled resumes for ranking and LLM-rubric quality, re-run on every change.
4. Real verification integrations (Nursys, NPPES on by default, the full LEIE file, SAM.gov exclusions).
5. "What's missing" coaching ("would rank #2 with ACLS"), and a candidate status portal.
6. HNSW index and a Postgres read replica once a single job exceeds ~100k chunks.
7. A full WCAG / Section 508 accessibility audit of the UI.
