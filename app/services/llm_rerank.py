"""Pointwise LLM rerank with a fixed rubric (one candidate per call -> no position bias).

Input to the LLM (Gemini): blinded evidence chunks + verification badges + requirements. Never identity.
Output: validated JSON (score 0-100, per-requirement verdicts citing chunk ids, strengths, gaps).
If Gemini is disabled / unreachable / returns invalid JSON, a deterministic fallback scorer is used and
the result is marked `scored_by: "fallback"` so the audit trail is honest.
"""
import hashlib
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.config import get_settings

log = logging.getLogger(__name__)

RUBRIC_VERSION = "rubric-v1"
MET_THRESHOLD = 0.68

SYSTEM_PROMPT = """You are a fair, evidence-based screening assistant for US federal and healthcare hiring.
You score ONE blinded candidate against a job's requirements using a fixed rubric.

Rules:
- Use ONLY the evidence chunks provided. Do not assume skills that are not shown.
- Cite the chunk_id that supports each requirement you mark as met.
- Ignore anything that could indicate a protected characteristic (age, gender, race, religion,
  national origin, disability, veteran status, family status). Redacted tokens like [CANDIDATE],
  [YEAR], [AFFILIATION] are intentional; never guess what they hide.
- Employment gaps are not a negative signal.
- Verification badges are facts from external checks; a 'failed' badge should lower the score,
  'info' badges must not.
- A claim not backed by any job bullet (e.g. a skill only listed, never used) counts as weaker evidence.

Rubric (score 0-100):
- 60 pts: must-have requirements met with direct evidence (pro-rated)
- 20 pts: depth/recency/relevance of experience for this role
- 10 pts: nice-to-have requirements
- 10 pts: verification badges (verified credentials, consistent timeline)"""


class RequirementVerdict(BaseModel):
    requirement: str
    met: bool
    evidence_chunk_id: int | None = Field(default=None, description="chunk_id that proves it, if met")
    note: str


class LLMAssessment(BaseModel):
    score: int = Field(ge=0, le=100)
    requirements: list[RequirementVerdict]
    strengths: list[str]
    gaps: list[str]
    summary: str


def _build_prompt(job: dict, cand: dict) -> str:
    reqs = "\n".join(f"- [{r.get('kind', 'must').upper()}] {r['text']}" for r in job["requirements"])
    seen, ev_lines = set(), []
    for e in cand["evidence"]:
        if e["chunk_id"] in seen:
            continue
        seen.add(e["chunk_id"])
        ev_lines.append(f"<chunk id=\"{e['chunk_id']}\">\n{e['header']}\n{e['chunk_text']}\n</chunk>")
    matches = "\n".join(f"- {e['requirement']} -> closest line (chunk {e['chunk_id']}, similarity {e['similarity']:.2f}): "
                         f"{e.get('matched_text', '')}" for e in cand["evidence"])
    badges = "\n".join(f"- {b['check']}: {b['status']} - {b['detail']}" for b in cand.get("badges", [])) or "- none"
    return (f"<job title=\"{job['title']}\">\n{job['description'][:3000]}\n\nRequirements:\n{reqs}\n</job>\n\n"
            f"<candidate code=\"{cand['code']}\" computed_total_years=\"{cand.get('total_years')}\">\n"
            + "\n".join(ev_lines) + f"\n</candidate>\n\n<retrieval_hints>\n{matches}\n</retrieval_hints>\n\n<verification_badges>\n{badges}\n</verification_badges>\n\n"
            "Score this candidate with the rubric.")


def fallback_assessment(job: dict, cand: dict) -> dict:
    """Deterministic scorer: requirement met if its best bullet similarity >= MET_THRESHOLD.

    0.68 measured on the demo set: recall 0.94, false-positive rate 0.09 (README, "Calibration")."""
    verdicts, met_must, n_must, met_nice, n_nice = [], 0, 0, 0, 0
    best = {}
    for e in cand["evidence"]:
        if e["requirement"] not in best or e["similarity"] > best[e["requirement"]]["similarity"]:
            best[e["requirement"]] = e
    for r in job["requirements"]:
        e = best.get(r["text"])
        met = bool(e and e["similarity"] >= MET_THRESHOLD)
        if r.get("kind", "must") == "must":
            n_must += 1
            met_must += met
        else:
            n_nice += 1
            met_nice += met
        verdicts.append({"requirement": r["text"], "met": met,
                         "evidence_chunk_id": e["chunk_id"] if met else None,
                         "note": "closest line clears the threshold" if met else "closest line below threshold" if e else "no evidence"})
    from app.services.verification import verification_score

    score = 60 * (met_must / n_must if n_must else 1) + 10 * (met_nice / n_nice if n_nice else 1) \
        + 20 * min(1.0, (cand.get("total_years") or 0) / 8) + 10 * verification_score(cand.get("badges", []))
    return {"score": round(score), "requirements": verdicts,
            "strengths": [v["requirement"] for v in verdicts if v["met"]][:4],
            "gaps": [v["requirement"] for v in verdicts if not v["met"]][:4],
            "summary": "Scored by deterministic fallback (LLM not configured or unavailable).",
            "scored_by": "fallback", "rubric_version": RUBRIC_VERSION}


_warned: set[str] = set()

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Gemini structured output: the reply must match this schema (OpenAPI subset).
_GEMINI_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "score": {"type": "INTEGER"},
        "requirements": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "requirement": {"type": "STRING"},
            "met": {"type": "BOOLEAN"},
            "evidence_chunk_id": {"type": "INTEGER", "nullable": True},
            "note": {"type": "STRING"}},
            "required": ["requirement", "met", "note"]}},
        "strengths": {"type": "ARRAY", "items": {"type": "STRING"}},
        "gaps": {"type": "ARRAY", "items": {"type": "STRING"}},
        "summary": {"type": "STRING"},
    },
    "required": ["score", "requirements", "strengths", "gaps", "summary"],
}


def _warn_once(msg: str) -> None:
    if msg not in _warned:
        _warned.add(msg)
        log.warning(msg)


def _cache_key(model: str, prompt: str) -> str:
    return hashlib.sha256("\x1f".join([model, RUBRIC_VERSION, SYSTEM_PROMPT, prompt]).encode()).hexdigest()


def _cache_get(key: str) -> dict | None:
    from app.db import SessionLocal
    from app.models import LLMCache
    with SessionLocal() as db:
        row = db.get(LLMCache, key)
        return dict(row.output) if row else None


def _cache_put(key: str, model: str, out: dict) -> None:
    from sqlalchemy.dialects.postgresql import insert

    from app.db import SessionLocal
    from app.models import LLMCache
    with SessionLocal() as db:
        db.execute(insert(LLMCache).values(key=key, model=model, output=out).on_conflict_do_nothing())
        db.commit()


def _retry_delay(r: httpx.Response, attempt: int) -> float:
    """Seconds to wait before retrying. Gemini 429s say how long in RetryInfo.retryDelay."""
    try:
        for d in r.json()["error"].get("details", []):
            m = re.fullmatch(r"([\d.]+)s", str(d.get("retryDelay", "")))
            if m:
                return min(float(m.group(1)), 60.0) + 1
    except Exception:
        pass
    return 4.0 * (attempt + 1)


def assess_one(job: dict, cand: dict) -> dict:
    s = get_settings()
    if not s.llm_enabled:
        return fallback_assessment(job, cand)
    if not s.gemini_api_key:
        _warn_once("GEMINI_API_KEY not set - using deterministic fallback scorer.")
        return fallback_assessment(job, cand)
    prompt = _build_prompt(job, cand)
    key = _cache_key(s.llm_model, prompt)
    cached = _cache_get(key)
    if cached:
        return cached
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                             "responseSchema": _GEMINI_SCHEMA},
    }
    try:
        for attempt in range(6):
            r = httpx.post(GEMINI_URL.format(model=s.llm_model), json=body, timeout=60,
                           headers={"x-goog-api-key": s.gemini_api_key})
            # 429 = quota/rate limit (free tier), 503 = model overloaded: wait and retry.
            if r.status_code not in (429, 503):
                break
            time.sleep(_retry_delay(r, attempt))
        if r.status_code != 200:
            log.warning("Gemini API error %s for %s: %s; using fallback", r.status_code, cand["code"], r.text[:200])
            return fallback_assessment(job, cand)
        parts = r.json()["candidates"][0]["content"]["parts"]
        out = LLMAssessment.model_validate_json("".join(p.get("text", "") for p in parts)).model_dump()
    except (httpx.HTTPError, KeyError, IndexError, ValidationError) as e:
        log.warning("Gemini unavailable or invalid reply for %s (%s); using fallback", cand["code"], type(e).__name__)
        return fallback_assessment(job, cand)
    out["score"] = max(0, min(100, out["score"]))
    out.update(scored_by=s.llm_model, rubric_version=RUBRIC_VERSION)
    _cache_put(key, s.llm_model, out)   # only successful answers are saved
    return out


def assess_all(job: dict, cands: list[dict]) -> list[dict]:
    """LLM-score the top `llm_top_n` of the shortlist (default: all of it); any rest get the
    deterministic rubric. `cands` arrive knockout-passers first, then by semantic score."""
    n = get_settings().llm_top_n
    with ThreadPoolExecutor(max_workers=get_settings().llm_max_workers) as pool:
        top = list(pool.map(lambda c: assess_one(job, c), cands[:n]))
    return top + [fallback_assessment(job, c) for c in cands[n:]]
