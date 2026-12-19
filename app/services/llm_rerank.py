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

RUBRIC_VERSION = "rubric-v2"
MET_THRESHOLD = 0.68

SYSTEM_PROMPT = """You are a strict, evidence-based screening assistant for US federal and healthcare hiring.
You rate ONE blinded candidate against a job's requirements. You do NOT give an overall score:
the system computes it from your ratings with a fixed formula.

Rules:
- Use ONLY the evidence chunks and role history provided. Do not assume skills that are not shown.
- Ignore anything that could indicate a protected characteristic (age, gender, race, religion,
  national origin, disability, veteran status, family status). Redacted tokens like [CANDIDATE],
  [YEAR], [AFFILIATION] are intentional; never guess what they hide.
- Employment gaps are not a negative signal. Verification badges are scored separately; ignore them here.

For EACH requirement give a level (be strict; most candidates are 1-2, a 3 must be earned):
  0 = no evidence at all.
  1 = only listed (skills/summary/certification), or adjacent/related work, not hands-on doing it.
  2 = hands-on evidence in a job bullet, but limited: one role, under 3 years, or generic wording.
  3 = hands-on, specific evidence (tools, scale, outcomes) across 2+ roles or 3+ years in a relevant role.
Cite evidence_chunk_id for levels 2-3.

Then rate depth (0-4) of directly relevant experience for THIS role, from the role history:
  0 = none; 1 = under 2 years or mostly unrelated roles; 2 = 2-4 years relevant or mixed roles;
  3 = 4-7 years in directly relevant roles; 4 = 7+ years directly relevant at a senior level."""


class RequirementVerdict(BaseModel):
    requirement: str
    level: int = Field(ge=0, le=3)
    evidence_chunk_id: int | None = Field(default=None, description="chunk_id that proves it, for level 2-3")
    note: str


class LLMAssessment(BaseModel):
    requirements: list[RequirementVerdict]
    depth: int = Field(ge=0, le=4)
    strengths: list[str]
    gaps: list[str]
    summary: str


def _norm_req(t: str) -> str:
    """'[MUST] 3+ years ICU' -> '3+ years icu' (the LLM sometimes echoes the prompt's tag)."""
    return re.sub(r"^\s*\[(must|nice)\]\s*", "", t, flags=re.I).strip().lower()


def _levels_by_requirement(job: dict, a: dict) -> dict:
    """Map each job requirement text -> the LLM's level. Match on normalised text; if the LLM
    paraphrased but returned one verdict per requirement, fall back to matching by position."""
    reqs, verdicts = job["requirements"], a["requirements"]
    by_text = {_norm_req(v["requirement"]): v["level"] for v in verdicts}
    out = {r["text"]: by_text[_norm_req(r["text"])] for r in reqs if _norm_req(r["text"]) in by_text}
    if len(out) < len(reqs) and len(verdicts) == len(reqs):
        out = {r["text"]: out.get(r["text"], v["level"]) for r, v in zip(reqs, verdicts)}
    return out


def rubric_score(job: dict, a: dict) -> int:
    """Fixed formula over the LLM's ratings: 70 must-haves + 10 nice-to-haves + 20 depth.
    Requirements the LLM skipped count as level 0."""
    levels = _levels_by_requirement(job, a)
    def avg(kind):
        rs = [r for r in job["requirements"] if r.get("kind", "must") == kind]
        return sum(levels.get(r["text"], 0) / 3 for r in rs) / len(rs) if rs else 1.0
    return round(70 * avg("must") + 10 * avg("nice") + 20 * a["depth"] / 4)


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
    roles = "\n".join(f"- {r}" for r in cand.get("roles", [])) or "- none found"
    return (f"<job title=\"{job['title']}\">\n{job['description'][:3000]}\n\nRequirements:\n{reqs}\n</job>\n\n"
            f"<candidate code=\"{cand['code']}\" computed_total_years=\"{cand.get('total_years')}\">\n"
            + "\n".join(ev_lines) + f"\n</candidate>\n\n<role_history>\n{roles}\n</role_history>\n\n<retrieval_hints>\n{matches}\n</retrieval_hints>\n\n"
            "Rate each requirement and the depth. Copy each requirement text exactly.")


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
    # Same scale as rubric_score (70 must / 10 nice / 20 depth); verification is fused separately.
    score = 70 * (met_must / n_must if n_must else 1) + 10 * (met_nice / n_nice if n_nice else 1) \
        + 20 * min(1.0, (cand.get("total_years") or 0) / 8)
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
        "requirements": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
            "requirement": {"type": "STRING"},
            "level": {"type": "INTEGER"},
            "evidence_chunk_id": {"type": "INTEGER", "nullable": True},
            "note": {"type": "STRING"}},
            "required": ["requirement", "level", "note"]}},
        "depth": {"type": "INTEGER"},
        "strengths": {"type": "ARRAY", "items": {"type": "STRING"}},
        "gaps": {"type": "ARRAY", "items": {"type": "STRING"}},
        "summary": {"type": "STRING"},
    },
    "required": ["requirements", "depth", "strengths", "gaps", "summary"],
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
        cached["score"] = rubric_score(job, cached)   # formula applied fresh to the saved ratings
        return cached
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                             "responseSchema": _GEMINI_SCHEMA},
    }
    try:
        # Hard time budget per candidate, so a live screening can never hang on rate limits.
        deadline = time.monotonic() + s.llm_max_wait_s
        for attempt in range(6):
            left = deadline - time.monotonic()
            r = httpx.post(GEMINI_URL.format(model=s.llm_model), json=body, timeout=max(5.0, left),
                           headers={"x-goog-api-key": s.gemini_api_key})
            # 429 = quota/rate limit (free tier), 503 = model overloaded: wait and retry.
            if r.status_code not in (429, 503):
                break
            wait = _retry_delay(r, attempt)
            if time.monotonic() + wait > deadline:
                break                      # over budget: use the rubric fallback for this one
            time.sleep(wait)
        if r.status_code != 200:
            log.warning("Gemini API error %s for %s: %s; using fallback", r.status_code, cand["code"], r.text[:200])
            return fallback_assessment(job, cand)
        parts = r.json()["candidates"][0]["content"]["parts"]
        out = LLMAssessment.model_validate_json("".join(p.get("text", "") for p in parts)).model_dump()
    except (httpx.HTTPError, KeyError, IndexError, ValidationError) as e:
        log.warning("Gemini unavailable or invalid reply for %s (%s); using fallback", cand["code"], type(e).__name__)
        return fallback_assessment(job, cand)
    for v in out["requirements"]:
        v["met"] = v["level"] >= 2          # UI tick: hands-on evidence
    out["score"] = rubric_score(job, out)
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
