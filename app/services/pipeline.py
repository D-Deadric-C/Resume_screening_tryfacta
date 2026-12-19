"""The two phases of the system.

INDEX (on apply, once per resume):
    text -> blind (PII -> encrypted vault) -> credentials -> structure chunks (+recursive) -> embed -> pgvector

SCREEN (when the job closes):
    requirements -> flat vector search -> per-candidate weighted score -> top-k (slots*10, 20..50)
    -> knockouts -> verification badges -> LLM pointwise rubric -> score fusion -> final top slots
"""
from datetime import datetime, timezone

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import (Candidate, Credential, IdentityVault, Job, ResumeChunk, ScreeningResult,
                        SelfId)
from app.services import vault
from app.services.audit import log_event
from app.services.blinding import blind
from app.services.chunking import chunk_resume, total_experience_years
from app.services.credentials import Cred, extract_credentials
from app.services.embeddings import get_embedder
from app.services.knockouts import check_knockouts
from app.services.llm_rerank import RUBRIC_VERSION, assess_all
from app.services.scoring import fuse
from app.services.search import semantic_rank, shortlist_k
from app.services.verification import verification_score, verify


def _next_code(db: Session) -> str:
    # Use the highest existing code, not a row count: after a right-to-delete, count() would
    # hand out a code that already exists.
    last = db.scalar(select(func.max(Candidate.code))) or "C-0000"
    return f"C-{int(last.split('-')[1]) + 1:04d}"


def index_application(db: Session, job: Job, filename: str, raw_text: str, *, ai_notice_ack: bool,
                      accommodation_requested: bool = False, self_id: dict | None = None,
                      source: str = "upload") -> Candidate:
    s = get_settings()
    b = blind(raw_text)
    chunks = chunk_resume(b.text, s.max_chunk_tokens)
    if not chunks:
        raise ValueError("Could not read any content from this resume.")
    creds = extract_credentials(b.text)

    cand = Candidate(job_id=job.id, code=_next_code(db), total_years=total_experience_years(chunks),
                     ai_notice_ack=ai_notice_ack, accommodation_requested=accommodation_requested, source=source)
    db.add(cand)
    db.flush()

    # Vault: identity + ORIGINAL text (nothing lost) + blinded text (to re-chunk deterministically).
    db.add(IdentityVault(candidate_id=cand.id, encrypted_blob=vault.seal({
        **b.pii, "filename": filename, "raw_text": raw_text, "blinded_text": b.text})))
    if self_id:
        db.add(SelfId(candidate_id=cand.id, **{k: v for k, v in self_id.items() if v}))
    for c in creds:
        db.add(Credential(candidate_id=cand.id, kind=c.kind, name=c.name, state=c.state,
                          expires=c.expires, has_number=c.has_number))

    emb = get_embedder()
    vectors = emb.embed_documents([c.embed_text for c in chunks])
    for i, (c, v) in enumerate(zip(chunks, vectors)):
        db.add(ResumeChunk(job_id=job.id, candidate_id=cand.id, section=c.section, chunk_index=i,
                           granularity=c.granularity, parent_index=c.parent_index,
                           role_title=c.role_title, years=c.years, header=c.header, chunk_text=c.text,
                           embedding=v, model_version=emb.model_version))

    log_event(db, "system", "application_indexed", job.id, cand.code,
              unit_chunks=sum(c.granularity == "unit" for c in chunks),
              bullet_chunks=sum(c.granularity == "bullet" for c in chunks),
              redactions=len(b.redactions), credentials=len(creds), model_version=emb.model_version,
              accommodation_requested=accommodation_requested)
    db.commit()  # one transaction: candidate, vault, chunks, credentials - all or nothing
    return cand


def run_screening(db: Session, job: Job, actor: str = "system") -> dict:
    s = get_settings()
    if not job.requirements:
        raise ValueError("Job has no requirements to screen against.")

    # Row lock on the job: a second Close & screen for the same job (double click, two tabs)
    # waits here until the first one commits, instead of both inserting results.
    db.execute(select(Job.id).where(Job.id == job.id).with_for_update())
    db.execute(delete(ScreeningResult).where(ScreeningResult.job_id == job.id))
    cands = {c.id: c for c in db.scalars(select(Candidate).where(Candidate.job_id == job.id))}
    # Candidates who asked for an ADA accommodation are routed to human review, not AI scoring.
    ai_cands = {cid for cid, c in cands.items() if not c.accommodation_requested}

    ranked = [r for r in semantic_rank(db, job.id, job.requirements) if r["candidate_id"] in ai_cands]
    k = shortlist_k(job.slots)
    shortlist = ranked[:k]

    # Knockouts + verification on the shortlist (verification may call external registries).
    enriched = []
    for r in shortlist:
        c = cands[r["candidate_id"]]
        ident = vault.unseal(db.get(IdentityVault, c.id).encrypted_blob)
        creds = [Cred(x.kind, x.name, x.state, x.expires, x.has_number)
                 for x in db.scalars(select(Credential).where(Credential.candidate_id == c.id))]
        chunks = chunk_resume(ident["blinded_text"], s.max_chunk_tokens)
        ko_pass, ko_reasons = check_knockouts(job.knockouts or [], creds, c.total_years)
        badges = verify(creds, chunks, ident, ident["blinded_text"])
        roles = [ch.header.strip("[]") for ch in chunks
                 if ch.granularity == "unit" and ch.section == "Experience" and ch.role_title]
        enriched.append({**r, "code": c.code, "total_years": c.total_years, "badges": badges, "roles": roles,
                         "knockout_pass": ko_pass, "knockout_reasons": ko_reasons})

    # Knockout passers first, so the LLM budget (top N) goes to candidates who can be hired.
    enriched.sort(key=lambda r: (r["knockout_pass"], r["semantic_score"]), reverse=True)
    job_ctx = {"title": job.title, "description": job.description, "requirements": job.requirements}
    assessments = assess_all(job_ctx, enriched)

    rows = []
    for i, (r, a) in enumerate(zip(enriched, assessments)):
        v = verification_score(r["badges"])
        r["llm_reviewed"] = i < s.llm_top_n   # stage 2 of the cascade: sent for LLM review
        rows.append((r, a, v, fuse(a["score"], r["semantic_score"], v)))
    # Knockout passers first; then the LLM-reviewed top N (the rerank only reorders inside
    # that group, so the cheaper scorer can never jump above it); then by fused score.
    rows.sort(key=lambda x: (x[0]["knockout_pass"], x[0]["llm_reviewed"], x[3]), reverse=True)

    # A re-screen must never wipe a human decision already made.
    decided = {"advanced", "rejected"}

    def set_status(cid, status):
        if cands[cid].status not in decided:
            cands[cid].status = status

    versions = {"embedding": get_embedder().model_version, "llm": s.llm_model if s.llm_enabled else None,
                "rubric": RUBRIC_VERSION, "weights": [s.w_llm, s.w_semantic, s.w_verification]}
    for rank, (r, a, v, final) in enumerate(rows, start=1):
        rec = r["knockout_pass"] and rank <= job.slots
        db.add(ScreeningResult(job_id=job.id, candidate_id=r["candidate_id"], semantic_score=r["semantic_score"],
                               llm_score=a["score"], verification_score=v, final_score=final, rank=rank,
                               shortlisted=True, recommended=rec, knockout_pass=r["knockout_pass"],
                               knockout_reasons=r["knockout_reasons"], evidence=r["evidence"],
                               badges=r["badges"], llm_output=a, versions=versions))
        set_status(r["candidate_id"], "recommended" if rec else "shortlisted")
    short_ids = {r["candidate_id"] for r in shortlist}
    for r in ranked[k:]:
        db.add(ScreeningResult(job_id=job.id, candidate_id=r["candidate_id"], semantic_score=r["semantic_score"],
                               evidence=r["evidence"], versions=versions))
        set_status(r["candidate_id"], "screened")
    for cid, c in cands.items():
        if c.accommodation_requested:
            set_status(cid, "human_review")

    job.status, job.closed_at = "closed", datetime.now(timezone.utc)
    summary = {"applicants": len(cands), "ai_screened": len(ranked), "shortlist_k": k,
               "shortlisted": len(short_ids), "recommended": sum(1 for i, x in enumerate(rows) if x[0]["knockout_pass"] and i < job.slots),
               "human_review": len(cands) - len(ai_cands),
               "llm_scored": sum(1 for _, a, _, _ in rows if a.get("scored_by") != "fallback"),
               "versions": versions}
    log_event(db, actor, "screening_run", job.id, None, **summary)
    db.commit()
    return summary
