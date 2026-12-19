import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Candidate, Credential, Decision, IdentityVault, Job, ScreeningResult
from app.schemas import DecisionIn, RevealIn
from app.services import vault
from app.services.audit import log_event
from app.services.parsing import extract_text
from app.services.pipeline import index_application

router = APIRouter(prefix="/api", tags=["candidates"])
MAX_BYTES = 5 * 1024 * 1024


@router.post("/jobs/{job_id}/apply")
async def apply(job_id: int, resume: UploadFile = File(...), ai_notice_ack: bool = Form(...),
                accommodation_requested: bool = Form(False),
                gender: str | None = Form(None), race_ethnicity: str | None = Form(None),
                age_band: str | None = Form(None), veteran: str | None = Form(None),
                disability: str | None = Form(None), db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    if job.status != "open":
        raise HTTPException(400, "This opening is closed")
    if not ai_notice_ack:
        raise HTTPException(400, "Applicant must acknowledge the AI-use notice (or request an accommodation)")
    data = await resume.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Resume too large (5 MB max)")
    try:
        text = extract_text(resume.filename or "resume.txt", data)
        cand = index_application(db, job, resume.filename or "resume", text, ai_notice_ack=ai_notice_ack,
                                 accommodation_requested=accommodation_requested,
                                 self_id={"gender": gender, "race_ethnicity": race_ethnicity, "age_band": age_band,
                                          "veteran": veteran, "disability": disability})
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"candidate_id": str(cand.id), "code": cand.code, "status": cand.status}


@router.get("/jobs/{job_id}/results")
def results(job_id: int, db: Session = Depends(get_db)):
    """Blinded ranking: codes only, no names."""
    rows = db.execute(
        select(ScreeningResult, Candidate).join(Candidate, Candidate.id == ScreeningResult.candidate_id)
        .where(ScreeningResult.job_id == job_id)
        .order_by(ScreeningResult.rank.is_(None), ScreeningResult.rank, ScreeningResult.semantic_score.desc())
    ).all()
    decisions = {d.candidate_id: d for d in db.scalars(select(Decision).where(Decision.job_id == job_id)
                                                        .order_by(Decision.id))}
    out = []
    for r, c in rows:
        creds = db.scalars(select(Credential).where(Credential.candidate_id == c.id)).all()
        d = decisions.get(c.id)
        out.append({
            "candidate_id": str(c.id), "code": c.code, "source": c.source, "status": c.status, "total_years": c.total_years,
            "rank": r.rank, "shortlisted": r.shortlisted, "recommended": r.recommended,
            "scores": {"final": r.final_score, "semantic": r.semantic_score, "llm": r.llm_score,
                       "verification": r.verification_score},
            "knockout_pass": r.knockout_pass, "knockout_reasons": r.knockout_reasons,
            "badges": r.badges, "llm": r.llm_output, "evidence": r.evidence,
            "credentials": [{"kind": x.kind, "name": x.name, "state": x.state,
                             "expires": x.expires.isoformat() if x.expires else None} for x in creds],
            "decision": {"decision": d.decision, "reason": d.reason, "reviewer": d.reviewer,
                         "overrode_ai": d.overrode_ai} if d else None,
            "versions": r.versions,
        })
    human = db.scalars(select(Candidate).where(Candidate.job_id == job_id, Candidate.accommodation_requested)).all()
    return {"results": out, "human_review": [{"candidate_id": str(c.id), "code": c.code} for c in human]}


@router.post("/candidates/{candidate_id}/reveal")
def reveal(candidate_id: uuid.UUID, body: RevealIn, db: Session = Depends(get_db)):
    """Unblind a candidate. Only allowed after screening ran; every reveal is audit-logged."""
    c = db.get(Candidate, candidate_id) or _404()
    if c.status in ("applied",):
        raise HTTPException(403, "Identity can only be revealed after the AI ranking is complete")
    ident = vault.unseal(db.get(IdentityVault, c.id).encrypted_blob)
    log_event(db, body.reviewer, "identity_revealed", c.job_id, c.code, purpose=body.purpose)
    db.commit()
    return {"code": c.code, "name": ident.get("name"), "emails": ident.get("emails", []),
            "phones": ident.get("phones", []), "filename": ident.get("filename")}


@router.post("/candidates/{candidate_id}/decision")
def decide(candidate_id: uuid.UUID, body: DecisionIn, db: Session = Depends(get_db)):
    c = db.get(Candidate, candidate_id) or _404()
    r = db.scalar(select(ScreeningResult).where(ScreeningResult.candidate_id == c.id))
    ai_recommended = bool(r and r.recommended)
    overrode = (body.decision == "advance") != ai_recommended
    db.add(Decision(job_id=c.job_id, candidate_id=c.id, decision=body.decision, reason=body.reason,
                    reviewer=body.reviewer, overrode_ai=overrode))
    c.status = "advanced" if body.decision == "advance" else "rejected"
    log_event(db, body.reviewer, "human_decision", c.job_id, c.code, decision=body.decision,
              reason=body.reason, ai_recommended=ai_recommended, overrode_ai=overrode)
    db.commit()
    return {"code": c.code, "status": c.status, "overrode_ai": overrode}


@router.delete("/candidates/{candidate_id}")
def delete_candidate(candidate_id: uuid.UUID, requested_by: str = "candidate", db: Session = Depends(get_db)):
    """Right to delete (e.g. CCPA): one transaction removes vault, chunks, vectors, scores, self-ID."""
    c = db.get(Candidate, candidate_id) or _404()
    code, job_id = c.code, c.job_id
    db.delete(c)
    log_event(db, requested_by, "candidate_deleted", job_id, code)
    db.commit()
    return {"deleted": code}


def _404():
    raise HTTPException(404, "Candidate not found")
