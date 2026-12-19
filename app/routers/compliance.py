import csv
import io

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import AuditLog, Candidate, Decision, ScreeningResult, SelfId
from app.services.bias import ATTRIBUTES, four_fifths

router = APIRouter(prefix="/api", tags=["compliance"])


@router.get("/jobs/{job_id}/bias")
def bias_report(job_id: int, stage: str = "recommended", db: Session = Depends(get_db)):
    """Four-fifths rule per attribute. stage = shortlisted | recommended | advanced."""
    if stage not in ("shortlisted", "recommended", "advanced"):
        raise HTTPException(400, "stage must be shortlisted, recommended or advanced")
    cands = db.scalars(select(Candidate).where(Candidate.job_id == job_id)).all()
    sids = {s.candidate_id: s for s in db.scalars(select(SelfId).where(SelfId.candidate_id.in_([c.id for c in cands])))}
    res = {r.candidate_id: r for r in db.scalars(select(ScreeningResult).where(ScreeningResult.job_id == job_id))}
    adv = {d.candidate_id for d in db.scalars(select(Decision).where(Decision.job_id == job_id,
                                                                     Decision.decision == "advance"))}
    rows = []
    for c in cands:
        s, r = sids.get(c.id), res.get(c.id)
        selected = {"shortlisted": bool(r and r.shortlisted), "recommended": bool(r and r.recommended),
                    "advanced": c.id in adv}.get(stage, False)
        rows.append({a: getattr(s, a, None) if s else None for a in ATTRIBUTES} | {"selected": selected})
    return {"job_id": job_id, "stage": stage, "applicants": len(rows),
            "attributes": [four_fifths(rows, a) for a in ATTRIBUTES],
            "note": "Self-ID is voluntary and never used for scoring. Groups under 5 are not flagged."}


@router.get("/audit")
def audit(job_id: int | None = None, limit: int = 200, db: Session = Depends(get_db)):
    q = select(AuditLog).order_by(AuditLog.id.desc()).limit(limit)
    if job_id:
        q = q.where(AuditLog.job_id == job_id)
    return [{"id": a.id, "ts": a.ts, "actor": a.actor, "action": a.action, "job_id": a.job_id,
             "subject": a.subject, "details": a.details} for a in db.scalars(q)]


@router.get("/audit/export.csv")
def audit_csv(job_id: int | None = None, db: Session = Depends(get_db)):
    q = select(AuditLog).order_by(AuditLog.id)
    if job_id:
        q = q.where(AuditLog.job_id == job_id)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "timestamp", "actor", "action", "job_id", "subject", "details"])
    for a in db.scalars(q):
        w.writerow([a.id, a.ts.isoformat(), a.actor, a.action, a.job_id, a.subject, a.details])
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=audit_log.csv"})
