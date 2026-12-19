from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import Candidate, Job
from app.schemas import JobCreate
from app.services.audit import log_event
from app.services.jd import extract_requirements
from app.services.pipeline import run_screening

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


def job_dict(j: Job, applicants: int = 0) -> dict:
    return {"id": j.id, "title": j.title, "description": j.description, "location_state": j.location_state,
            "slots": j.slots, "status": j.status, "requirements": j.requirements, "knockouts": j.knockouts,
            "applicants": applicants, "created_at": j.created_at, "closed_at": j.closed_at}


@router.post("")
def create_job(body: JobCreate, db: Session = Depends(get_db)):
    reqs = [r.model_dump() for r in body.requirements] or extract_requirements(body.description)
    if not reqs:
        raise HTTPException(400, "Add requirements, or bullet points in the description to extract them from.")
    job = Job(title=body.title, description=body.description, location_state=body.location_state,
              slots=body.slots, requirements=reqs, knockouts=[k.model_dump() for k in body.knockouts])
    db.add(job)
    db.flush()
    log_event(db, "recruiter", "job_created", job.id, None, requirements=len(reqs), slots=body.slots)
    db.commit()
    return job_dict(job)


@router.get("")
def list_jobs(db: Session = Depends(get_db)):
    counts = dict(db.execute(select(Candidate.job_id, func.count()).group_by(Candidate.job_id)).all())
    return [job_dict(j, counts.get(j.id, 0)) for j in db.scalars(select(Job).order_by(Job.id.desc()))]


@router.get("/{job_id}")
def get_job(job_id: int, db: Session = Depends(get_db)):
    job = db.get(Job, job_id) or _404()
    n = db.scalar(select(func.count()).select_from(Candidate).where(Candidate.job_id == job_id))
    return job_dict(job, n)


@router.post("/{job_id}/close")
def close_and_screen(job_id: int, db: Session = Depends(get_db)):
    """Close the opening and run the full screening pipeline. Can be re-run (results are replaced)."""
    job = db.get(Job, job_id) or _404()
    try:
        return run_screening(db, job, actor="recruiter")
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/{job_id}/reopen")
def reopen(job_id: int, db: Session = Depends(get_db)):
    """Reopen a closed opening so new applications are accepted. Existing applicants and
    decisions are kept; the next Close & screen re-ranks everyone together."""
    job = db.get(Job, job_id) or _404()
    job.status, job.closed_at = "open", None
    log_event(db, "recruiter", "job_reopened", job.id, None)
    db.commit()
    return {"id": job.id, "status": job.status}


def _404():
    raise HTTPException(404, "Job not found")
