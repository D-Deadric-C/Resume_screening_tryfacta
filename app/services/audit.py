from sqlalchemy.orm import Session

from app.models import AuditLog


def log_event(db: Session, actor: str, action: str, job_id: int | None = None,
              subject: str | None = None, **details) -> None:
    db.add(AuditLog(actor=actor, action=action, job_id=job_id, subject=subject, details=details))
