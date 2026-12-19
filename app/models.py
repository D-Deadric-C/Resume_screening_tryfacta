"""Database tables.

Privacy design:
  * identity_vault  - the ONLY place with PII (encrypted). Linked by candidate_id.
  * self_id         - voluntary demographics, used ONLY by the bias audit, never by scoring.
  * resume_chunks   - blinded text + embedding + metadata, in one row.
Deleting a candidate cascades to every table (right-to-delete in one transaction).
"""
import uuid
from datetime import date, datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (JSON, Boolean, Date, DateTime, Float, ForeignKey, Integer,
                        LargeBinary, String, Text, func)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.config import get_settings
from app.db import Base

DIM = get_settings().embedding_dim


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    location_state: Mapped[str | None] = mapped_column(String(2))
    slots: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(20), default="open")       # open | closed
    requirements: Mapped[list] = mapped_column(JSON, default=list)       # [{text, kind, weight}]
    knockouts: Mapped[list] = mapped_column(JSON, default=list)          # [{type, value}]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Candidate(Base):
    __tablename__ = "candidates"
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    code: Mapped[str] = mapped_column(String(12), index=True)            # "C-0042" shown to AI/UI
    status: Mapped[str] = mapped_column(String(20), default="applied")
    total_years: Mapped[float] = mapped_column(Float, default=0)
    ai_notice_ack: Mapped[bool] = mapped_column(Boolean, default=False)
    accommodation_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    source: Mapped[str] = mapped_column(String(20), default="upload")     # upload | synthetic
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    chunks = relationship("ResumeChunk", cascade="all, delete-orphan", passive_deletes=True)
    credentials = relationship("Credential", cascade="all, delete-orphan", passive_deletes=True)


class IdentityVault(Base):
    __tablename__ = "identity_vault"
    candidate_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), primary_key=True)
    encrypted_blob: Mapped[bytes] = mapped_column(LargeBinary)          # Fernet(JSON of PII + raw text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SelfId(Base):
    __tablename__ = "self_id"
    candidate_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), primary_key=True)
    gender: Mapped[str | None] = mapped_column(String(40))
    race_ethnicity: Mapped[str | None] = mapped_column(String(60))
    age_band: Mapped[str | None] = mapped_column(String(20))            # "under_40" | "40_plus"
    veteran: Mapped[str | None] = mapped_column(String(20))
    disability: Mapped[str | None] = mapped_column(String(20))


class Credential(Base):
    __tablename__ = "credentials"
    id: Mapped[int] = mapped_column(primary_key=True)
    candidate_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(20))        # license | cert | clearance | citizenship | npi
    name: Mapped[str] = mapped_column(String(40))        # RN, ACLS, Secret, US Citizen ...
    state: Mapped[str | None] = mapped_column(String(10))
    expires: Mapped[date | None] = mapped_column(Date)
    has_number: Mapped[bool] = mapped_column(Boolean, default=False)   # number itself lives in vault


class ResumeChunk(Base):
    __tablename__ = "resume_chunks"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    candidate_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), index=True)
    section: Mapped[str] = mapped_column(String(30))
    chunk_index: Mapped[int] = mapped_column(Integer)
    granularity: Mapped[str] = mapped_column(String(10), default="unit")   # unit | bullet
    parent_index: Mapped[int | None] = mapped_column(Integer)              # bullet -> its unit chunk
    role_title: Mapped[str | None] = mapped_column(String(200))
    years: Mapped[float | None] = mapped_column(Float)
    header: Mapped[str] = mapped_column(Text)
    chunk_text: Mapped[str] = mapped_column(Text)
    embedding = mapped_column(Vector(DIM), nullable=False)
    model_version: Mapped[str] = mapped_column(String(80))


class ScreeningResult(Base):
    __tablename__ = "screening_results"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    candidate_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), index=True)
    semantic_score: Mapped[float] = mapped_column(Float)
    llm_score: Mapped[float | None] = mapped_column(Float)
    verification_score: Mapped[float | None] = mapped_column(Float)
    final_score: Mapped[float | None] = mapped_column(Float)
    rank: Mapped[int | None] = mapped_column(Integer)
    shortlisted: Mapped[bool] = mapped_column(Boolean, default=False)   # made top-k
    recommended: Mapped[bool] = mapped_column(Boolean, default=False)   # made final top slots
    knockout_pass: Mapped[bool] = mapped_column(Boolean, default=True)
    knockout_reasons: Mapped[list] = mapped_column(JSON, default=list)
    evidence: Mapped[list] = mapped_column(JSON, default=list)          # per requirement best chunk
    badges: Mapped[list] = mapped_column(JSON, default=list)
    llm_output: Mapped[dict | None] = mapped_column(JSON)
    versions: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Decision(Base):
    __tablename__ = "decisions"
    id: Mapped[int] = mapped_column(primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    candidate_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("candidates.id", ondelete="CASCADE"))
    decision: Mapped[str] = mapped_column(String(20))      # advance | reject
    reason: Mapped[str] = mapped_column(Text)
    reviewer: Mapped[str] = mapped_column(String(100))
    overrode_ai: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AuditLog(Base):
    """Append-only. Candidate rows are deleted on request, so we store candidate code, not FK."""
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    actor: Mapped[str] = mapped_column(String(100))
    action: Mapped[str] = mapped_column(String(50), index=True)
    job_id: Mapped[int | None] = mapped_column(Integer, index=True)
    subject: Mapped[str | None] = mapped_column(String(40))
    details: Mapped[dict] = mapped_column(JSON, default=dict)


class LLMCache(Base):
    """Saved LLM answers. Key = sha256(model + rubric + system prompt + candidate prompt), so a
    hit means the exact same input: re-screening reuses the answer instead of calling again.
    Holds blinded output only (codes, no PII); rows go when the input changes (new key)."""
    __tablename__ = "llm_cache"
    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    model: Mapped[str] = mapped_column(String(80))
    output: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
