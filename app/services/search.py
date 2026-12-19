"""Exact (flat) semantic search in pgvector + candidate-level aggregation.

There is intentionally NO vector index on resume_chunks, so Postgres compares the query
against every chunk of this job: exact cosine similarity, 100% recall. One job's applicants
are a few thousand chunks -> milliseconds. (Add HNSW only at 100k+ chunks.)
"""
from collections import defaultdict

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.services.embeddings import get_embedder

KIND_WEIGHT = {"must": 2.0, "nice": 1.0}

# Best-matching BULLET per candidate for ONE requirement, joined to its parent unit chunk
# (the parent is the context the LLM reads and cites). `<=>` = cosine distance.
BEST_CHUNK_SQL = text("""
    SELECT DISTINCT ON (b.candidate_id)
           b.candidate_id, b.section, b.header, b.chunk_text AS matched_text,
           COALESCE(p.id, b.id) AS chunk_id, COALESCE(p.chunk_text, b.chunk_text) AS chunk_text,
           1 - (b.embedding <=> CAST(:qvec AS vector)) AS similarity
    FROM resume_chunks b
    LEFT JOIN resume_chunks p
           ON p.candidate_id = b.candidate_id AND p.granularity = 'unit' AND p.chunk_index = b.parent_index
    WHERE b.job_id = :job_id AND b.model_version = :model_version AND b.granularity = 'bullet'
    ORDER BY b.candidate_id, b.embedding <=> CAST(:qvec AS vector)
""")


def shortlist_k(slots: int) -> int:
    s = get_settings()
    return max(s.k_min, min(s.k_max, slots * s.k_multiplier))


def requirement_weight(req: dict) -> float:
    return float(req.get("weight") or KIND_WEIGHT.get(req.get("kind", "must"), 1.0))


def semantic_rank(db: Session, job_id: int, requirements: list[dict]) -> list[dict]:
    """Return every applicant with a weighted semantic score + per-requirement evidence."""
    emb = get_embedder()
    per_cand: dict = defaultdict(lambda: {"evidence": [], "weighted": 0.0})
    total_w = sum(requirement_weight(r) for r in requirements) or 1.0

    for req in requirements:
        qvec = emb.embed_query(req["text"])
        rows = db.execute(BEST_CHUNK_SQL, {
            "qvec": str(qvec), "job_id": job_id, "model_version": emb.model_version,
        }).mappings().all()
        w = requirement_weight(req)
        for r in rows:
            sim = float(r["similarity"])
            c = per_cand[r["candidate_id"]]
            c["weighted"] += w * sim
            c["evidence"].append({
                "requirement": req["text"], "kind": req.get("kind", "must"),
                "similarity": round(sim, 4), "chunk_id": r["chunk_id"],
                "section": r["section"], "header": r["header"], "matched_text": r["matched_text"],
                "chunk_text": r["chunk_text"],
            })

    ranked = [{"candidate_id": cid, "semantic_score": round(v["weighted"] / total_w, 4),
               "evidence": v["evidence"]} for cid, v in per_cand.items()]
    ranked.sort(key=lambda x: x["semantic_score"], reverse=True)
    return ranked
