"""Score fusion: final = w_llm*LLM + w_sem*semantic + w_ver*verification (all on 0-1).

Semantic cosine (bge-small, bullet level, with query prefix) sits in ~0.55-0.80 on the demo
set (p10 0.61, p90 0.74), so we rescale it to 0-1 with a fixed (not per-batch) mapping. Fixed = a candidate's score does not change
because of who else applied, which keeps the number auditable.
"""
from app.config import get_settings

SEM_FLOOR, SEM_CEIL = 0.55, 0.80


def normalise_semantic(sim: float) -> float:
    return max(0.0, min(1.0, (sim - SEM_FLOOR) / (SEM_CEIL - SEM_FLOOR)))


def fuse(llm_score_0_100: float, semantic: float, verification: float) -> float:
    s = get_settings()
    return round(s.w_llm * (llm_score_0_100 / 100) + s.w_semantic * normalise_semantic(semantic)
                 + s.w_verification * verification, 4)
