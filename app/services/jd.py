"""Turn a pasted job description into editable requirements when none are given.

Rule-based: bullet lines become requirements; bullets under a "preferred / nice to have"
heading become `nice`, everything else `must`. The recruiter can edit them before closing.
"""
import re

NICE_HDR = re.compile(r"(preferred|nice to have|desired|bonus|plus)", re.I)
REQ_HDR = re.compile(r"(required|requirements|qualifications|must have|minimum)", re.I)


def extract_requirements(description: str) -> list[dict]:
    reqs, kind = [], "must"
    for ln in description.splitlines():
        s = ln.strip()
        if not s:
            continue
        if not s.startswith(("-", "•", "*")) and len(s) < 60 and s.endswith(":"):
            kind = "nice" if NICE_HDR.search(s) else "must" if REQ_HDR.search(s) else kind
            continue
        if s.startswith(("-", "•", "*")):
            text = s.lstrip("-•* ").strip()
            if len(text) > 3:
                reqs.append({"text": text, "kind": kind})
    return reqs
