"""Hard yes/no requirements, checked with rules (fast, cheap, explainable). Not AI.

Job knockouts look like:
  {"type": "license", "value": "RN", "state": "MD"}   # state optional; NLC (compact) also accepted
  {"type": "cert", "value": "ACLS"}
  {"type": "clearance", "value": "Secret"}           # Secret or higher passes
  {"type": "citizenship", "value": "US Citizen"}
  {"type": "min_years", "value": 3}
A failed knockout FLAGS the candidate for human review; it is never a silent auto-reject.
"""
from datetime import date

from app.services.credentials import CLEARANCE_RANK

_CLEARANCE_BY_LOWER = {k.lower(): v for k, v in CLEARANCE_RANK.items()}


def check_knockouts(knockouts: list[dict], creds: list, total_years: float,
                    today: date | None = None) -> tuple[bool, list[str]]:
    today = today or date.today()
    reasons = []

    def current(c) -> bool:  # an expired license/cert does not satisfy a hard requirement
        return c.expires is None or c.expires >= today

    for k in knockouts:
        t, v = k.get("type"), k.get("value")
        if t == "license":
            want_state = (k.get("state") or "").upper()
            ok = any(c.kind == "license" and c.name.upper() == str(v).upper() and current(c)
                     and (not want_state or (c.state or "").upper() in (want_state, "NLC")) for c in creds)
            if not ok:
                reasons.append(f"Missing or expired required license: {v}" + (f" ({k['state']} or compact)" if k.get("state") else ""))
        elif t == "cert":
            if not any(c.kind == "cert" and str(v).lower() in c.name.lower() and current(c) for c in creds):
                reasons.append(f"Missing or expired required certification: {v}")
        elif t == "clearance":
            need = _CLEARANCE_BY_LOWER.get(str(v).strip().lower())
            if need is None:
                reasons.append(f"Unknown clearance level in job: {v}")
                continue
            held = [c.name for c in creds if c.kind == "clearance"]
            have = max((CLEARANCE_RANK.get(n, 0) for n in held), default=0)
            if have < need:
                best = max(held, key=lambda n: CLEARANCE_RANK.get(n, 0)) if held else None
                reasons.append(f"Needs {v} clearance or higher; resume shows {best}" if best
                               else f"Needs {v} clearance or higher; no clearance stated")
        elif t == "citizenship":
            if not any(c.kind == "citizenship" for c in creds):
                reasons.append("US citizenship not stated (required for this federal role)")
        elif t == "min_years":
            if total_years < float(v):
                reasons.append(f"Experience {total_years} yrs < required {v} yrs")
    return (not reasons), reasons
