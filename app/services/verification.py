"""Authenticity checks -> badges. The LLM never verifies facts; real data + rules do.

Badge statuses: verified | warning | failed | info.  `info` never affects the score
(e.g. employment gaps: they can proxy for caregiving/disability, so we show, not penalise).

Checks:
  * license_expiry  - expired / expiring soon / valid (self-reported dates)
  * npi             - NPI check digit (Luhn with 80840 prefix, per CMS spec); optional live NPPES lookup
  * oig_leie        - name match against the OIG exclusion list CSV (uses vault identity)
  * timeline        - overlapping full-time jobs, future dates
  * claimed_years   - "10+ years" in summary vs years computed from job dates
  * gaps            - info only
"""
import csv
import re
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

import httpx

from app.config import ROOT, get_settings

VERIFIED, WARNING, FAILED, INFO = "verified", "warning", "failed", "info"
STATUS_POINTS = {VERIFIED: 1.0, WARNING: 0.5, FAILED: 0.0}


def badge(check: str, status: str, detail: str) -> dict:
    return {"check": check, "status": status, "detail": detail}


def npi_check_digit_valid(npi: str) -> bool:
    """CMS NPI check digit: Luhn over '80840' + first 9 digits."""
    if not re.fullmatch(r"\d{10}", npi):
        return False
    digits = [int(d) for d in "80840" + npi[:9]]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (10 - total % 10) % 10 == int(npi[9])


def nppes_lookup(npi: str) -> bool | None:
    """Live NPPES NPI Registry (public CMS API). None = could not check."""
    try:
        r = httpx.get("https://npiregistry.cms.hhs.gov/api/",
                      params={"version": "2.1", "number": npi}, timeout=8)
        return bool(r.json().get("result_count"))
    except Exception:
        return None


@lru_cache
def _leie_names() -> set[str]:
    path = Path(get_settings().leie_csv_path)
    path = path if path.is_absolute() else ROOT / path
    if not path.exists():
        return set()
    names = set()
    with path.open() as f:
        for row in csv.DictReader(f):
            first, last = (row.get("FIRSTNAME") or "").strip().lower(), (row.get("LASTNAME") or "").strip().lower()
            if first and last:
                names.add(f"{first} {last}")
    return names


def _norm_name(name: str) -> str:
    parts = [p for p in re.split(r"\s+", name.lower()) if p and not p.endswith(".")]
    return f"{parts[0]} {parts[-1]}" if len(parts) >= 2 else name.lower()


def verify(creds: list, chunks: list, identity: dict, blinded_text: str, today: date | None = None) -> list[dict]:
    today = today or date.today()
    s = get_settings()
    out: list[dict] = []

    # 1. License / cert expiry
    for c in creds:
        if c.kind in ("license", "cert") and c.expires:
            label = f"{c.name}" + (f" ({c.state})" if c.state else "")
            if c.expires < today:
                out.append(badge("license_expiry", FAILED, f"{label} expired {c.expires:%m/%Y}"))
            elif c.expires < today + timedelta(days=s.license_expiry_warn_days):
                out.append(badge("license_expiry", WARNING, f"{label} expires soon ({c.expires:%m/%Y})"))
            else:
                out.append(badge("license_expiry", VERIFIED, f"{label} valid through {c.expires:%m/%Y} (self-reported)"))
        elif c.kind == "license":
            out.append(badge("license_expiry", WARNING, f"{c.name} license: no expiry date stated"))

    # 2. NPI
    for npi in identity.get("npi", []) or []:
        if not npi_check_digit_valid(npi):
            out.append(badge("npi", FAILED, "NPI fails the CMS check-digit test"))
        elif s.verify_online:
            found = nppes_lookup(npi)
            if found is True:
                out.append(badge("npi", VERIFIED, "NPI found in NPPES registry"))
            elif found is False:
                out.append(badge("npi", FAILED, "NPI not found in NPPES registry"))
            else:
                out.append(badge("npi", WARNING, "NPPES registry unreachable; check digit valid"))
        else:
            out.append(badge("npi", VERIFIED, "NPI check digit valid (offline)"))

    # 3. OIG exclusion list
    name = identity.get("name")
    if name and _leie_names():
        if _norm_name(name) in _leie_names():
            out.append(badge("oig_leie", FAILED, "Name matches OIG exclusion list - human must confirm identity"))
        else:
            out.append(badge("oig_leie", VERIFIED, "No match on OIG exclusion list"))

    # 4. Timeline consistency
    jobs = sorted({(c.start, c.end, c.role_title) for c in chunks if c.start and c.end}, key=lambda x: x[0])
    for st, en, title in jobs:
        if st > today:
            out.append(badge("timeline", FAILED, f"'{title}' starts in the future ({st:%m/%Y})"))
    overlaps = 0
    for i in range(len(jobs)):
        for j in range(i + 1, len(jobs)):
            a, b = jobs[i], jobs[j]
            overlap_months = ((min(a[1], b[1]).year - b[0].year) * 12 + min(a[1], b[1]).month - b[0].month)
            if overlap_months > 3:
                overlaps += 1
    if jobs:
        out.append(badge("timeline", WARNING if overlaps else VERIFIED,
                         f"{overlaps} overlapping job(s) > 3 months - may be part-time/PRN, ask candidate"
                         if overlaps else "Job dates are consistent"))
        gaps = [(jobs[i][1], jobs[i + 1][0]) for i in range(len(jobs) - 1)
                if (jobs[i + 1][0] - jobs[i][1]).days > 365]
        if gaps:
            out.append(badge("gaps", INFO, f"{len(gaps)} gap(s) > 12 months (not scored)"))

    # 5. Claimed years vs computed years
    m = re.search(r"(\d{1,2})\+?\s+years", blinded_text.split("\n\n")[0] if blinded_text else "", re.I) \
        or re.search(r"(\d{1,2})\+?\s+years", blinded_text, re.I)
    if m and jobs:
        from app.services.chunking import total_experience_years

        claimed, computed = int(m.group(1)), total_experience_years(chunks)
        if claimed > computed + 1.5:
            out.append(badge("claimed_years", WARNING, f"Claims {claimed} yrs; job dates show {computed} yrs"))
        else:
            out.append(badge("claimed_years", VERIFIED, f"Claimed {claimed} yrs consistent with dates ({computed} yrs)"))
    return out


def verification_score(badges: list[dict]) -> float:
    pts = [STATUS_POINTS[b["status"]] for b in badges if b["status"] in STATUS_POINTS]
    return round(sum(pts) / len(pts), 3) if pts else 0.5
