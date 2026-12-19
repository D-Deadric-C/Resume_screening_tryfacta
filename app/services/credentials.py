"""Extract structured credentials (licenses, certs, clearance, citizenship) from resume text.

Exact facts like "RN, Maryland, expires 03/2027" are checked by rules, not by embeddings.
"""
import re
from dataclasses import dataclass
from datetime import date

US_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL", "IN", "IA", "KS",
    "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC",
    "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
}
LICENSES = ["APRN-NP", "APRN", "RN", "LPN", "LVN", "NP", "FNP", "MD", "DO", "PA-C", "CNA", "RRT", "PharmD", "PT", "OT"]
CERTS = ["BLS", "ACLS", "PALS", "NRP", "TNCC", "CCRN", "CEN", "PMP", "CISSP", "Security+",
         "AWS Certified Solutions Architect", "ITIL", "CAP", "CISA"]
CLEARANCES = ["TS/SCI", "Top Secret", "Secret", "Public Trust"]
CLEARANCE_RANK = {"Public Trust": 1, "Secret": 2, "Top Secret": 3, "TS/SCI": 4}

EXPIRY = re.compile(r"(?:exp(?:ires|iration|\.)?|valid (?:through|until|thru))\s*[:\-]?\s*(\d{1,2})/(\d{4})", re.I)
COMPACT = re.compile(r"\b(multi[- ]?state|compact|NLC)\b", re.I)
CITIZEN = re.compile(r"\bU\.?S\.? citizen(?:ship)?\b", re.I)


@dataclass
class Cred:
    kind: str
    name: str
    state: str | None = None
    expires: date | None = None
    has_number: bool = False


def _expiry(line: str) -> date | None:
    m = EXPIRY.search(line)
    if not m:
        return None
    month = max(1, min(12, int(m.group(1))))
    return date(int(m.group(2)), month, 1)


def extract_credentials(text: str) -> list[Cred]:
    creds: list[Cred] = []
    seen = set()
    for line in text.splitlines():
        found = [lic for lic in LICENSES
                 if re.search(rf"(?<![\w-]){re.escape(lic)}(?![\w-])", line) and re.search(r"licen[sc]", line, re.I)]
        # "MD" is both a physician license and Maryland. In "RN License, MD" it is the state, so
        # count MD as a license only when the line clearly says so.
        if "MD" in found and not re.search(r"\bMD\s+licen|physician|medical licen", line, re.I):
            found.remove("MD")
        for lic in found:
            state = next((s for s in re.findall(r"\b([A-Z]{2})\b", line) if s in US_STATES and s != lic), None)
            if COMPACT.search(line):
                state = "NLC"
            key = ("license", lic, state)
            if key not in seen:
                seen.add(key)
                creds.append(Cred("license", lic, state, _expiry(line), "LICENSE-NO" in line))
        for cert in CERTS:
            if re.search(rf"(?<![\w-]){re.escape(cert)}(?![\w])", line):
                key = ("cert", cert, None)
                if key not in seen:
                    seen.add(key)
                    creds.append(Cred("cert", cert, None, _expiry(line)))
        for clr in CLEARANCES:
            if re.search(rf"\b{re.escape(clr)}\b", line) and re.search(r"clearance|trust", line, re.I):
                key = ("clearance", clr, None)
                if key not in seen:
                    seen.add(key)
                    creds.append(Cred("clearance", clr))
                break  # take the highest-specificity match listed first
        if CITIZEN.search(line) and ("citizenship", "US Citizen", None) not in seen:
            seen.add(("citizenship", "US Citizen", None))
            creds.append(Cred("citizenship", "US Citizen"))
        if "NPI-NO" in line and ("npi", "NPI", None) not in seen:
            seen.add(("npi", "NPI", None))
            creds.append(Cred("npi", "NPI", has_number=True))
    return creds
