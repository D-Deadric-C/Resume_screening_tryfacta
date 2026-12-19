"""Blind a resume BEFORE chunking / embedding / LLM.

Removes direct identifiers and common proxies for protected traits (Title VII, ADEA, ADA,
Illinois HB 3773). Everything removed is returned in `pii` so it can be stored in the vault.

Kept on purpose: job dates (needed to compute experience) and license *types*/states.
Removed: name, contact info, address/zip, DOB, SSN, URLs, graduation years, pronouns,
supervisor names (federal resumes), license/NPI numbers, affinity-group words.
"""
import re
from dataclasses import dataclass, field

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")
URL = re.compile(r"(?:https?://|www\.)\S+|linkedin\.com/\S+", re.I)
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
DOB = re.compile(r"\b(?:DOB|Date of Birth|Born)\s*[:\-]?\s*[\w/ ,.-]{4,20}", re.I)
STREET = re.compile(
    r"\b\d{1,6}\s+(?:[A-Z][a-z]+\s){1,3}(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Dr|Drive|Ln|Lane|Ct|Way|Pl)\b\.?[^\n]*",
)
CITY_STATE_ZIP = re.compile(r"\b[A-Z][a-zA-Z .]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")
ZIP = re.compile(r"\b\d{5}(?:-\d{4})?\b")
NPI = re.compile(r"\bNPI\s*(?:#|No\.?|Number)?\s*[:\-]?\s*(\d{10})\b", re.I)
LICENSE_NO = re.compile(
    r"\b(?:License|Lic\.?|Cert(?:ificate)?)\s*(?:#|No\.?|Number)\s*[:\-]?\s*([A-Z]{0,4}-?\d{4,10})\b", re.I)
SUPERVISOR = re.compile(r"^(\s*Supervisor\s*:\s*)([^,\n;]+)(.*)$", re.I | re.M)
YEAR = re.compile(r"\b(19|20)\d{2}\b")

PRONOUNS = {
    r"\bshe\b": "they", r"\bhe\b": "they", r"\bher\b": "their", r"\bhis\b": "their",
    r"\bhim\b": "them", r"\bhers\b": "theirs", r"\bherself\b": "themself", r"\bhimself\b": "themself",
}
AFFINITY = re.compile(
    r"\b(?:women'?s|men'?s|sorority|fraternity|church|christian|catholic|muslim|islamic|jewish|"
    r"hindu|sikh|buddhist|hispanic|latina|latino|latinx|african[- ]american|asian[- ]american|"
    r"native american|lgbtq\+?|gay|lesbian|mother of|father of|maternity|paternity)\b",
    re.I,
)
EDU_HEADERS = re.compile(r"^\s*(education|academic background)\s*:?\s*$", re.I)
ANY_HEADER = re.compile(
    r"^\s*(summary|profile|objective|professional summary|experience|work experience|professional experience|"
    r"employment history|work history|skills|technical skills|core competencies|education|"
    r"academic background|certifications?|licenses?|licensure|licenses (?:&|and) certifications|"
    r"certifications (?:&|and) licenses|clearance|additional information)\s*:?\s*$",
    re.I,
)
NAME_LINE = re.compile(r"^[A-Z][a-zA-Z'\-]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-zA-Z'\-]+){1,2}(?:,\s*[A-Z\-]{2,6})*$")


@dataclass
class BlindResult:
    text: str
    pii: dict = field(default_factory=dict)
    redactions: list[str] = field(default_factory=list)


def _sub(pattern, repl, text, label, result: BlindResult, store_key: str | None = None):
    found = pattern.findall(text) if store_key else None

    def _r(m):
        result.redactions.append(label)
        return repl

    text = pattern.sub(_r, text)
    if store_key and found:
        result.pii.setdefault(store_key, []).extend(
            f if isinstance(f, str) else "".join(f) for f in found)
    return text


def blind(raw: str) -> BlindResult:
    res = BlindResult(text="")
    lines = [ln.rstrip() for ln in raw.splitlines()]

    # 1. Name = first non-empty line that looks like a name (resume convention).
    name = None
    for i, ln in enumerate(lines):
        if ln.strip():
            candidate = ln.strip()
            if NAME_LINE.match(candidate) and not ANY_HEADER.match(candidate):
                name = candidate.split(",")[0].strip()
                lines[i] = "[CANDIDATE]"
                res.redactions.append("name")
            break
    res.pii["name"] = name
    text = "\n".join(lines)

    # 2. Name tokens anywhere else (e.g. "Jane's team").
    if name:
        for tok in {t for t in re.split(r"\s+", name) if len(t) > 2 and not t.endswith(".")}:
            text = re.sub(rf"\b{re.escape(tok)}\b", "[CANDIDATE]", text)

    # 3. Direct identifiers -> stored in vault.
    text = _sub(EMAIL, "[EMAIL]", text, "email", res, "emails")
    text = _sub(URL, "[URL]", text, "url", res, "urls")
    text = _sub(SSN, "[SSN]", text, "ssn", res, "ssn")
    text = _sub(NPI, "NPI [NPI-NO]", text, "npi", res, "npi")
    text = _sub(LICENSE_NO, "License # [LICENSE-NO]", text, "license_no", res, "license_numbers")
    text = _sub(PHONE, "[PHONE]", text, "phone", res, "phones")
    text = _sub(DOB, "[DOB]", text, "dob", res, "dob")
    text = _sub(STREET, "[ADDRESS]", text, "address", res, "addresses")
    text = _sub(CITY_STATE_ZIP, "[CITY-STATE-ZIP]", text, "city_state_zip", res, "locations")

    # 4. Federal resumes list supervisor names - PII of a third party.
    sup = SUPERVISOR.findall(text)
    if sup:
        res.pii["supervisors"] = [s[1].strip() for s in sup]
        res.redactions += ["supervisor"] * len(sup)
        text = SUPERVISOR.sub(lambda m: f"{m.group(1)}[SUPERVISOR]{m.group(3)}", text)

    # 5. Graduation years leak age -> drop years inside the Education section only.
    out, in_edu = [], False
    for ln in text.splitlines():
        if ANY_HEADER.match(ln):
            in_edu = bool(EDU_HEADERS.match(ln))
        elif in_edu and YEAR.search(ln):
            ln = YEAR.sub("[YEAR]", ln)
            res.redactions.append("graduation_year")
        out.append(ln)
    text = "\n".join(out)

    # 6. Remaining bare zip codes (after dates/years handled).
    text = _sub(ZIP, "[ZIP]", text, "zip", res)

    # 7. Gendered pronouns -> neutral; affinity / religion / ethnicity words -> neutral token.
    for pat, rep in PRONOUNS.items():
        text, n = re.subn(pat, rep, text, flags=re.I)
        res.redactions += ["pronoun"] * n
    text, n = AFFINITY.subn("[AFFILIATION]", text)
    res.redactions += ["affinity"] * n

    res.text = text
    return res
