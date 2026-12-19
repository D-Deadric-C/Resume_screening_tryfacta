from datetime import date

from app.services.chunking import chunk_resume, recursive_split, split_sections, total_experience_years
from app.services.credentials import extract_credentials

TEXT = """[CANDIDATE]
SUMMARY
ICU nurse.

EXPERIENCE
ICU Registered Nurse | Riverside General | Jan 2019 - Present
- Managed ventilated patients
- Titrated drips
ER Nurse | Bayview | Mar 2016 - Dec 2018
- Triaged patients

LICENSES & CERTIFICATIONS
RN License, MD (multistate compact), License # [LICENSE-NO], expires 05/2027
ACLS, AHA, expires 01/2025
Secret clearance (active)
Citizenship: U.S. Citizen

EDUCATION
BSN - State University, [YEAR]
"""
TODAY = date(2026, 12, 1)


def test_sections_detected():
    assert [s for s, _ in split_sections(TEXT)] == ["summary", "experience", "certifications", "education"]


def test_one_chunk_per_job_with_context_header():
    chunks = chunk_resume(TEXT, today=TODAY)
    exp = [c for c in chunks if c.section == "experience" and c.granularity == "unit"]
    assert len(exp) == 2
    assert exp[0].role_title == "ICU Registered Nurse"
    assert "Role: ICU Registered Nurse" in exp[0].header and "Years: 7.9" in exp[0].header
    assert exp[0].embed_text.startswith("[Section: Experience")


def test_total_years_union():
    assert total_experience_years(chunk_resume(TEXT, today=TODAY)) == 10.7   # 95 + 33 months


def test_recursive_fallback_splits_long_text():
    long = "\n".join(f"- bullet number {i} " + "word " * 30 for i in range(40))
    parts = recursive_split(long, 100)
    assert len(parts) > 1 and all(len(p.split()) * 1.3 <= 101 for p in parts)


def test_credentials_extracted():
    creds = {(c.kind, c.name): c for c in extract_credentials(TEXT)}
    assert creds[("license", "RN")].state == "NLC"
    assert creds[("license", "RN")].expires == date(2027, 5, 1)
    assert ("cert", "ACLS") in creds
    assert ("clearance", "Secret") in creds
    assert ("citizenship", "US Citizen") in creds


def test_bullet_subchunks_keep_parent_header():
    chunks = chunk_resume(TEXT, today=TODAY)
    bullets = [c for c in chunks if c.granularity == "bullet" and c.section == "experience"]
    assert any(b.text == "Managed ventilated patients" for b in bullets)
    b = next(b for b in bullets if b.text == "Managed ventilated patients")
    parent = chunks[b.parent_index]
    assert parent.granularity == "unit" and b.header == parent.header and b.text in parent.text
