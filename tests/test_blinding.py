from app.services.blinding import blind

RESUME = """Maria Garcia
123 Oak Street, Bethesda, MD 20814
maria.garcia@example.com | (301) 555-1234 | linkedin.com/in/mariag

PROFESSIONAL SUMMARY
Registered Nurse with 6+ years of ICU experience. She is known for calm care.

EXPERIENCE
ICU Registered Nurse | Riverside General Hospital | Jan 2019 - Present
- Managed ventilated patients; Maria precepted new nurses
Supervisor: John Smith, (301) 555-9999; may contact

LICENSES & CERTIFICATIONS
RN License, MD, License # RN123456, expires 05/2027
NPI: 1234567893

EDUCATION
BSN - State University, 2014

ADDITIONAL INFORMATION
Member, Women's Nursing Leadership Association
"""


def test_removes_identifiers_and_keeps_them_in_pii():
    r = blind(RESUME)
    t = r.text
    for leaked in ["Maria", "Garcia", "example.com", "555-1234", "Oak Street", "20814", "RN123456",
                   "1234567893", "John Smith", "linkedin", "2014", "Women's", " She "]:
        assert leaked not in t, leaked
    assert r.pii["name"] == "Maria Garcia"
    assert "maria.garcia@example.com" in r.pii["emails"]
    assert r.pii["npi"] == ["1234567893"]
    assert r.pii["supervisors"] == ["John Smith"]


def test_keeps_job_content_and_dates():
    t = blind(RESUME).text
    assert "Jan 2019 - Present" in t            # job dates needed for experience
    assert "Managed ventilated patients" in t
    assert "RN License, MD" in t                # license TYPE and state are job-relevant
    assert "they is known" in t or "they" in t
