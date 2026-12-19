from datetime import date

from app.services.bias import four_fifths
from app.services.chunking import chunk_resume
from app.services.credentials import Cred
from app.services.knockouts import check_knockouts
from app.services.scoring import fuse, normalise_semantic
from app.services.search import shortlist_k
from app.services.verification import npi_check_digit_valid, verification_score, verify
from scripts.generate_synthetic import npi_with_check


def test_shortlist_k_is_clamped():
    assert shortlist_k(1) == 20 and shortlist_k(3) == 30 and shortlist_k(10) == 50


def test_npi_check_digit():
    assert npi_check_digit_valid("1234567893")      # CMS documentation example
    assert not npi_check_digit_valid("1234567890")
    assert npi_check_digit_valid(npi_with_check("123456789"))


def test_knockouts():
    creds = [Cred("license", "RN", "NLC"), Cred("clearance", "Top Secret")]
    assert check_knockouts([{"type": "license", "value": "RN", "state": "MD"},
                            {"type": "clearance", "value": "Secret"}], creds, 5) == (True, [])
    ok, reasons = check_knockouts([{"type": "cert", "value": "ACLS"}, {"type": "min_years", "value": 8}], creds, 5)
    assert not ok and len(reasons) == 2


def test_verification_badges():
    text = "SUMMARY\nNurse with 15+ years experience.\n\nEXPERIENCE\nRN | A | Jan 2020 - Present\n- x\n"
    today = date(2026, 12, 1)
    chunks = chunk_resume(text, today=today)
    creds = [Cred("license", "RN", "MD", date(2025, 1, 1)), Cred("cert", "ACLS", None, date(2028, 1, 1))]
    b = {x["check"] + ":" + x["status"] for x in verify(creds, chunks, {"name": None}, text, today=today)}
    assert "license_expiry:failed" in b and "license_expiry:verified" in b
    assert "claimed_years:warning" in b


def test_info_badges_do_not_affect_score():
    assert verification_score([{"status": "verified"}, {"status": "info"}]) == 1.0
    assert verification_score([]) == 0.5


def test_fusion_bounds():
    assert normalise_semantic(0.2) == 0 and normalise_semantic(0.95) == 1
    assert fuse(100, 0.95, 1.0) == 1.0 and fuse(0, 0.2, 0.0) == 0.0


def test_four_fifths_flags_adverse_impact():
    rows = [{"gender": "female", "selected": i < 2} for i in range(10)] + \
           [{"gender": "male", "selected": i < 5} for i in range(10)]
    r = four_fifths(rows, "gender")
    assert r["groups"]["female"]["impact_ratio"] == 0.4 and r["groups"]["female"]["flag"]
    assert not r["groups"]["male"]["flag"]


def test_small_differences_are_flagged_but_not_significant():
    rows = [{"gender": "female", "selected": i < 13} for i in range(43)] + \
           [{"gender": "male", "selected": i < 10} for i in range(45)]
    g = four_fifths(rows, "gender")["groups"]["male"]
    assert g["flag"] and not g["significant"] and g["p_value"] > 0.05


def test_knockouts_case_insensitive():
    from app.services.credentials import Cred
    from app.services.knockouts import check_knockouts
    creds = [Cred("license", "RN", "MD"), Cred("clearance", "Secret")]
    ok, _ = check_knockouts([{"type": "license", "value": "rn", "state": "md"},
                             {"type": "clearance", "value": "secret"}], creds, 5)
    assert ok
    ok, reasons = check_knockouts([{"type": "clearance", "value": "top secret"}], creds, 5)
    assert not ok and reasons[0] == "Needs top secret clearance or higher; resume shows Secret"


def test_md_state_not_read_as_physician_license():
    from app.services.credentials import extract_credentials
    creds = extract_credentials("- RN License, MD, multistate compact, expires 08/2027")
    assert [(c.kind, c.name) for c in creds] == [("license", "RN")]


def test_expired_cert_fails_knockout():
    from datetime import date
    from app.services.credentials import Cred
    from app.services.knockouts import check_knockouts
    creds = [Cred("cert", "ACLS", None, date(2026, 5, 1))]
    ok, reasons = check_knockouts([{"type": "cert", "value": "ACLS"}], creds, 5, today=date(2026, 12, 20))
    assert not ok and "expired" in reasons[0]
    ok, _ = check_knockouts([{"type": "cert", "value": "ACLS"}], creds, 5, today=date(2026, 1, 1))
    assert ok


def test_gemini_missing_key_falls_back(monkeypatch):
    from app.config import get_settings
    from app.services import llm_rerank
    monkeypatch.setattr(get_settings(), "gemini_api_key", "")
    out = llm_rerank.assess_one({"title": "t", "description": "d", "requirements": [{"text": "x", "kind": "must"}]},
                                {"code": "C-1", "evidence": [], "badges": [], "total_years": 1})
    assert out["scored_by"] == "fallback"


def test_aprn_np_md_state():
    from app.services.credentials import extract_credentials
    creds = extract_credentials("APRN-NP License, MD, License # [LICENSE-NO], expires 06/2028")
    assert [(c.name, c.state) for c in creds] == [("APRN-NP", "MD")]


def test_rubric_score_formula():
    from app.services.llm_rerank import rubric_score
    job = {"requirements": [{"text": "A", "kind": "must"}, {"text": "B", "kind": "must"}, {"text": "C", "kind": "nice"}]}
    top = {"requirements": [{"requirement": "A", "level": 3}, {"requirement": "B", "level": 3},
                            {"requirement": "C", "level": 3}], "depth": 4}
    assert rubric_score(job, top) == 100
    mid = {"requirements": [{"requirement": "a", "level": 2}, {"requirement": "B", "level": 1}], "depth": 2}
    assert rubric_score(job, mid) == 45   # 70*0.5 + 10*0 (C missing = 0) + 20*0.5


def test_rubric_score_handles_echoed_tags():
    from app.services.llm_rerank import rubric_score
    job = {"requirements": [{"text": "ICU nursing", "kind": "must"}, {"text": "Epic", "kind": "nice"}]}
    a = {"requirements": [{"requirement": "[MUST] ICU nursing", "level": 3},
                          {"requirement": "[NICE] Epic", "level": 3}], "depth": 4}
    assert rubric_score(job, a) == 100
