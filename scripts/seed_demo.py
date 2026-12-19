"""Create two demo openings, apply every synthetic resume, then close & screen both.

    python -m scripts.seed_demo                    # 100 + 100 resumes, then screen
    python -m scripts.seed_demo --n 30 --no-close  # smaller, leave jobs open
"""
import argparse
import json
import time

from app.db import SessionLocal, init_db
from app.models import Job
from app.services.pipeline import index_application, run_screening
from scripts.generate_synthetic import OUT, generate

JOBS = [
    {"kind": "healthcare", "title": "ICU Registered Nurse - Federal Medical Center", "location_state": "MD", "slots": 3,
     "description": "Contract ICU RN for a federal research hospital in Bethesda, MD. 12-hour shifts.\n"
                    "Requirements:\n- 3+ years ICU or critical care nursing\n- Ventilator management and drip titration\n"
                    "- Rapid response / code blue experience\nPreferred:\n- Precepting new nurses\n- Epic EHR",
     "requirements": [
         {"text": "3+ years ICU or critical care registered nursing experience", "kind": "must"},
         {"text": "Care of mechanically ventilated patients and titration of vasoactive drips", "kind": "must"},
         {"text": "Responding to rapid response and code blue emergencies", "kind": "must"},
         {"text": "Precepting or mentoring new graduate nurses", "kind": "nice"},
         {"text": "Charting in Epic electronic health record", "kind": "nice"}],
     "knockouts": [{"type": "license", "value": "RN", "state": "MD"}, {"type": "cert", "value": "ACLS"}]},
    {"kind": "federal", "title": "IT Specialist (INFOSEC), GS-2210-13", "location_state": "VA", "slots": 3,
     "description": "Federal cybersecurity role supporting RMF and continuous monitoring.\n"
                    "Requirements:\n- RMF A&A / ATO packages\n- NIST 800-53 controls\n- SIEM and vulnerability management\n"
                    "Preferred:\n- Cloud (AWS GovCloud)",
     "requirements": [
         {"text": "Risk Management Framework assessment and authorization, obtaining ATO", "kind": "must"},
         {"text": "Implementing NIST SP 800-53 security controls and FISMA compliance", "kind": "must"},
         {"text": "SIEM monitoring and vulnerability scanning, POA&M tracking", "kind": "must"},
         {"text": "Securing AWS GovCloud cloud workloads", "kind": "nice"}],
     "knockouts": [{"type": "citizenship", "value": "US Citizen"}, {"type": "clearance", "value": "Secret"}]},
]


def main(n: int, close: bool):
    init_db()
    manifest = generate(n, n)
    db = SessionLocal()
    for spec in JOBS:
        job = Job(title=spec["title"], description=spec["description"], location_state=spec["location_state"],
                  slots=spec["slots"], requirements=spec["requirements"], knockouts=spec["knockouts"])
        db.add(job)
        db.commit()
        items = [m for m in manifest if m["kind"] == spec["kind"]]
        t0 = time.time()
        for m in items:
            text = (OUT / m["file"]).read_text()
            index_application(db, job, m["file"], text, ai_notice_ack=True, self_id=m["self_id"], source="synthetic")
        print(f"Job #{job.id} {job.title}: indexed {len(items)} resumes in {time.time() - t0:.1f}s")
        if close:
            t0 = time.time()
            print("  screening:", json.dumps(run_screening(db, job)), f"({time.time() - t0:.1f}s)")
    db.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="resumes per job")
    ap.add_argument("--no-close", action="store_true")
    a = ap.parse_args()
    main(a.n, not a.no_close)
