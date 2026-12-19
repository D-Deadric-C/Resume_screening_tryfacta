"""Generate synthetic resumes (healthcare + federal) with a manifest of voluntary self-ID data.

All people, phone numbers, emails and license numbers are FICTIONAL. Employers are generic or
fictional. Quality varies on purpose (strong/medium/weak, expired licenses, inflated claims,
overlapping jobs) so ranking and verification have something to find. Demographics are assigned
INDEPENDENTLY of quality, so a fair system should show no adverse impact.

    python -m scripts.generate_synthetic --healthcare 100 --federal 100
"""
import argparse
import json
import random
from datetime import date
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "sample_data" / "generated"

FIRST = {"female": ["Maria", "Aisha", "Emily", "Priya", "Keisha", "Mei", "Fatima", "Sarah", "Ana", "Grace", "Nia", "Olivia"],
         "male": ["James", "Carlos", "Wei", "Darnell", "Raj", "Michael", "Omar", "David", "Luis", "Kwame", "Ethan", "Hiro"],
         "nonbinary": ["Alex", "Jordan", "Riley", "Sam"]}
LAST = ["Johnson", "Garcia", "Nguyen", "Patel", "Williams", "Kim", "Okafor", "Rodriguez", "Chen", "Brown", "Haddad",
        "Silva", "Thompson", "Sato", "Mensah", "Lopez", "Cohen", "Murphy", "Ali", "Reyes"]
STATES = ["MD", "VA", "DC", "PA", "TX", "CA", "NY", "FL", "OH", "GA"]
CITIES = {"MD": "Bethesda", "VA": "Arlington", "DC": "Washington", "PA": "Philadelphia", "TX": "Houston",
          "CA": "San Diego", "NY": "Albany", "FL": "Tampa", "OH": "Columbus", "GA": "Atlanta"}
HOSPITALS = ["Riverside General Hospital", "Northfield Medical Center", "Bayview Regional Health", "St. Elm Community Hospital",
             "Lakeshore University Medical Center", "Federal Medical Clinic (contract)", "Summit Valley Hospital"]
AGENCIES = ["Department of Veterans Affairs", "Department of Health and Human Services", "Department of the Interior",
            "General Services Administration", "Department of Labor", "Social Security Administration"]
CONTRACTORS = ["Apex Federal Solutions", "BlueRidge IT Services", "Meridian Gov Consulting", "Keystone Data Systems"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

RN_UNITS = {
    "ICU": ["Managed care for 2-3 critically ill ventilated patients per shift",
            "Titrated vasoactive and sedation drips per protocol",
            "Monitored hemodynamics including arterial lines and central lines",
            "Responded to rapid response and code blue events as primary nurse",
            "Precepted new graduate nurses in critical care orientation"],
    "Emergency": ["Triaged up to 40 patients per shift using ESI",
                  "Stabilized trauma and stroke patients alongside the ED physician team",
                  "Administered IV medications and blood products",
                  "Coordinated transfers to ICU and cath lab"],
    "Med-Surg": ["Provided care for 5-6 post-operative patients per shift",
                 "Performed wound care, IV starts and medication administration",
                 "Educated patients and families on discharge plans"],
    "Pediatrics": ["Cared for pediatric patients aged 0-17 with respiratory illness",
                   "Calculated weight-based medication dosing",
                   "Partnered with families on care plans"],
}
EHR = ["Epic", "Cerner", "Meditech"]
FED_ROLES = {
    "IT Specialist (INFOSEC)": ["Administered FISMA compliance and continuous monitoring for 40+ systems",
                                "Led RMF Assessment & Authorization packages to obtain ATO",
                                "Configured and tuned Splunk SIEM alerts; reduced false positives 30%",
                                "Managed vulnerability scanning with Tenable Nessus and tracked POA&Ms",
                                "Implemented NIST SP 800-53 controls across AWS GovCloud workloads"],
    "IT Specialist (SYSADMIN)": ["Administered 200+ Windows and Linux servers in a hybrid environment",
                                 "Automated patching with Ansible and PowerShell",
                                 "Maintained Active Directory, Group Policy and VMware vSphere",
                                 "Supported migration of on-prem workloads to AWS GovCloud"],
    "Program Analyst": ["Analyzed program performance data and briefed senior leadership",
                        "Prepared budget justifications and tracked obligations",
                        "Built Power BI dashboards for program metrics"],
    "Help Desk Technician": ["Resolved Tier 1 tickets for 1,500 users in ServiceNow",
                             "Imaged laptops and managed user accounts"],
}


def npi_with_check(base9: str) -> str:
    digits = [int(d) for d in "80840" + base9]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:
            d *= 2
            d -= 9 if d > 9 else 0
        total += d
    return base9 + str((10 - total % 10) % 10)


def person(rng):
    gender = rng.choices(["female", "male", "nonbinary"], [0.48, 0.48, 0.04])[0]
    first, last = rng.choice(FIRST[gender]), rng.choice(LAST)
    state = rng.choice(STATES)
    self_id = {"gender": gender if rng.random() > 0.1 else None,
               "race_ethnicity": rng.choice(["asian", "black", "hispanic", "white", "two_or_more", None]),
               "age_band": rng.choice(["under_40", "under_40", "40_plus"]),
               "veteran": rng.choice(["yes", "no", "no", "no"]), "disability": rng.choice(["yes", "no", "no", "no", None])}
    contact = (f"{first} {last}\n{rng.randint(10, 9999)} {rng.choice(['Oak', 'Maple', 'Cedar', 'Pine'])} Street, "
               f"{CITIES[state]}, {state} {rng.randint(10000, 99999)}\n"
               f"{first.lower()}.{last.lower()}{rng.randint(1, 99)}@example.com | ({rng.randint(200, 989)}) 555-{rng.randint(1000, 9999)}\n")
    return first, last, state, self_id, contact


def jobs_timeline(rng, n_jobs, end_year=2026, allow_overlap=False):
    spans, end = [], (end_year, rng.randint(1, 12), True)
    for _ in range(n_jobs):
        length = rng.randint(14, 60)
        e_y, e_m, present = end
        s_total = e_y * 12 + e_m - length
        start = (s_total // 12, s_total % 12 + 1)
        spans.append((start, (e_y, e_m), present))
        gap = rng.choice([1, 1, 2, 3, 18]) if not allow_overlap else -6
        nxt = s_total - gap
        end = (nxt // 12, nxt % 12 + 1, False)
    return spans


def fmt(ym, present=False):
    return "Present" if present else f"{MONTHS[ym[1] - 1]} {ym[0]}"


def healthcare_resume(rng, quality):
    first, last, state, self_id, contact = person(rng)
    unit = rng.choice(list(RN_UNITS)) if quality != "strong" else rng.choice(["ICU", "ICU", "Emergency"])
    n_jobs = {"strong": rng.randint(2, 4), "medium": rng.randint(1, 3), "weak": 1}[quality]
    spans = jobs_timeline(rng, n_jobs, allow_overlap=(rng.random() < 0.08))
    years = sum((e[0] - s[0]) + (e[1] - s[1]) / 12 for s, e, _ in spans)
    claim = int(years) + (rng.choice([5, 6]) if rng.random() < 0.1 else 0)
    pronoun = {"female": "She", "male": "He", "nonbinary": "They"}[self_id["gender"] or "nonbinary"]
    is_np = quality == "strong" and rng.random() < 0.3
    title = "Nurse Practitioner" if is_np else "Registered Nurse"
    lines = [contact, "PROFESSIONAL SUMMARY",
             f"{title} with {claim}+ years of {unit.lower()} experience. {pronoun} is known for calm, "
             f"evidence-based care and strong teamwork.", "", "EXPERIENCE"]
    for i, (s, e, present) in enumerate(spans):
        u = unit if i == 0 or rng.random() < 0.7 else rng.choice(list(RN_UNITS))
        lines.append(f"{u} {title} | {rng.choice(HOSPITALS)} | {CITIES[state]}, {state} | {fmt(s)} - {fmt(e, present)}")
        bullets = rng.sample(RN_UNITS[u], k=min(len(RN_UNITS[u]), {"strong": 4, "medium": 3, "weak": 2}[quality]))
        if rng.random() < 0.6:
            bullets.append(f"Documented care in {rng.choice(EHR)} EHR")
        lines += [f"- {b}" for b in bullets] + [""]
    exp_year = rng.choice([2027, 2027, 2028]) if rng.random() > 0.12 else 2025
    lic_state = state if rng.random() > 0.3 else "MD"
    compact = " (multistate compact)" if rng.random() < 0.35 else ""
    lines += ["LICENSES & CERTIFICATIONS",
              f"RN License, {lic_state}{compact}, License # RN{rng.randint(100000, 999999)}, expires {rng.randint(1, 12):02d}/{exp_year}"]
    if is_np:
        lines.append(f"APRN-NP License, {lic_state}, License # NP{rng.randint(10000, 99999)}, expires 06/2028")
        lines.append(f"NPI: {npi_with_check(str(rng.randint(100000000, 199999999)))}")
    lines.append(f"BLS, American Heart Association, expires {rng.randint(1, 12):02d}/{rng.choice([2027, 2028])}")
    if quality != "weak" or rng.random() < 0.3:
        lines.append(f"ACLS, American Heart Association, expires {rng.randint(1, 12):02d}/{rng.choice([2026, 2027, 2028])}")
    if unit == "ICU" and quality == "strong" and rng.random() < 0.5:
        lines.append("CCRN, AACN, expires 09/2028")
    if unit == "Pediatrics":
        lines.append("PALS, American Heart Association, expires 03/2028")
    grad = spans[-1][0][0] - rng.randint(0, 2)
    lines += ["", "EDUCATION", f"{'MSN, Family Nurse Practitioner' if is_np else rng.choice(['BSN', 'ADN'])} - "
              f"{rng.choice(['State University', 'Community College of Nursing', 'University School of Nursing'])}, {grad}",
              "", "SKILLS", ", ".join(rng.sample(["Patient assessment", "IV therapy", "Telemetry", "Ventilator management",
                                                    "Wound care", "Patient education", rng.choice(EHR) + " EHR",
                                                    "Infection control", "Care coordination"], 5))]
    if rng.random() < 0.15:
        lines += ["", "ADDITIONAL INFORMATION", "Member, Women's Nursing Leadership Association"]
    return f"{first} {last}", "\n".join(lines), self_id


def federal_resume(rng, quality):
    first, last, state, self_id, contact = person(rng)
    role = rng.choice(["IT Specialist (INFOSEC)", "IT Specialist (INFOSEC)", "IT Specialist (SYSADMIN)"]) \
        if quality == "strong" else rng.choice(list(FED_ROLES))
    n_jobs = {"strong": rng.randint(3, 4), "medium": rng.randint(2, 3), "weak": rng.randint(1, 2)}[quality]
    spans = jobs_timeline(rng, n_jobs)
    lines = [contact, "Citizenship: U.S. Citizen" if rng.random() > 0.08 else "Work authorization: Permanent Resident",
             "Security Clearance: " + rng.choice(["Top Secret", "Secret", "Secret", "Public Trust"]) + " clearance (active)"
             if quality != "weak" or rng.random() < 0.4 else "Security Clearance: none",
             "Veterans' Preference: " + ("5-point" if self_id["veteran"] == "yes" else "N/A"), "",
             "SUMMARY", f"Federal IT professional with {sum(e[0] - s[0] for s, e, _ in spans)}+ years supporting mission systems.",
             "", "WORK EXPERIENCE"]
    for i, (s, e, present) in enumerate(spans):
        r = role if i < 2 else rng.choice(list(FED_ROLES))
        grade = {"strong": rng.choice(["GS-13", "GS-12"]), "medium": rng.choice(["GS-11", "GS-12"]), "weak": "GS-9"}[quality]
        employer = rng.choice(AGENCIES) if rng.random() < 0.6 else rng.choice(CONTRACTORS) + " (federal contractor)"
        lines += [f"{r}, {grade} | {employer} | {fmt(s)} - {fmt(e, present)}",
                  f"Hours per week: 40 | Salary: ${rng.randint(70, 150)},000 per year",
                  f"Supervisor: {rng.choice(FIRST['female'] + FIRST['male'])} {rng.choice(LAST)}, ({rng.randint(200, 989)}) 555-{rng.randint(1000, 9999)}; may contact",
                  "Duties and accomplishments:"]
        bullets = rng.sample(FED_ROLES[r], k=min(len(FED_ROLES[r]), {"strong": 4, "medium": 3, "weak": 2}[quality]))
        lines += [f"- {b}" for b in bullets] + [""]
    certs = []
    if quality == "strong":
        certs += ["CISSP, ISC2, expires 11/2028", "CompTIA Security+ CE, expires 04/2027"]
    elif quality == "medium":
        certs += [rng.choice(["CompTIA Security+ CE, expires 08/2027", "ITIL v4 Foundation", "PMP, PMI, expires 02/2028"])]
    lines += ["CERTIFICATIONS"] + certs + ["", "EDUCATION",
              f"{rng.choice(['B.S. Computer Science', 'B.S. Information Systems', 'M.S. Cybersecurity', 'A.A.S. Network Administration'])}"
              f" - {rng.choice(['State University', 'Tech Institute', 'University of the District'])}, {spans[-1][0][0] - 1}"]
    return f"{first} {last}", "\n".join(lines), self_id


def generate(n_health: int, n_fed: int, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    manifest = []
    for kind, n, fn in (("healthcare", n_health, healthcare_resume), ("federal", n_fed, federal_resume)):
        d = OUT / kind
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            quality = rng.choices(["strong", "medium", "weak"], [0.25, 0.45, 0.30])[0]
            name, text, self_id = fn(rng, quality)
            path = d / f"{kind}_{i + 1:03d}.txt"
            path.write_text(text)
            manifest.append({"file": str(path.relative_to(OUT)), "kind": kind, "quality": quality,
                             "name": name, "self_id": self_id})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    # Fictional OIG-exclusion demo file in the real LEIE CSV column layout: lists ONE generated healthcare person.
    hc = [m for m in manifest if m["kind"] == "healthcare"]
    if hc:
        f, l = hc[len(hc) // 2]["name"].split(" ", 1)
        leie = OUT.parent / "leie_demo.csv"
        leie.write_text("LASTNAME,FIRSTNAME,MIDNAME,BUSNAME,GENERAL,SPECIALTY,UPIN,NPI,DOB,ADDRESS,CITY,STATE,ZIP,EXCLTYPE,EXCLDATE\n"
                        f"{l.upper()},{f.upper()},,,NURSING PROFESSION,REGISTERED NURSE,,0000000000,,,DEMO CITY,MD,00000,1128a1,20240115\n")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--healthcare", type=int, default=100)
    ap.add_argument("--federal", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    m = generate(a.healthcare, a.federal, a.seed)
    print(f"Wrote {len(m)} resumes to {OUT}")
