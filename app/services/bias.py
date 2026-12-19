"""Adverse-impact analysis (UGESP four-fifths rule), as used by EEOC/OFCCP and NYC LL144 audits.

selection rate(group) = selected / applicants in group
impact ratio(group)   = rate(group) / highest group rate   -> flag if < 0.80
Uses ONLY voluntary self-ID data, which the scoring pipeline never reads.

The 4/5 rule alone raises false alarms on small groups, so each group is also compared to the
highest-rate group with a two-proportion z-test. `flag` = ratio < 0.8; `significant` = p < 0.05.
A flag that is not significant means "watch it", not "proven adverse impact".
"""
import math
from collections import defaultdict

ATTRIBUTES = ["gender", "race_ethnicity", "age_band", "veteran", "disability"]
MIN_GROUP = 5


def two_proportion_p(s1: int, n1: int, s2: int, n2: int) -> float | None:
    if not n1 or not n2:
        return None
    p = (s1 + s2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = abs(s1 / n1 - s2 / n2) / se
    return round(math.erfc(z / math.sqrt(2)), 4)


def four_fifths(rows: list[dict], attribute: str) -> dict:
    """rows: [{attribute_value..., "selected": bool}]"""
    counts = defaultdict(lambda: [0, 0])
    for r in rows:
        g = r.get(attribute) or "not_disclosed"
        counts[g][0] += 1
        counts[g][1] += int(bool(r["selected"]))
    groups = {g: {"applicants": n, "selected": s, "rate": round(s / n, 3) if n else 0.0} for g, (n, s) in counts.items()}
    eligible = [v["rate"] for g, v in groups.items() if g != "not_disclosed" and v["applicants"] >= MIN_GROUP]
    top = max(eligible, default=0)
    top_g = next((g for g, v in groups.items() if g != "not_disclosed" and v["applicants"] >= MIN_GROUP
                  and v["rate"] == top), None)
    for g, v in groups.items():
        ref = groups.get(top_g) if top_g else None
        v["p_value"] = two_proportion_p(v["selected"], v["applicants"], ref["selected"], ref["applicants"]) \
            if ref and g != top_g else None
        v["impact_ratio"] = round(v["rate"] / top, 3) if top else None
        v["small_sample"] = v["applicants"] < MIN_GROUP
        v["flag"] = bool(top and g != "not_disclosed" and not v["small_sample"] and v["rate"] / top < 0.8)
        v["significant"] = bool(v["flag"] and v["p_value"] is not None and v["p_value"] < 0.05)
    return {"attribute": attribute, "groups": groups, "any_flag": any(v["flag"] for v in groups.values()),
            "any_significant": any(v["significant"] for v in groups.values())}
