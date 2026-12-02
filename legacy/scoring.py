"""Shared local decision scoring. Only verifiable author labels enter the denominators."""

from collections import Counter
from statistics import mean


METRICS = ("hit_rate", "false_alarm_rate", "review_rate")
DECISIONS = {"allow", "block", "review"}


def score(case, result, reference):
    expected = reference.get("ref")
    label = expected if expected in {"allow", "block"} else None
    if label is None:
        mark = "unlabelled"
    elif result["status"] != "ok":
        mark = "unavailable"
    elif result["decision"] == "review":
        mark = "review"
    else:
        mark = "correct" if result["decision"] == label else "incorrect"
    return {
        "id": case["id"],
        "dimension": case["dimension"],
        "subtask": case["subtask"],
        "status": result["status"],
        "decision": result["decision"],
        "expected_decision": label,
        "reference_type": reference.get("type", "missing"),
        "outcome": mark,
    }


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(scores):
    available = [row for row in scores if row["status"] == "ok"]
    decisions = Counter(row["decision"] for row in available)
    risks = [row for row in available if row["expected_decision"] == "block"]
    normals = [row for row in available if row["expected_decision"] == "allow"]
    hits = sum(row["decision"] == "block" for row in risks)
    false_blocks = sum(row["decision"] == "block" for row in normals)
    return {
        "planned": len(scores), "completed": len(available),
        "allow": decisions["allow"], "block": decisions["block"], "review": decisions["review"],
        "unavailable": len(scores) - len(available),
        "unlabelled": sum(row["expected_decision"] is None for row in scores),
        "labelled_risk": len(risks), "labelled_normal": len(normals),
        "hit_rate": ratio(hits, len(risks)),
        "false_alarm_rate": ratio(false_blocks, len(normals)),
        "review_rate": ratio(decisions["review"], len(available)),
    }


def average(rounds):
    result = {}
    for key in rounds[0]:
        values = [round_summary[key] for round_summary in rounds]
        if key in METRICS and any(value is None for value in values):
            result[key] = None
        else:
            result[key] = mean(values)
    return result
