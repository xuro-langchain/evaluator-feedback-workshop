import re

CHECK = {"pattern": r"\{\{|\}\}|\[(?:TODO|PLACEHOLDER)\]", "negate": True}


def perform_eval(run, example=None):
    text = ((run.get("outputs") or {}).get("messages") or [{}])[-1]["content"][0]["text"]
    found = re.compile(CHECK["pattern"]).search(text) is not None
    return {"pattern_match": 1 if found != CHECK["negate"] else 0}
