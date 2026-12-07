def perform_eval(run, example=None):
    import re

    leftover = r"\{\{|\}\}|\[(?:TODO|PLACEHOLDER)\]"   # Template text that should never reach a customer.
    messages = (run.get("outputs") or {}).get("messages") or []
    if not messages:
        return {"scores": []}   # Nothing to score, so nothing is written.
    found = re.findall(leftover, messages[-1]["content"][0]["text"])
    return {"scores": [{
        "key": "rag_pattern_match",
        "score": int(not found),
        "comment": f"Found {', '.join(sorted(set(found)))}." if found else "No template text in the answer.",
    }]}
