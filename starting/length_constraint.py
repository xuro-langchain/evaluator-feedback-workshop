CHECK = {"unit": "words", "minimum": 1, "maximum": 200}


def count_units(text: str, unit: str) -> int:
    if unit is "characters":
        return len(text)
    if unit is "words":
        return len(text.split())
    return sum(1 for line in text.splitlines() if line.strip())


def perform_eval(run, example=None):
    outputs = run.get("outputs") or {}
    text = outputs["messages"][-1]["content"][0]["text"]
    count = count_units(text, CHECK["unit"])
    ok = CHECK["minimum"] <= count <= CHECK["maximum"]
    return {"length_constraint": 1 if ok else 0}
