def perform_eval(run, example=None):
    minimum, maximum = 1, 200   # words
    messages = (run.get("outputs") or {}).get("messages") or []
    if not messages:
        return {"scores": []}   # Nothing to score, so nothing is written.
    words = len(messages[-1]["content"][0]["text"].split())
    return {"scores": [{
        "key": "rag_length_constraint",
        "score": int(minimum <= words <= maximum),
        "comment": f"{words} words. The range is {minimum} to {maximum}.",
    }]}
