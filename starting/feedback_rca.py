import json

import anthropic

LABEL_SCORE = {"SUPPORTED": 1.0, "PLAUSIBLE": 0.5, "UNEXPLAINED": 0.0}
RUBRIC = """You diagnose why a user marked an answer from a RAG assistant as a failure.

Choose exactly one label:
SUPPORTED: the record shows the failure, for example no retrieved passage while the answer still states a fact.
PLAUSIBLE: the record suggests a cause, but a link is missing.
UNEXPLAINED: the record does not explain the user's feedback.

Record:
%s

Output format: reply with only one JSON object, no other text, in the form
{"reasoning": "<one or two sentences>", "label": "SUPPORTED|PLAUSIBLE|UNEXPLAINED"}"""


def perform_eval(run, example=None):
    record = run.get("inputs") or {}
    if (record.get("user_feedback") or {}).get("label") == "pass":
        return {"score": None, "comment": "SKIP (not judged): positive feedback."}
    try:
        client = anthropic.Anthropic(api_key="added-by-langsmith")   # LangSmith adds the workspace secret ANTHROPIC_API_KEY.
        response = client.messages.create(model="claude-sonnet-5-5", max_tokens=1000,
                                          messages=[{"role": "user", "content": RUBRIC % json.dumps(record)}])
        text = response.content[0].text
        verdict = json.loads(text[text.find("{"):text.rfind("}") + 1])
    except Exception as e:
        return {"score": None, "comment": f"ERROR (not judged): {e}"[:1500]}
    label = verdict.get("label")
    return {"score": LABEL_SCORE.get(label), "comment": f"[{label}] {verdict.get('reasoning', '')}"}
