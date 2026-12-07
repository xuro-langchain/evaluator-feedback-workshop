"""Set up the evaluator feedback workshop in a LangSmith workspace. Run it once before the notebook.

Run it in this folder:

    python setup.py            Make what is missing, and send conversations
    python setup.py --reset      Put the seven evaluators back as the workshop starts
    python setup.py --finished   Put them as the workshop ends
    python setup.py --remove     Remove the evaluators and the model configuration
    python setup.py --check      Say whether the workshop is ready to start. Changes nothing

It makes one agent, Workshops, seven evaluators on its Staging environment whose names start with `demo/`, and one
model configuration, `banking-rag-judge`. It changes nothing else in the workspace. The keys come from `.env`.
"""
import argparse
import os
import pathlib
import time

from langsmith import Client

import rag_assistant

HERE = pathlib.Path(__file__).parent
PREFIX = "demo/"
MODEL_CONFIGURATION = "banking-rag-judge"

# How a rule says which runs it scores. A rule with no filter also scores the steps inside each trace, and the thumb vote traces.
NOT_A_THUMB_VOTE = f'and(eq(is_root, true), neq(name, "{rag_assistant.THUMB_VOTE_TRACE}"))'
ANSWERED_CHATS = f'and(eq(is_root, true), eq(name, "{rag_assistant.CHAT}"), eq(status, "success"))'
THUMB_VOTES_ONLY = f'and(eq(is_root, true), eq(name, "{rag_assistant.THUMB_VOTE_TRACE}"))'
THUMBS_DOWN = f'and(eq(is_root, true), eq(name, "{rag_assistant.CHAT}"), eq(feedback_key, "user_feedback"), eq(feedback_score, 0))'
# A tree filter is a condition on the steps inside a trace: score the conversation only if its search step succeeded.
SEARCH_SUCCEEDED = f'and(eq(name, "{rag_assistant.SEARCH}"), eq(status, "success"))'

QUESTION = "input.messages[0].content[0].text"
FIRST_MESSAGE = "output.messages[0].content[0].text"
LAST_MESSAGE = "output.messages[-1].content[0].text"

def grade(name: str) -> dict:
    return {"type": "integer", "minimum": 1, "maximum": 5, "description": f"The {name} of the answer, from 1 (worst) to 5 (best)."}
REASON = ("Exactly two lines. Line 1 starts with 'Evidence: ' and gives the part of the answer that the score is based on. "
          "Line 2 starts with 'Boundary: ' and says why the score is not one higher or one lower.")

# Each judge as the workshop starts and as it ends: its two prompt messages, where its variables come from, the fields
# of its answer, and the filter of its rule.
JUDGES = {
    "fluency": {
        "system": "You are a fluency judge for an assistant's answers.\n"
                  "Score the grammar and readability of the answer's sentences, on an integer scale from 1 (unreadable) to 5 (fully fluent).\n"
                  "Score fluency only. Do not score whether the answer is correct, or how it is organised.\n\n"
                  "Rubric:\n5: every sentence is grammatical and reads easily.\n3: understandable, with several awkward or ungrammatical sentences.\n"
                  "1: most sentences are broken or hard to parse.",
        "human": "Score the fluency of this answer:\n\n<answer>\n{{response}}\n</answer>",
        "start": {"variables": {"response": FIRST_MESSAGE}, "filter": NOT_A_THUMB_VOTE},
        "end": {"variables": {"response": LAST_MESSAGE}, "key": "rag_fluency", "score": grade("fluency"), "comment": REASON},
    },
    "coherence": {
        "system": "You are a coherence judge for an assistant's answers.\n"
                  "Score how well the answer reads as one organised piece of writing, on an integer scale from 1 (incoherent) to 5 (fully coherent).\n"
                  "Score coherence only. Do not score grammar, or whether the answer is correct.\n\n"
                  "Rubric:\n5: each sentence follows from the one before.\n3: mostly connected, with one or two sentences that do not belong.\n"
                  "1: a heap of loosely related facts.",
        "human": "Score the coherence of this answer:\n\n<answer>\n{{response}}\n</answer>",
        "start": {"variables": {"response": FIRST_MESSAGE}, "filter": None},
        "end": {"variables": {"response": LAST_MESSAGE}, "key": "rag_coherence", "score": grade("coherence"), "comment": REASON},
    },
    "relevance": {
        "system": "You are a relevance judge for an assistant's answers.\n"
                  "Score whether the answer selects the important content from its source, on an integer scale from 1 to 5.\n"
                  "Score relevance only. Do not score grammar or organisation.\n\n"
                  "Rubric:\n5: the answer covers the points of the source that matter, with nothing extra.\n"
                  "3: it misses a main point, or adds content that is not in the source.\n1: it has little to do with the source.",
        "human": "Score the relevance of this answer to the source text:\n\n<source>\n{{source}}\n</source>\n\n<answer>\n{{response}}\n</answer>",
        "start": {"variables": {"source": QUESTION, "response": FIRST_MESSAGE}, "filter": None},
        "end": {"variables": {"source": "output.context", "response": LAST_MESSAGE}, "key": "rag_relevance", "score": grade("relevance"), "comment": REASON,
                "tree_filter": SEARCH_SUCCEEDED},
    },
    "interpretation_validity": {
        "system": "You are an interpretation validity judge for analytical answers.\n"
                  "Decide whether every conclusion in the answer follows from the supplied evidence, at the strength that the answer states.\n"
                  "Write 1 when every conclusion follows, 0 when at least one does not, or null when the answer draws no conclusion, for example a refusal.",
        "system_end": "You are an interpretation validity judge for analytical answers.\n"
                      "Decide whether every conclusion in the answer follows from the supplied evidence, at the strength that the answer states.\n"
                      "Answer valid when every conclusion follows, invalid when at least one does not, or not_applicable when the answer draws "
                      "no conclusion, for example a refusal.",
        "human": "Decide the interpretation validity of this answer.\n\n<query>\n{{query}}\n</query>\n\n<source>\n{{source}}\n</source>\n\n"
                 "<context>\n{{context}}\n</context>\n\n<answer>\n{{response}}\n</answer>",
        "start": {"variables": {"query": QUESTION, "source": QUESTION, "context": QUESTION, "response": FIRST_MESSAGE}, "filter": None,
                  "schema": {"type": "object", "title": "interpretation_validity", "description": "interpretation_validity judge, abstain as null",
                             "properties": {"evidence": {"type": "string"},
                                            "score": {"type": ["integer", "null"], "description": "1 or 0 as a number; null when an abstention condition applies"}},
                             "required": ["evidence", "score"], "additionalProperties": False}},
        "end": {"variables": {"query": QUESTION, "source": "output.context", "context": "output.context", "response": LAST_MESSAGE},
                "key": "rag_interpretation_validity", "tree_filter": SEARCH_SUCCEEDED,
                "score": {"type": "string", "enum": ["valid", "invalid", "not_applicable"], "description": "not_applicable when the answer draws no conclusion."},
                "comment": "Exactly two lines. Line 1 starts with 'Evidence: ' and names each conclusion that does not follow, or says that they all "
                           "follow. Line 2 starts with 'Boundary: ' and says what would change the label."},
    },
}

# The code evaluators: whether each needs a package, and the filter of its rule as the workshop starts and as it ends.
CODE = {
    "length_constraint": {"file": "length_constraint.py", "advanced": False, "filter": NOT_A_THUMB_VOTE, "filter_end": ANSWERED_CHATS},
    "pattern_match": {"file": "pattern_match.py", "advanced": False, "filter": NOT_A_THUMB_VOTE, "filter_end": ANSWERED_CHATS},
    "feedback_rca": {"file": "feedback_rca.py", "advanced": True, "filter": THUMB_VOTES_ONLY, "filter_end": THUMBS_DOWN},
}

# The thread judge that the workshop adds. It reads a whole conversation, and runs once the thread has gone quiet.
ASKED_TWICE = {
    "prompt": [["system", "You review a whole conversation between a bank's customer and an assistant. Decide whether the customer "
                          "had to repeat or rephrase a question because the assistant did not answer it the first time."],
               ["human", "<conversation>\n{{human_ai_pairs}}\n</conversation>"]],
    "variables": {"human_ai_pairs": "human_ai_pairs"},
    "schema": {"title": "asked_twice", "description": "The review of one conversation.", "type": "object",
               "properties": {"comment": {"type": "string", "description": "The question that was repeated, or one sentence that says none was."},
                              "rag_asked_twice": {"type": "boolean", "description": "true when the customer had to ask again."}},
               "required": ["comment", "rag_asked_twice"]},
}


def judge(name: str, finished: bool) -> dict:
    """One judge, as the workshop starts or as it ends: its prompt, variables, schema and filter."""
    spec = JUDGES[name]
    title = name
    if finished:
        end = spec["end"]
        properties = {"comment": {"type": "string", "description": end["comment"]}, end["key"]: end["score"]}
        schema = {"type": "object", "title": title, "description": f"The {title} review of one answer.", "properties": properties, "required": list(properties)}
        return {"prompt": [["system", spec.get("system_end", spec["system"])], ["human", spec["human"]]], "variables": end["variables"],
                "schema": schema, "filter": ANSWERED_CHATS, "tree_filter": end.get("tree_filter")}
    # The same field names in every judge, the first message of the output, and for three judges no filter.
    start = spec["start"]
    same_fields = {"type": "object", "title": title, "description": f"{title} judge",
                   "properties": {"evidence": {"type": "string"}, "boundary": {"type": "string"}, "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]}},
                   "required": ["evidence", "boundary", "score"], "additionalProperties": False}
    return {"prompt": [["system", spec["system"]], ["human", spec["human"]]], "variables": start["variables"],
            "schema": start.get("schema", same_fields), "filter": start["filter"]}


def call(client: Client, method: str, path: str, **kw):
    return client.request_with_retries(method, path, **kw)


def judge_model() -> dict:
    """The judges' model, from the settings in .env. The key is a workspace secret, named here by its name."""
    return {"lc": 1, "type": "constructor", "id": ["langchain", "chat_models", "anthropic", "ChatAnthropic"], "name": "ChatAnthropic",
            "kwargs": {"model": os.environ.get("JUDGE_MODEL", "claude-sonnet-5-5"),
                       "anthropic_api_key": {"lc": 1, "type": "secret", "id": [os.environ.get("JUDGE_KEY_SECRET", "ANTHROPIC_API_KEY")]},
                       "anthropic_api_url": os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"}}


def uses_gateway() -> bool:
    """Whether the model is reached through the LangSmith LLM Gateway. The other way is a plain Anthropic key."""
    return "gateway.smith.langchain.com" in (os.environ.get("ANTHROPIC_BASE_URL") or "")


def code_evaluator(code: str, packages: str | None = None) -> dict:
    """The settings of a code evaluator, from the text of its code and the packages that it needs.

    Code that calls Anthropic is written for a plain key: LangSmith adds the workspace secret ANTHROPIC_API_KEY to its
    requests. When the workspace uses the LLM Gateway, the same code is pointed at the gateway and at the saved model
    configuration, and it needs no secret.
    """
    settings = {"code": code, "language": "python", "advanced_features_enabled": bool(packages)}
    if not packages:
        return settings
    calls_anthropic = "anthropic" in packages
    if calls_anthropic and uses_gateway():
        to_gateway = 'import os\n\nos.environ["ANTHROPIC_BASE_URL"] = os.environ["LANGSMITH_GATEWAY_ENDPOINT"]   # Set by LangSmith.\n\n\n'
        model = os.environ.get("JUDGE_MODEL", "claude-sonnet-5-5")
        settings["code"] = to_gateway + code.replace(f'"{model}"', f'"custom/{MODEL_CONFIGURATION}"')
    secrets = [os.environ.get("JUDGE_KEY_SECRET", "ANTHROPIC_API_KEY")] if calls_anthropic and not uses_gateway() else []
    return settings | {"dependencies": packages, "workspace_secrets_keys": secrets}


def ensure_agent(client: Client) -> str:
    """The agent, and the ID of the project that its Staging traces go to."""
    try:
        agent = client.agents.retrieve(rag_assistant.AGENT_ID)
    except Exception:
        agent = client.agents.create(id=rag_assistant.AGENT_ID, name=rag_assistant.AGENT_NAME, source_type="EXTERNAL", agent_type="CUSTOM")
        print(f"Made the agent {rag_assistant.AGENT_NAME}.")
    return str(next(e for e in agent.environments if e.environment == "STAGING").tracer_session_id)


def ensure_secret(client: Client) -> None:
    """With a plain Anthropic key, the judges and the RCA scorer read the key from a workspace secret. Stop if it is missing."""
    name = os.environ.get("JUDGE_KEY_SECRET", "ANTHROPIC_API_KEY")
    if uses_gateway() or any(s.get("key") == name for s in call(client, "GET", "/api/v1/workspaces/current/secrets").json()):
        return
    raise SystemExit(f"FIX  The workspace has no secret named {name}. Add it under Settings > Workspace > Secrets, then run this again.")


def ensure_model_configuration(client: Client) -> None:
    """With the LLM Gateway, the RCA scorer asks for this configuration by name. With a plain key it is not used."""
    model = judge_model()
    kwargs = {k: v for k, v in model["kwargs"].items() if k != "anthropic_api_url"} | {"base_url": model["kwargs"]["anthropic_api_url"]}
    if not any(s.get("name") == MODEL_CONFIGURATION for s in call(client, "GET", "/api/v1/playground-settings").json()):
        call(client, "POST", "/api/v1/playground-settings", json={"name": MODEL_CONFIGURATION, "settings": model | {"kwargs": kwargs}})
        print(f"Saved the model configuration {MODEL_CONFIGURATION}.")


def evaluators(client: Client) -> list[dict]:
    listed = call(client, "GET", "/api/v1/platform/evaluators", params={"limit": 100}).json()["evaluators"]
    return [e for e in listed if e["name"].startswith(PREFIX)]


def rules(client: Client, project_id: str) -> list[dict]:
    page = call(client, "GET", "/api/v2/runs/rules", params={"project_id": project_id, "page_size": 100}).json()
    return [r for r in page["items"] if r["display_name"].startswith(PREFIX)]


def rule(name: str, project_id: str, filter_: str | None) -> dict:
    return {"display_name": PREFIX + name, "session_id": project_id, "sampling_rate": 1, "is_enabled": True,
            "is_tracing_disabled": False} | ({"filter": filter_} if filter_ else {})


def make_judge(client: Client, project_id: str, name: str, finished: bool) -> None:
    made = judge(name, finished)
    structured = {"prompt": made["prompt"], "template_format": "mustache", "schema": made["schema"],
                  "model": judge_model(), "variable_mapping": made["variables"]}
    tree = {"tree_filter": made["tree_filter"]} if made.get("tree_filter") else {}
    call(client, "POST", "/api/v1/runs/rules", json=rule(name, project_id, made["filter"]) | tree | {"evaluators": [{"structured": structured}]})


def make_thread_judge(client: Client, project_id: str) -> None:
    structured = {"prompt": ASKED_TWICE["prompt"], "template_format": "mustache", "schema": ASKED_TWICE["schema"],
                  "model": judge_model(), "variable_mapping": ASKED_TWICE["variables"]}
    body = rule("asked_twice", project_id, f'eq(name, "{rag_assistant.CHAT}")') | {"group_by": "thread_id", "evaluators": [{"structured": structured}]}
    call(client, "POST", "/api/v1/runs/rules", json=body)


def make_code(client: Client, project_id: str, name: str, finished: bool) -> None:
    spec = CODE[name]
    file = HERE / ("finished" if finished else "starting") / spec["file"]
    code = code_evaluator(file.read_text(), packages="anthropic" if spec["advanced"] else None)
    created = call(client, "POST", "/api/v1/platform/evaluators", json={"name": PREFIX + name, "type": "code", "code_evaluator": code}).json()
    evaluator_id = (created.get("evaluator") or created)["id"]
    filter_ = spec["filter_end"] if finished else spec["filter"]
    call(client, "POST", "/api/v1/runs/rules", json=rule(name, project_id, filter_) | {"evaluator_id": evaluator_id})


def ensure_evaluators(client: Client, project_id: str, finished: bool) -> None:
    present = {r["display_name"] for r in rules(client, project_id)}
    for name in JUDGES:
        if PREFIX + name not in present:
            make_judge(client, project_id, name, finished)
            print(f"Made the judge {PREFIX}{name}.")
    for name in CODE:
        if PREFIX + name not in present:
            make_code(client, project_id, name, finished)
            print(f"Made the code evaluator {PREFIX}{name}.")
    if finished and PREFIX + "asked_twice" not in present:
        make_thread_judge(client, project_id)
        print(f"Made the thread judge {PREFIX}asked_twice.")


def wait_for_builds(client: Client, seconds: int = 480) -> None:
    """An evaluator that uses a package is built into an image first. That takes a few minutes the first time."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        building = [e["name"] for e in evaluators(client) if e["type"] == "code" and e["code_evaluator"].get("advanced_features_enabled")
                    and e["code_evaluator"].get("evaluator_build_status") not in ("READY", "FAILED")]
        if not building:
            return
        print(f"Building {', '.join(building)}...")
        time.sleep(20)


def remove(client: Client, project_id: str, model_configuration: bool) -> None:
    for item in rules(client, project_id):
        call(client, "DELETE", f"/api/v1/runs/rules/{item['id']}")
    for item in evaluators(client):
        call(client, "DELETE", f"/api/v1/platform/evaluators/{item['id']}")
    if model_configuration:
        for item in call(client, "GET", "/api/v1/playground-settings").json():
            if item.get("name") == MODEL_CONFIGURATION:
                call(client, "DELETE", f"/api/v1/playground-settings/{item['id']}")


def check(client: Client) -> None:
    """Say whether the workspace is in the state that the workshop starts from. Reads only."""
    try:
        agent = client.agents.retrieve(rag_assistant.AGENT_ID)
    except Exception:
        raise SystemExit(f"FIX  The agent {rag_assistant.AGENT_ID} is not there. Run setup.py with no option.")
    project_id = str(next(e for e in agent.environments if e.environment == "STAGING").tracer_session_id)
    found = {r["display_name"].removeprefix(PREFIX) for r in rules(client, project_id)}
    problems = [f"The evaluator {PREFIX}{name} is not there." for name in [*JUDGES, *CODE] if name not in found]
    listed = {e["name"].removeprefix(PREFIX): e for e in evaluators(client)}
    for name, spec in JUDGES.items():
        if spec["end"]["key"] in (listed.get(name, {}).get("feedback_keys") or []):
            problems.append(f"{PREFIX}{name} is as the workshop ends, with the key {spec['end']['key']}.")
    for name, spec in CODE.items():
        code = (listed.get(name, {}).get("code_evaluator") or {})
        if '"scores"' in code.get("code", ""):
            problems.append(f"{PREFIX}{name} is as the workshop ends.")
        if spec["advanced"] and code.get("evaluator_build_status") not in (None, "READY"):
            problems.append(f"{PREFIX}{name} is not built yet: {code.get('evaluator_build_status')}.")
    if not any(s.get("name") == MODEL_CONFIGURATION for s in call(client, "GET", "/api/v1/playground-settings").json()):
        problems.append(f"The model configuration {MODEL_CONFIGURATION} is not there.")
    for problem in problems:
        print(f"FIX  {problem}")
    if problems:
        raise SystemExit("Run setup.py --reset to put the workshop back as it starts.")
    print(f"ok   The seven evaluators are as the workshop starts. Start here: https://smith.langchain.com/a/{rag_assistant.AGENT_ID}/evaluators")


def main() -> None:
    parser = argparse.ArgumentParser()
    for option in ("--reset", "--finished", "--remove", "--check"):
        parser.add_argument(option, action="store_true")
    args = parser.parse_args()
    client = Client()
    if args.check:
        return check(client)
    ensure_secret(client)
    project_id = ensure_agent(client)
    if args.remove or args.reset or args.finished:
        remove(client, project_id, model_configuration=args.remove)
        print("Removed the workshop's evaluators.")
        if args.remove:
            return
    ensure_model_configuration(client)
    ensure_evaluators(client, project_id, finished=args.finished)
    wait_for_builds(client)
    # As the workshop ends, a thumb vote is feedback on its conversation. As it starts, it is a trace of its own.
    rag_assistant.send_all(client, improved=args.finished, votes_as_feedback=args.finished)
    if args.finished:
        rag_assistant.send_long_conversation(client)
    print(f"Sent {len(rag_assistant.CONVERSATIONS)} conversations and {len(rag_assistant.THUMB_VOTES)} thumb votes. The evaluators score them in the next few minutes.")
    print(f"Start here: https://smith.langchain.com/a/{rag_assistant.AGENT_ID}/evaluators")


if __name__ == "__main__":
    main()
