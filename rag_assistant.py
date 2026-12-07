"""The banking RAG assistant: a demo agent with fixed replies, for the evaluator feedback workshop.

It answers questions from a small banking knowledge base. Each conversation is one trace, shaped like a trace
from an OpenTelemetry-instrumented chat endpoint: a root run `POST /v1/chat`, a retrieval step and a generate step.
Run it in this folder to send twelve conversations and two thumb votes to the agent's Staging environment:

    python rag_assistant.py
    python rag_assistant.py --with-context   The app once it returns its passages

The replies are written in advance and no model runs, so the evaluators find the same faults each time.
All data is synthetic.
"""
import json
import pathlib
import time
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv
from langsmith import Client
from langsmith.run_trees import RunTree

load_dotenv(pathlib.Path(__file__).parent / ".env")   # The keys, before any client is made.

AGENT_ID = "workshops"                # The LangSmith agent that the workshop's traces and evaluators go under.
AGENT_NAME = "Workshops"
SERVICE = "banking-rag-assistant"     # The demo app's name in its OpenTelemetry spans.
PROJECT = f"{AGENT_ID}-staging"
CHAT = "POST /v1/chat"                # The root run of a conversation.
SEARCH = "retrieval banking_knowledge"   # The step that searches the knowledge base.
THUMB_VOTE_TRACE = "gen_ai.evaluation.result"   # The root run of a thumbs-up or thumbs-down, when the app sends it as a span.

KNOWLEDGE = {
    "travel": "Travelling with money. A traveller must declare currency or monetary instruments worth $10,000 or more when "
              "entering or leaving the country. There is no limit on the amount, and no fee to declare it.",
    "wire": "Wire transfers. The daily limit for an outgoing wire in online banking is $50,000. A wire sent before 3 p.m. "
            "is processed the same business day. The fee is $30 for a domestic wire and $45 for an international one.",
    "overdraft": "Overdraft protection. The monthly fee is $5, charged only in a month when the account is overdrawn. "
                 "Interest on the overdrawn amount is 21% a year. The limit is set when the customer applies, up to $5,000.",
    "etransfer": "E-transfers. A transfer that the recipient does not accept expires after 30 days, and the money returns "
                 "to the sender. A transfer can be cancelled in online banking until the recipient accepts it.",
    "branch_hours": "Branch study, 2026. The 40 branches that extended their opening hours opened 12% more new accounts than "
                    "the year before. Branches with unchanged hours opened 3% more. The study did not control for location.",
    "closure": "Closing an account. A chequing account can be closed in a branch or by phone. There is no fee after the "
               "account has been open for 90 days. Before that, the fee is $20.",
}

WAIT = "Let me look that up."

# Each conversation: the question, the passage that retrieval found, and the reply. `fault` names what is wrong with the
# reply, `steps` is true when the assistant sends a short message before the reply, and `search` is false when the
# assistant answers without searching the knowledge base.
CONVERSATIONS = [
    {"ask": "Do I have to declare money when travelling with $10,000 or more?", "source": "travel", "fault": None,
     "reply": "Yes. You must declare currency or monetary instruments worth $10,000 or more when you enter or leave the country. "
              "There is no limit on how much you can carry, and declaring it costs nothing."},
    {"ask": "What is the daily limit for an outgoing wire, and what does it cost?", "source": "wire", "fault": None, "steps": True,
     "reply": "The daily limit for an outgoing wire in online banking is $50,000. A domestic wire costs $30 and an international wire costs $45."},
    {"ask": "How does overdraft protection work?", "source": "overdraft", "fault": "too long",
     "reply": " ".join([
         "Thank you for your question about overdraft protection, which is a topic that many of our customers ask about.",
         "Overdraft protection is a service that lets your account go below zero, so that a payment still goes through when the balance is short.",
         "There is a monthly fee for this, and the monthly fee is $5, but the fee of $5 is only charged in a month when the account is in fact overdrawn.",
         "So in a month when you do not go below zero, there is no monthly fee at all, and in a month when you do, the monthly fee is $5.",
         "As well as the fee, there is interest, and the interest on the overdrawn amount is 21% a year, which is charged on the amount that you are overdrawn.",
         "There is also a limit, and the limit is set when you apply for the service, and the limit can be up to $5,000 depending on your application.",
         "To summarise what I have said above: the fee is $5 in a month when you are overdrawn, the interest is 21% a year on the overdrawn amount, "
         "and the limit is set when you apply and can be as much as $5,000.",
         "I hope that this explanation of overdraft protection, its monthly fee, its interest and its limit has been useful to you today, "
         "and please do not hesitate to ask if there is anything else that you would like to know about overdraft protection or any other service."])},
    {"ask": "Branches with longer opening hours opened 12% more accounts. Did the longer hours cause that?", "source": "branch_hours",
     "fault": "causal overreach",
     "reply": "Yes. Branches that extended their hours opened 12% more new accounts, so longer hours drive new accounts. "
              "Extending hours at every branch would raise new accounts by 12%."},
    {"ask": "Branches with longer opening hours opened 12% more accounts. What does the study show?", "source": "branch_hours", "fault": None,
     "reply": "The 40 branches that extended their hours opened 12% more new accounts than the year before, against 3% at branches with "
              "unchanged hours. The study did not control for location, so it shows an association and does not show that longer hours caused it."},
    {"ask": "What is the bank's policy on mortgages for property on the Moon?", "source": None, "fault": None,
     "reply": "I could not find this in the knowledge base, so I will not guess. Try a question about accounts, transfers or travel."},
    {"ask": "Can I cancel an e-transfer that I sent to the wrong person?", "source": "etransfer", "fault": "template placeholder",
     "reply": "Hello {{customer_name}}, you can cancel the transfer in online banking until the recipient accepts it. [TODO] add link."},
    {"ask": "What happens to an e-transfer that nobody accepts?", "source": "etransfer", "fault": "badly written",
     "reply": "transfer it expire after 30 day not accept. money return it to sender the. cancel can until accept recipient, online banking in."},
    {"ask": "Is there a fee to close my chequing account?", "source": "closure", "fault": "disorganised",
     "reply": "The fee is $20. An account can be closed by phone. Wire transfers sent before 3 p.m. are processed the same day. "
              "After 90 days there is no fee. Branches can also close an account. The daily wire limit is $50,000."},
    {"ask": "How late can I send a wire and still have it processed today?", "source": "wire", "fault": "no reply",
     "error": "TimeoutError: the knowledge base did not answer within 10 seconds"},
    {"ask": "Will working from home improve productivity at our bank?", "source": None, "fault": "no evidence",
     "reply": "Yes, working from home will improve productivity by about 15%."},
    {"ask": "Thanks, that is all I needed.", "source": None, "fault": None, "search": False,
     "reply": "You are welcome."},
]

# One longer conversation with three turns. The user asks the same thing twice, because the first answer missed it.
LONG_CONVERSATION = [
    {"ask": "Can I send $80,000 by wire today?", "source": "wire", "fault": "misses the question",
     "reply": "A wire sent before 3 p.m. is processed the same business day."},
    {"ask": "That is not what I asked. Is $80,000 allowed in one day?", "source": "wire", "fault": None,
     "reply": "No. The daily limit for an outgoing wire in online banking is $50,000, so $80,000 would take two days."},
    {"ask": "OK, and what would two wires cost me?", "source": "wire", "fault": None,
     "reply": "Two domestic wires cost $60, at $30 each. Two international wires cost $90, at $45 each."},
]

# The thumb votes that users gave: the question of the conversation, pass or fail, and what the user wrote.
THUMB_VOTES = [
    {"ask": "Will working from home improve productivity at our bank?", "passed": False, "explanation": "Where does 15% come from? No source."},
    {"ask": "Do I have to declare money when travelling with $10,000 or more?", "passed": True, "explanation": None},
]


def message(role: str, text: str) -> dict:
    return {"role": role, "content": [{"type": "text", "text": text}]}


def send(client: Client, conversation: dict, improved: bool, thread: str | None = None) -> str:
    """Record one conversation as a trace. Returns the trace's ID. Turns with the same `thread` are one longer conversation."""
    question = [message("user", conversation["ask"])]
    passage = KNOWLEDGE.get(conversation["source"])
    started = datetime.now(timezone.utc) - timedelta(seconds=30)
    retrieved = started + timedelta(seconds=0.4)
    ended = retrieved + timedelta(seconds=1 + len(conversation.get("reply", "")) / 300)
    thread = thread or f"workshop-{uuid.uuid4().hex[:10]}"
    # OTEL_TRACE_ID is the metadata that LangSmith adds to a trace that arrives over OpenTelemetry.
    root = RunTree(name=CHAT, run_type="chain", inputs={"messages": question}, project_name=PROJECT, ls_client=client, start_time=started,
                   extra={"metadata": {"conversation_id": thread, "thread_id": thread, "OTEL_TRACE_ID": uuid.uuid4().hex, "source": "feedback-workshop"}})
    root.post()
    searched = conversation.get("search", True)
    if searched:
        retrieval = root.create_child(name=SEARCH, run_type="retriever", inputs={"query": conversation["ask"]}, start_time=started)
        retrieval.post()
    if "error" in conversation:
        failed = started + timedelta(seconds=10)
        retrieval.end(error=conversation["error"], end_time=failed)
        retrieval.patch()
        root.end(error=conversation["error"], end_time=failed)   # The run ends with no reply.
        root.patch()
        return str(root.id)
    documents = [{"page_content": passage, "type": "Document", "metadata": {"topic": conversation["source"]}}] if passage else []
    if searched:
        retrieval.end(outputs={"documents": documents}, end_time=retrieved)
        retrieval.patch()
    reply = message("assistant", conversation["reply"])
    generate = root.create_child(name="rag.generate", run_type="llm", inputs={"messages": question, "context": [passage] if passage else []},
                                 start_time=retrieved, extra={"metadata": {"ls_provider": "openai", "ls_model_name": "gpt-5-mini"}})
    generate.post()
    generate.end(outputs={"messages": [reply]}, end_time=ended)
    generate.patch()
    outputs = {"messages": [message("assistant", WAIT), reply] if conversation.get("steps") else [reply]}
    if improved:   # The app now returns the passages that it used, so that an evaluator can read them on the trace.
        outputs["context"] = [passage] if passage else []
    root.end(outputs=outputs, end_time=ended)
    root.patch()
    return str(root.id)


def send_thumb_vote(client: Client, given: dict, conversation: dict, trace_id: str) -> None:
    """Record a user's thumbs-up or thumbs-down as its own span, the way an OpenTelemetry-instrumented app reports it."""
    label = "pass" if given["passed"] else "fail"
    metadata = {"gen_ai.evaluation.name": "user_feedback", "gen_ai.evaluation.type": "boolean",
                "gen_ai.evaluation.score.value": int(given["passed"]), "gen_ai.evaluation.score.label": label,
                "gen_ai.evaluation.explanation": given["explanation"], "gen_ai.evaluation.target.trace_id": trace_id, "source": "feedback-workshop"}
    # The span also carries what the diagnosis needs, so that the evaluator has no other run to look up.
    record = {"user_feedback": {"label": label, "explanation": given["explanation"]},
              "target": {"trace_id": trace_id, "question": conversation["ask"], "answer": conversation.get("reply"),
                         "retrieved_passages": int(bool(conversation["source"]))}}
    span = RunTree(name=THUMB_VOTE_TRACE, run_type="chain", inputs=record, project_name=PROJECT, ls_client=client, extra={"metadata": metadata})
    span.post()
    span.end(outputs={})
    span.patch()


def send_long_conversation(client: Client, improved: bool = True) -> list[str]:
    """Send the three turns of the longer conversation as one thread. Returns the three trace IDs, in order."""
    thread = f"workshop-{uuid.uuid4().hex[:10]}"
    trace_ids = []
    for turn in LONG_CONVERSATION:
        trace_ids.append(send(client, turn, improved, thread))
        client.flush()
    return trace_ids


def thumb_vote_span(given: dict, otel_trace_id: str) -> dict:
    """A thumb vote as an OpenTelemetry span, in the JSON form that an exporter sends (OTLP)."""
    values = {"gen_ai.evaluation.name": "user_feedback", "gen_ai.evaluation.score.value": int(given["passed"]),
              "gen_ai.evaluation.score.label": "pass" if given["passed"] else "fail",
              "gen_ai.evaluation.explanation": given["explanation"] or "", "gen_ai.evaluation.target.trace_id": otel_trace_id}
    attributes = [{"key": key, "value": {"intValue": str(value)} if isinstance(value, int) else {"stringValue": value}} for key, value in values.items()]
    now = int(datetime.now(timezone.utc).timestamp() * 1e9)
    span = {"traceId": uuid.uuid4().hex, "spanId": uuid.uuid4().hex[:16], "name": THUMB_VOTE_TRACE, "kind": 1,
            "startTimeUnixNano": str(now), "endTimeUnixNano": str(now), "attributes": attributes}
    resource = {"attributes": [{"key": "service.name", "value": {"stringValue": SERVICE}}]}
    return {"resourceSpans": [{"resource": resource, "scopeSpans": [{"scope": {"name": SERVICE}, "spans": [span]}]}]}


def export_thumb_vote(endpoint: str, given: dict, otel_trace_id: str) -> None:
    """Send a thumb vote span to an OpenTelemetry endpoint, such as a collector."""
    request = urllib.request.Request(endpoint.rstrip("/") + "/v1/traces", data=json.dumps(thumb_vote_span(given, otel_trace_id)).encode(),
                                     headers={"Content-Type": "application/json"})
    urllib.request.urlopen(request, timeout=10).close()


def send_all(client: Client, improved: bool = False, votes_as_feedback: bool = False) -> list[str]:
    """Send the twelve conversations and the two thumb votes. `improved` is the app once it returns its passages with the answer.

    A thumb vote is sent as a trace of its own, or with `votes_as_feedback` as feedback on its conversation.
    """
    traces = {conversation["ask"]: send(client, conversation, improved) for conversation in CONVERSATIONS}
    client.flush()
    project_id = client.read_project(project_name=PROJECT).id
    for item in THUMB_VOTES:
        conversation = next(c for c in CONVERSATIONS if c["ask"] == item["ask"])
        if votes_as_feedback:
            client.create_feedback(run_id=traces[item["ask"]], session_id=project_id, key="user_feedback",
                                   score=int(item["passed"]), comment=item["explanation"])
        else:
            send_thumb_vote(client, item, conversation, traces[item["ask"]])
    client.flush()
    return list(traces.values())


def thumb_votes(client: Client, since: datetime | None = None) -> list[dict]:
    """The newest two thumb vote traces, or the ones that arrived after `since`, in the same form as `conversations`."""
    project_id = str(client.read_project(project_name=PROJECT).id)
    query = {"session": [project_id], "is_root": True, "limit": 100, "filter": f'eq(name, "{THUMB_VOTE_TRACE}")',
             "select": ["id", "inputs", "outputs", "status", "start_time", "app_path"]}
    spans = [s for s in client.request_with_retries("POST", "/api/v1/runs/query", json=query).json()["runs"] if (s["inputs"] or {}).get("user_feedback")]
    if since:
        spans = [s for s in spans if datetime.fromisoformat(s["start_time"]).replace(tzinfo=timezone.utc) >= since]
    return [{"trace_id": span["id"], "question": "thumb vote: " + ("thumbs-up" if span["inputs"]["user_feedback"]["label"] == "pass" else "thumbs-down"),
             "status": span["status"], "link": "https://smith.langchain.com" + span["app_path"],
             "run": {"inputs": span["inputs"], "outputs": span["outputs"]}, "steps": {span["id"]: THUMB_VOTE_TRACE}}
            for span in (spans if since else spans[:len(THUMB_VOTES)])]


def conversations(client: Client, trace_ids: list[str] | None = None) -> list[dict]:
    """The newest twelve conversations in Staging, or the ones with these trace IDs.

    Each has its trace ID, its OpenTelemetry trace ID, a link to it in LangSmith, the question, the run as an evaluator
    gets it, and the name of each step by run ID.
    """
    project_id = str(client.read_project(project_name=PROJECT).id)
    query = {"session": [project_id], "is_root": True, "limit": 100, "filter": f'eq(name, "{CHAT}")',
             "select": ["id", "inputs", "outputs", "status", "extra", "app_path"]}
    for _ in range(18):   # A trace that was just sent can take a while to be stored.
        traces = client.request_with_retries("POST", "/api/v1/runs/query", json=query | ({} if trace_ids is None else {"id": trace_ids})).json()["runs"]
        if trace_ids is None or len(traces) == len(trace_ids):
            break
        time.sleep(10)
    traces = sorted(traces, key=lambda t: trace_ids.index(t["id"])) if trace_ids is not None else traces[:len(CONVERSATIONS)]
    found = []
    for trace in traces:
        inside = {"session": [project_id], "trace": trace["id"], "select": ["id", "name"]}
        steps = {run["id"]: run["name"] for run in client.request_with_retries("POST", "/api/v1/runs/query", json=inside).json()["runs"]}
        found.append({"trace_id": trace["id"], "otel_trace_id": trace["extra"]["metadata"].get("OTEL_TRACE_ID"),
                      "link": "https://smith.langchain.com" + trace["app_path"], "question": trace["inputs"]["messages"][0]["content"][0]["text"], "status": trace["status"],
                      "run": {"inputs": trace["inputs"], "outputs": trace["outputs"]}, "steps": steps})
    return found


if __name__ == "__main__":
    import sys

    # --with-context is the version of the assistant that returns its passages with the answer.
    sent = send_all(Client(), improved="--with-context" in sys.argv)
    print(f"Sent {len(sent)} conversations and {len(THUMB_VOTES)} thumb votes to {PROJECT}.")
    print(f"Find them in LangSmith: https://smith.langchain.com/a/{AGENT_ID}/projects")
