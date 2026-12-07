"""Turn OpenTelemetry evaluation spans into LangSmith feedback.

An OpenTelemetry collector sends every `gen_ai.evaluation.result` span here (see collector.yaml). For each span, this
service finds the conversation that the span points at, and saves one piece of feedback on it.

    LANGSMITH_API_KEY=... LANGSMITH_PROJECT=... python feedback_translator.py      Listens on port 4319
"""
import json
import os
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from langsmith import Client

EVALUATION_SPAN = "gen_ai.evaluation.result"
client = Client()


def attributes(span: dict) -> dict:
    """A span's attributes as a plain dict. OTLP wraps each value in its type, such as {"stringValue": "fail"}."""
    return {item["key"]: next(iter(item["value"].values())) for item in span.get("attributes", [])}


def find_conversation(project_id: str, otel_trace_id: str) -> str:
    """The LangSmith ID of the trace with this OpenTelemetry trace ID. LangSmith keeps that ID in the metadata OTEL_TRACE_ID."""
    query = {"session": [project_id], "is_root": True, "select": ["id"],
             "filter": f'and(eq(metadata_key, "OTEL_TRACE_ID"), eq(metadata_value, "{otel_trace_id}"))'}
    return client.request_with_retries("POST", "/api/v1/runs/query", json=query).json()["runs"][0]["id"]


def save_feedback(span: dict, project_id: str) -> None:
    found = attributes(span)
    score = found.get("gen_ai.evaluation.score.value")
    client.create_feedback(
        run_id=find_conversation(project_id, found["gen_ai.evaluation.target.trace_id"]),
        session_id=project_id,
        key=found["gen_ai.evaluation.name"],
        score=None if score is None else float(score),
        comment=found.get("gen_ai.evaluation.explanation") or None,
        # The same span always gets the same feedback ID, so a span that the collector sends twice is saved once.
        feedback_id=uuid.uuid5(uuid.NAMESPACE_OID, span["traceId"] + span["spanId"]),
    )


class Translator(BaseHTTPRequestHandler):
    project_id = None

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        for resource in body.get("resourceSpans", []):
            for scope in resource.get("scopeSpans", []):
                for span in scope.get("spans", []):
                    if span["name"] == EVALUATION_SPAN:
                        save_feedback(span, self.project_id)
        client.flush()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args):   # Keep the output quiet.
        pass


def serve(project_name: str, port: int = 4319) -> ThreadingHTTPServer:
    Translator.project_id = str(client.read_project(project_name=project_name).id)
    return ThreadingHTTPServer(("0.0.0.0", port), Translator)


if __name__ == "__main__":
    serve(os.environ["LANGSMITH_PROJECT"]).serve_forever()
