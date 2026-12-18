import base64
import json
import os
import time

import boto3

KB_ID = os.environ.get("KB_ID", "HSRFLFSWP3")
REGION = os.environ.get("AWS_REGION", "us-east-1")

client = boto3.client("bedrock-agent-runtime", region_name=REGION)

GROUNDING = (
    "Answer using only the course material in the knowledge base. "
    "If the material does not contain the answer, say clearly that you could not find it "
    "in the material instead of guessing.\n\nQuestion: "
)
QUIZ = (
    "Using only the course material in the knowledge base, write 5 exam-style practice "
    "questions, each followed by a short model answer, on this topic: "
)


def _respond(status, body):
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body, default=str),
    }


def _parse_body(event):
    body = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        body = base64.b64decode(body).decode("utf-8")
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return {}


def _find_uri(obj):
    """Search a result item for an s3:// URI or a document name wherever the API puts it."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and (v.startswith("s3://") or k.lower() in ("uri", "documentname", "sourcename", "filename", "title")):
                return v
            found = _find_uri(v)
            if found:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_uri(v)
            if found:
                return found
    return None


def _source(item):
    uri = _find_uri({k: v for k, v in item.items() if k != "content"}) or ""
    return {
        "document": uri.split("/")[-1] if uri else None,
        "snippet": ((item.get("content") or {}).get("text") or "")[:400],
        "score": item.get("score") or item.get("relevanceScore"),
    }


def _dedupe(sources):
    seen, out = set(), []
    for s in sources:
        key = (s["document"], s["snippet"][:80])
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def ask_agentic(prompt):
    resp = client.agentic_retrieve_stream(
        messages=[{"role": "user", "content": {"text": prompt}}],
        retrievers=[{"configuration": {"knowledgeBase": {"knowledgeBaseId": KB_ID}}}],
        agenticRetrieveConfiguration={"foundationModelType": "MANAGED", "maxAgentIteration": 5},
        generateResponse=True,
    )
    answer, raw = [], []
    for ev in resp["stream"]:
        if "responseEvent" in ev:
            answer.append(ev["responseEvent"].get("text", ""))
        elif "result" in ev:
            raw.extend(ev["result"].get("results", []))
    return "".join(answer).strip(), _dedupe([_source(i) for i in raw]), raw


def ask_retrieve_only(question):
    # Fallback: plain Retrieve API (returns passages, no generated answer)
    r = client.retrieve(knowledgeBaseId=KB_ID, retrievalQuery={"text": question})
    raw = r.get("retrievalResults", [])
    return "", _dedupe([_source(i) for i in raw]), raw


def lambda_handler(event, context):
    method = (event.get("requestContext", {}).get("http", {}) or {}).get("method", "POST")
    if method == "OPTIONS":
        return _respond(200, {})

    data = _parse_body(event)
    question = (data.get("question") or "").strip()
    mode = data.get("mode", "ask")  # "ask" | "quiz" | "retrieve"
    if not question:
        return _respond(400, {"error": "Missing 'question' in request body"})

    start = time.time()
    try:
        if mode == "retrieve":
            answer, sources, raw = ask_retrieve_only(question)
        elif mode == "quiz":
            answer, sources, raw = ask_agentic(QUIZ + question)
        else:
            answer, sources, raw = ask_agentic(GROUNDING + question)
    except Exception as e:  # keep errors visible while building
        return _respond(500, {"error": f"{type(e).__name__}: {e}"})

    out = {
        "answer": answer,
        "sources": sources,
        "latency_ms": int((time.time() - start) * 1000),
    }
    if data.get("debug"):
        # shows the raw shape of the first retrieved item, minus the long text
        sample = dict(raw[0]) if raw else {}
        if isinstance(sample.get("content"), dict):
            sample["content"] = {k: (str(v)[:60] + "...") for k, v in sample["content"].items()}
        out["raw_sample"] = sample
    return _respond(200, out)
