# tests/test_ingest_setting.py

"""
``INGEST_ENABLED`` switches adding videos on or off for the deployed app.

Off is the default and must be inert: no route may reach ``ingest_url()``, which
is the only way the API fetches a transcript, embeds it or writes to Pinecone.
The library itself has to keep working whatever state ``live`` is in.

Requests go through the real ASGI app. They are driven by hand rather than with
``TestClient``, which would need an httpx pin (see requirements.txt on limits).
"""

import asyncio
import json
import time
from types import SimpleNamespace

import pinecone
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

# Bare imports, matching how agent/agent.py imports its siblings.
import rag_chain
import retriever
import tools

import agent.agent as agent_mod
from agent.agent import _classify
from agent.prompts import INGEST_PAUSED_RESPONSE
from api import catalog, routes
from api.limiter import limiter
from api.main import app
from pipeline.live_ingest import IngestResult

VIDEO_ID = "dQw4w9WgXcQ"
URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"

OFF_VALUES = [None, "false", "", "1", "yes", "on"]
ON_VALUES = ["true", "TRUE", "True"]

# Matched with the setting on and off.
BASE_LINKS = [URL, f"https://youtu.be/{VIDEO_ID}"]
# Matched only while the setting is off.
EXTRA_LINKS = [
    f"https://www.youtube.com/shorts/{VIDEO_ID}",
    f"https://www.youtube.com/embed/{VIDEO_ID}",
    f"https://www.youtube.com/live/{VIDEO_ID}?feature=share",
    f"https://www.youtube.com/watch?app=desktop&v={VIDEO_ID}",
    f"https://m.youtube.com/watch?list=PL123&index=2&v={VIDEO_ID}",
]


# ── Helpers ────────────────────────────────────────────────────────────────────

def request(method, path, body=None):
    """Send one request to the app and return (status, body text)."""
    sent = []
    messages = [{"type": "http.request", "body": json.dumps(body).encode() if body else b""}]

    async def receive():
        if messages:
            return messages.pop()
        await asyncio.Event().wait()  # client stays connected

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
        "query_string": b"", "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1234), "server": ("localhost", 80),
    }
    asyncio.run(app(scope, receive, send))
    text = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return sent[0]["status"], text.decode()


def set_ingest(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("INGEST_ENABLED", raising=False)
    else:
        monkeypatch.setenv("INGEST_ENABLED", value)


@pytest.fixture(autouse=True)
def _no_rate_limit(monkeypatch):
    monkeypatch.setattr(limiter, "enabled", False)


@pytest.fixture
def ingest_calls(monkeypatch):
    """Replace ingest_url at both call sites and record the URLs it receives."""
    calls = []

    def fake(url):
        calls.append(url)
        return IngestResult(video_id=VIDEO_ID, url=url, title="Added", channel="C", success=True)

    monkeypatch.setattr(routes, "ingest_url", fake)
    monkeypatch.setattr(agent_mod, "ingest_url", fake)
    monkeypatch.setattr(routes, "_jobs", {})
    return calls


# ── The setting and GET /api/config ────────────────────────────────────────────

@pytest.mark.parametrize(
    "value, expected",
    [(v, False) for v in OFF_VALUES] + [(v, True) for v in ON_VALUES],
)
def test_config_reports_the_setting(monkeypatch, value, expected):
    set_ingest(monkeypatch, value)
    status, body = request("GET", "/api/config")
    assert status == 200
    assert json.loads(body) == {"ingest_enabled": expected}


# ── POST /api/ingest ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("value", OFF_VALUES)
def test_ingest_route_off(monkeypatch, ingest_calls, value):
    set_ingest(monkeypatch, value)
    status, body = request("POST", "/api/ingest", {"url": URL})
    assert status == 503
    assert json.loads(body) == {"detail": INGEST_PAUSED_RESPONSE}
    assert "paused" in INGEST_PAUSED_RESPONSE
    assert routes._jobs == {}
    assert ingest_calls == []


def test_ingest_route_on(monkeypatch, ingest_calls):
    set_ingest(monkeypatch, "true")
    status, body = request("POST", "/api/ingest", {"url": URL})
    assert status == 202
    assert ingest_calls == [URL]
    assert routes._jobs[json.loads(body)["job_id"]]["status"] == "complete"


# ── Chat, blocking and streaming ───────────────────────────────────────────────

@pytest.mark.parametrize("template", ["{}", "Can you add {} for me, please?"])
@pytest.mark.parametrize("link", BASE_LINKS + EXTRA_LINKS)
def test_chat_link_off(monkeypatch, ingest_calls, link, template):
    set_ingest(monkeypatch, None)
    message = template.format(link)

    status, body = request("POST", "/api/chat", {"message": message})
    reply = json.loads(body)
    assert status == 200
    assert reply["answer"] == INGEST_PAUSED_RESPONSE
    assert reply["intent"] == "ingest"
    assert reply["generation"] == {"ai_generated": False, "model": None, "mode": "ingest"}

    status, body = request("POST", "/api/chat/stream", {"question": message})
    meta = json.dumps({"ai_generated": False, "model": None, "mode": "ingest"})
    assert status == 200
    assert body == f"data: [META]{meta}\n\ndata: {INGEST_PAUSED_RESPONSE}\n\ndata: [DONE]\n\n"

    assert ingest_calls == []


@pytest.mark.parametrize("link", BASE_LINKS)
def test_chat_link_on(monkeypatch, ingest_calls, link):
    set_ingest(monkeypatch, "true")
    _, blocking = request("POST", "/api/chat", {"message": link})
    _, streamed = request("POST", "/api/chat/stream", {"question": link})
    assert "I've added **Added**" in json.loads(blocking)["answer"]
    assert "I've added **Added**" in streamed
    assert ingest_calls == [link, link]


@pytest.mark.parametrize("link", EXTRA_LINKS)
def test_extra_link_shapes_are_not_matched_when_on(monkeypatch, link):
    set_ingest(monkeypatch, "true")
    assert _classify(link) == "rag"


@pytest.mark.parametrize("value", [None, "true"])
@pytest.mark.parametrize("question, intent", [
    ("What causes black holes to form?", "rag"),
    ("Is YouTube good for learning science?", "rag"),
    ("What videos do you have on physics?", "metadata"),
    ("Are you an AI?", "identity"),
])
def test_other_questions_route_the_same(monkeypatch, value, question, intent):
    set_ingest(monkeypatch, value)
    assert _classify(question) == intent


def test_long_input_is_classified_quickly(monkeypatch):
    set_ingest(monkeypatch, None)
    unit = "youtube.com/watch?"
    message = unit * (200_000 // len(unit))

    start = time.perf_counter()
    assert _classify(message) == "rag"
    # Takes milliseconds when matching is linear; the margin is for slow runners.
    assert time.perf_counter() - start < 2


# ── The library works whatever state `live` is in ──────────────────────────────

CORPUS_VIDEO = {
    "video_id": "corpus00001", "title": "How Black Holes Form",
    "channel": "Veritasium", "topic": "Physics", "duration": "10:00",
}


class _FakeIndex:
    """Corpus always answers; `live` is empty, missing, or raises on every read."""

    def __init__(self, live):
        self.live = live
        self.live_reads = 0

    def _read_live(self):
        self.live_reads += 1
        if self.live == "error":
            raise RuntimeError("live unavailable")

    def query(self, namespace, **_):
        if namespace == "live":
            self._read_live()
            return {"matches": []}
        return {"matches": [{
            "id": "corpus00001_000", "score": 0.9,
            "metadata": {**CORPUS_VIDEO, "chunk_text": "A star collapses.", "start": 0, "end": 60},
        }]}

    def list(self, namespace):
        assert namespace == "live"
        self._read_live()
        # An empty namespace yields one empty page, a missing one no page at all.
        yield from ([[]] if self.live == "empty" else [])


@pytest.fixture(params=["empty", "missing", "error"])
def index(request, monkeypatch):
    fake = _FakeIndex(request.param)
    monkeypatch.setattr(retriever, "_get_index", lambda: fake)
    monkeypatch.setattr(tools, "_get_index", lambda: fake)
    monkeypatch.setattr(pinecone, "Pinecone", lambda **_: SimpleNamespace(Index=lambda _: fake))
    monkeypatch.setenv("PINECONE_API_KEY", "test")
    monkeypatch.delenv("INGEST_ENABLED", raising=False)
    return fake


@pytest.mark.parametrize("path, field", [("/api/chat", "message"), ("/api/chat/stream", "question")])
def test_chat_answers_from_corpus(monkeypatch, index, path, field):
    monkeypatch.setattr(retriever, "RERANKER_ENABLED", False)
    monkeypatch.setattr(retriever, "_embed_query", lambda _: [0.0])
    monkeypatch.setattr(
        rag_chain, "_get_llm", lambda: RunnableLambda(lambda _: AIMessage("Stars collapse."))
    )

    status, body = request("POST", path, {field: "What causes black holes to form?"})

    assert status == 200
    assert "Stars collapse." in body
    assert CORPUS_VIDEO["title"] in body  # cited source
    assert index.live_reads == 1


@pytest.mark.parametrize("path, field", [("/api/chat", "message"), ("/api/chat/stream", "question")])
def test_catalog_question_lists_corpus(monkeypatch, index, path, field):
    monkeypatch.setattr(tools, "_load_metadata", lambda: [CORPUS_VIDEO])
    # No key: the search-term LLM call fails and the raw question is used.
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    status, body = request("POST", path, {field: "What videos do you have?"})

    assert status == 200
    assert CORPUS_VIDEO["title"] in body
    assert index.live_reads == 1


def test_catalog_endpoint_returns_corpus(monkeypatch, index):
    corpus = [{**CORPUS_VIDEO, "source": "corpus"}]
    monkeypatch.setattr(catalog, "_corpus_videos", lambda: corpus)

    status, body = request("GET", "/api/catalog")

    assert status == 200
    assert json.loads(body) == corpus
    assert index.live_reads == 1
