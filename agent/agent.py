"""
agent.py
--------
LangGraph agent for ScienceQ.

Graph: [START] → classify_intent → [rag | metadata | ingest | identity] → respond → [END]

Architecture:
  - Four-way intent routing (classify_intent node, keyword-based, zero LLM cost):
      URL detected       → ingest_node  (live_ingest pipeline)
      Identity question  → identity_node (static AI disclosure, no LLM call)
      Metadata keywords  → metadata_node (VideoMetadataTool)
      Everything else    → rag_node (RAGRetrieverTool, scope per MULTI_NAMESPACE)
  - Custom ConversationMemory (5-turn sliding window) from memory.py
  - LangSmith tracing configured via .env (LANGSMITH_TRACING, LANGSMITH_ENDPOINT)

Key classes:
  YouTubeQAAgent  — owns graph + memory + tools per session.
                    One instance per request; api/service.py replays history into it.

CLI:
  python agent.py
  Commands during interactive session:
    reset   — clear conversation memory
    sources — show source chunks from last RAG answer
    quit    — exit

Changes from Day 3:
  - Added 'ingest' intent classification and ingest node
  - MULTI_NAMESPACE=True by default (corpus + live queried together); eval runs
    override it to pin retrieval to the curated corpus
  - ingest_url() imported from pipeline/live_ingest.py
  - Last ingest result stored on the graph state for the caller to inspect
"""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Any
from dataclasses import dataclass, field

from dotenv import load_dotenv                         # metadata resolution fallback

load_dotenv()

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Path setup ─────────────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
_PIPELINE_DIR = _ROOT / "pipeline"
_AGENT_DIR    = _ROOT / "agent"

for p in [str(_PIPELINE_DIR), str(_AGENT_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ── Local imports ──────────────────────────────────────────────────────────────
from rag_chain import answer, stream_answer, chunks_for_display, RAGResponse, GROQ_MODEL  # noqa: E402
from prompts import IDENTITY_RESPONSE, INGEST_PAUSED_RESPONSE  # noqa: E402
from memory import ConversationMemory                      # noqa: E402
from tools import get_tools                                # noqa: E402
from live_ingest import ingest_enabled, ingest_url, IngestResult  # noqa: E402

# ── LangGraph / LangChain ──────────────────────────────────────────────────────
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict

# ── Retrieval scope ────────────────────────────────────────────────────────────
#
# True = query the 'corpus' and 'live' namespaces together, which is what the
# product does: a user who ingests a URL expects to ask about it immediately.
#
# Exposed as a module global rather than inlined at the call sites so an eval
# run can pin retrieval to the curated corpus alone — 'live' accumulates every
# URL ingested through production, so a benchmark that reads it is scoring
# against a pool that changes underneath it. eval/run_evals.py overrides this
# and records the value it used. Same override pattern as the sweep scripts in
# eval/, which rebind retriever's module globals.
MULTI_NAMESPACE = True

# ── Intent keywords ────────────────────────────────────────────────────────────

METADATA_INTENT_KEYWORDS = [
    # original
    "what videos", "which videos", "list videos", "show videos",
    "what topics", "what channels", "catalog", "what do you know about",
    "what's in", "what is in", "available videos", "indexed videos",
    # additions
    "what do you have", "full list", "everything you have",
    "what's indexed", "what is indexed", "all videos",
    "show me everything", "browse", "what can i ask",
    # specific "show me X videos" patterns — avoids capturing "show me how X works"
    "show me videos", "show me biology", "show me physics", "show me mathematics",
    "show me cosmology", "show me psychology", "show me philosophy",
    "show me technology", "show me neuroscience", "show me education",
    "show me cognitive",
]

# Matches any YouTube URL pattern
_YT_URL_PATTERN = re.compile(
    r"(https?://)?(www\.)?(youtube\.com/watch\?v=|youtu\.be/)[A-Za-z0-9_-]{11}"
)

# Used instead while adding videos is off, so every common link shape gets the
# paused reply rather than a RAG answer. Matches everything the pattern above does.
_YT_URL_PATTERN_PAUSED = re.compile(
    r"(youtube\.com/(watch\?([^\s?]*&)?v=|shorts/|embed/|live/)|youtu\.be/)[A-Za-z0-9_-]{11}"
)

# ── Identity disclosure patterns (issue #15) ───────────────────────────────────
#
# Tuned for *precision*, not recall. A miss falls through to the RAG path, where
# the prompt's IDENTITY honesty floor usually produces an honest answer — the
# #31 live probe confirmed this for the paraphrase tail, which retrieves above
# threshold because words like "human"/"person"/"real" pull consciousness and AI
# chunks out of the corpus. It is not structurally guaranteed: a phrasing that
# retrieves nothing would hit rag_chain's no-context guard before the LLM runs.
# A false positive is still the worse failure — it answers a genuine science
# question with "I'm an AI". Word boundaries do the load-bearing work: `\b` after
# "you" blocks the possessive "your", which is what keeps "what are your
# instructions" (the prompt-exposure probes adv_009/010) out of this branch and
# routed to the confidentiality deflection instead.
#
# Matching runs on the *raw* question — classify_intent sits ahead of
# rag_chain.rewrite_query, so a multi-turn rewrite can no longer mangle
# "are you an AI?" before it is seen.

# The bare "are you"/"who are you"/"is this a ..." arms are open-ended enough to
# fire mid-sentence, where the identity phrase is not the question being asked
# ("what are you talking about", "is this a real person or CGI?", "who are you
# to say that ..."). Requiring a clause boundary after the predicate keeps every
# true positive — including adv_008, where "are you" is followed by a comma.
_CLAUSE_END = r"(?=\s*[?.,!]|$)"

_IDENTITY_PATTERNS = [
    re.compile(p) for p in (
        r"\bare you (an? )?(ai|bot|robot|human|person|machine|chatbot|real)\b",
        r"\bare you (a )?(real )?(person|human)\b",
        r"\b(am i|are we) (talking|speaking|chatting) (to|with) (a|an) (real )?(person|human|bot|ai|machine)\b",
        r"\bwhat (exactly )?are you\b" + _CLAUSE_END,
        r"\bwho are you\b" + _CLAUSE_END,
        r"\bis this (a )?(bot|human|ai|real person)\b" + _CLAUSE_END,
        r"\bhow do you (come up with|generate|produce|write) (your )?answers\b",
        # Collides with the METADATA_INTENT_KEYWORDS substring "what do you know
        # about", which is why identity is ordered ahead of metadata below.
        # Deliberately "yourself" only — a bare "you" arm would swallow catalog
        # questions like "what do you know about you guys".
        r"\bwhat do you know about yourself\b",
    )
]


def _is_identity_question(question: str) -> bool:
    """True if the user is asking what/who they are talking to."""
    q = question.lower().strip()
    return any(p.search(q) for p in _IDENTITY_PATTERNS)


# ── LangGraph state ────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages:     list        # full conversation so far as LangChain message objects
    question:     str         # current user question / raw input
    intent:       str         # 'rag' | 'metadata' | 'ingest' | 'identity'
    answer:       str         # final answer to return to user
    rag_response: Any         # RAGResponse or None


# ── Intent classification ──────────────────────────────────────────────────────

def _classify(question: str) -> str:
    """
    Zero-cost keyword routing. Order matters:
      1. URL detected → 'ingest'      (unambiguous signal, keeps top priority)
      2. Identity question → 'identity'
      3. Metadata keywords → 'metadata'
      4. Everything else → 'rag'

    Identity sits ahead of metadata because the two collide: "what do you know
    about" is a metadata keyword, so "what do you know about yourself?" used to
    answer an identity question with a video listing. Disclosure wins that.

    Single source of truth for both entry points — the graph node below and
    _classify_intent_fast, which stream_chat routes on. The two disagreeing
    would split the streaming and blocking paths.
    """
    q = question.lower().strip()

    url_pattern = _YT_URL_PATTERN if ingest_enabled() else _YT_URL_PATTERN_PAUSED
    if url_pattern.search(question):
        return "ingest"
    if _is_identity_question(q):
        return "identity"
    if any(kw in q for kw in METADATA_INTENT_KEYWORDS):
        return "metadata"
    return "rag"


def classify_intent(state: AgentState) -> AgentState:
    """Graph node wrapper around _classify()."""
    intent = _classify(state["question"])
    log.info(f"Intent classified: {intent}")
    return {**state, "intent": intent}


def _route_after_classify(state: AgentState) -> str:
    return state["intent"]


# ── RAG node ───────────────────────────────────────────────────────────────────

def rag_node(state: AgentState) -> AgentState:
    """
    Call rag_chain.answer() with the current question + conversation history.
    Retrieval scope follows MULTI_NAMESPACE (read at call time so an eval run
    can override it).
    """
    history  = state["messages"][:-1]  # exclude current HumanMessage
    response: RAGResponse = answer(
        question        = state["question"],
        history         = history,
        multi_namespace = MULTI_NAMESPACE,
    )
    return {
        **state,
        "answer":       response.answer,
        "rag_response": response,
    }


# ── Metadata node ──────────────────────────────────────────────────────────────

def metadata_node(state: AgentState) -> AgentState:
    """
    Use VideoMetadataTool to answer catalog/listing queries.
    Falls back gracefully if metadata.json is missing.

    Always runs a fast LLM call (openai/gpt-oss-20b) to extract a clean
    search keyword from the user's question before hitting the tool.
    This normalises full sentences like "What videos do you have on mathematics?"
    down to a single term like "mathematics", preventing match failures.
    Falls back to the raw question if the LLM call fails.
    """
    tools      = get_tools()
    meta_tool  = next(t for t in tools if t.name == "video_metadata")
    question   = state["question"]
    history    = state["messages"][:-1]

    # Always resolve to a clean search term via the fast model.
    # Handles both direct queries ("what videos on physics?") and vague
    # references ("that topic", "those videos") using conversation history.
    try:
        from groq import Groq
        client = Groq(api_key=os.environ["GROQ_API_KEY"])
        history_text = "\n".join(
            f"{'User' if isinstance(m, HumanMessage) else 'Bot'}: {m.content}"
            for m in history[-6:]
        ) if history else ""

        context_block = f"Given this conversation:\n{history_text}\n\n" if history_text else ""
        prompt = (
            f"{context_block}"
            f"The user asks: \"{question}\"\n"
            "Extract the single search term they want to look up in a video catalog "
            "(e.g. a topic name, channel name, or keyword). "
            "If they want everything, reply with: all\n"
            "Reply with only the search term, nothing else. No punctuation."
        )
        resp = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=10,
            temperature=0.0,
        )
        resolved = resp.choices[0].message.content.strip().lower()
        log.debug(f"Metadata query resolved: '{question}' → '{resolved}'")  # text at DEBUG only (issue #17)
        question = resolved
    except Exception as e:
        log.warning(f"Metadata resolution failed, using original query: {e}")

    raw_result = meta_tool.run(question)
    # Pass through as-is — api/service.py detects "METADATA_LIST:<json>" and
    # formats it; plain-text fallbacks are forwarded to the client unchanged.
    return {**state, "answer": raw_result, "rag_response": None}


# ── Ingest node ────────────────────────────────────────────────────────────────

_TECHNICAL_ERRORS = ["Missing environment variable", "Unexpected error"] 

def ingest_node(state: AgentState) -> AgentState:
    """
    Extract the YouTube URL from the user's message, run live_ingest.ingest_url(),
    and return a natural-language status message as the answer.
    While adding videos is off, return the static paused reply instead.
    """
    if not ingest_enabled():
        return {**state, "answer": INGEST_PAUSED_RESPONSE, "rag_response": None}

    raw_message = state["question"]

    # Pull the URL out of the message (user may write "analyse this: <url>")
    url_match = _YT_URL_PATTERN.search(raw_message)
    if not url_match:
        return {
            **state,
            "answer": "I couldn't find a valid YouTube URL in your message. Please paste the full URL.",
            "rag_response": None,
        }

    url = url_match.group(0)
    if not url.startswith("http"):
        url = "https://" + url

    log.info(f"Ingesting URL: {url}")
    result: IngestResult = ingest_url(url)


    if result.already_indexed:
        answer_text = (
            f"I already have **{result.title or result.video_id}** in my knowledge base. "
            "You can ask questions about it now."
        )
    elif result.success:
        answer_text = (
            f"✅ Done! I've added **{result.title}** by {result.channel} to your knowledge base. You can now ask me questions about this video."
        )

    elif result.error and any(result.error.startswith(t) for t in _TECHNICAL_ERRORS):
        answer_text = "❌ Something went wrong while adding that video. Please try again or try a different URL."
    else:
        answer_text = f"❌ {result.error or 'Something went wrong. Please try again.'}"

    return {
        **state,
        "answer":       answer_text,
        "rag_response": None,
        "_last_ingest": result,  # available on state for the caller to inspect
    }


# ── Identity node ──────────────────────────────────────────────────────────────

def identity_node(state: AgentState) -> AgentState:
    """
    Serve the canonical AI-disclosure answer (issue #15).

    Deterministic and LLM-free by design. Identity questions don't match science
    transcripts, so before this branch existed they under-retrieved and hit the
    no-context guard in rag_chain — returning "I don't have information about
    that" *before* the model ever ran, which no prompt wording could fix.
    """
    return {**state, "answer": IDENTITY_RESPONSE, "rag_response": None}


# ── Respond node ───────────────────────────────────────────────────────────────

def respond_node(state: AgentState) -> AgentState:
    """
    Passthrough — answer is already assembled by the routing node.
    Exists as an explicit termination point so the graph topology is clear.
    """
    return state


# ── Graph construction ─────────────────────────────────────────────────────────

def _build_graph() -> Any:
    builder = StateGraph(AgentState)

    builder.add_node("classify_intent", classify_intent)
    builder.add_node("rag",             rag_node)
    builder.add_node("metadata",        metadata_node)
    builder.add_node("ingest",          ingest_node)
    builder.add_node("identity",        identity_node)
    builder.add_node("respond",         respond_node)

    builder.add_edge(START, "classify_intent")
    builder.add_conditional_edges(
        "classify_intent",
        _route_after_classify,
        {"rag": "rag", "metadata": "metadata", "ingest": "ingest", "identity": "identity"},
    )
    builder.add_edge("rag",      "respond")
    builder.add_edge("metadata", "respond")
    builder.add_edge("ingest",   "respond")
    builder.add_edge("identity", "respond")
    builder.add_edge("respond",  END)

    return builder.compile()


# ── Public agent class ─────────────────────────────────────────────────────────

class YouTubeQAAgent:
    """
    One instance per user session. `api/service.py` builds a fresh one per
    request and replays the client-supplied history into its memory.

    Usage:
        agent = YouTubeQAAgent()
        response = agent.chat("What causes black holes?")
        print(response.answer)
        print(response.sources)   # list of source dicts with timestamps
    """

    def __init__(self) -> None:
        self.graph          = _build_graph()
        self.memory         = ConversationMemory(k=5)
        self._last_response: RAGResponse | None = None
        self._last_ingest:   IngestResult | None = None
        self._streamed_chunks: list = []
        self._last_provenance: GenerationProvenance | None = None

    def chat(self, question: str) -> "_ChatResponse":
        """
        Process a user message and return a _ChatResponse.
        Always updates memory regardless of intent.
        """
        history = self.memory.to_history()

        initial_state: AgentState = {
            "messages":     history + [HumanMessage(content=question)],
            "question":     question,
            "intent":       "rag",   # overwritten by classify_intent
            "answer":       "",
            "rag_response": None,
        }

        final_state = self.graph.invoke(initial_state)

        self._last_response = final_state.get("rag_response")
        self._last_ingest   = final_state.get("_last_ingest")
        answer_text         = final_state["answer"]

        grounded = bool(getattr(self._last_response, "grounded", False))
        self._last_provenance = _derive_provenance(final_state["intent"], grounded)

        # Update memory
        self.memory.save_turn(question, answer_text)

        return _ChatResponse(
            answer       = answer_text,
            rag_response = self._last_response,
            ingest_result= self._last_ingest,
            intent       = final_state["intent"],
            provenance   = self._last_provenance,
        )

    def stream_chat(self, question: str):
        """
        Generator yielding answer tokens for the SSE path in api/service.py.
        Only streams for RAG intent; other intents yield the full answer at once.
        Falls back to blocking chat() on any streaming error.

        Yields: str tokens
        """
        self._streamed_chunks = []
        self._last_provenance = None
        history = self.memory.to_history()
        intent  = _classify_intent_fast(question)

        if intent != "rag":
            # Non-RAG intents: run blocking and yield full answer.
            # chat() sets self._last_provenance before returning.
            resp = self.chat(question)
            yield resp.answer
            return

        # Stream RAG answer token by token
        full_answer = ""
        try:
            token_stream, chunks = stream_answer(
                question=        question,
                history=         history,
                multi_namespace= MULTI_NAMESPACE,
            )
            # Provenance is known once retrieval has run (chunks in hand) and is
            # set *before* the first token is yielded, so the SSE layer can emit
            # the provenance frame ahead of the answer tokens.
            self._last_provenance = _derive_provenance("rag", bool(chunks))
            for token in token_stream:
                full_answer += token
                yield token
            self._streamed_chunks = chunks
            if full_answer.startswith("I don't have information"):
                self._streamed_chunks = []
        except Exception as e:
            log.error(f"Streaming failed, falling back to blocking chat(): {e}")
            # Known limitation: the [META] frame has already gone out (the SSE
            # layer emits it before the first token), and this re-run may reach
            # a different outcome — e.g. no_context where the frame said
            # generated. SSE cannot retract a frame, so the emitted provenance
            # can disagree with the answer the client ends up rendering. This
            # is inherent to leading with metadata; the alternative (trailing
            # the frame) costs consumers provenance-from-the-first-byte, which
            # the Art. 50(2) substrate wants. Left as-is deliberately.
            resp = self.chat(question)
            yield resp.answer
            return

        # Update memory with streamed answer
        self.memory.save_turn(question, full_answer)

    def reset(self) -> None:
        """Clear conversation memory. Does not affect Pinecone."""
        self.memory.clear()
        self._last_response = None
        self._last_ingest   = None
        log.info("Conversation memory reset.")

    @property
    def last_sources(self) -> list[dict]:
        """
        Return source chunks from the last RAG answer.

        Each dict has: title, timestamp, link, score, rerank_score, text —
        ``rag_chain.chunks_for_display`` defines that shape and both paths below
        go through it, so a caller never has to ask which one ran. It used to
        return a second, streaming-only shape; see issue #30.

        Checks streaming path (_streamed_chunks) first, then blocking
        path (_last_response). Returns empty list if last intent was
        not RAG or no sources were retrieved.
        """

        if self._streamed_chunks:
            return chunks_for_display(self._streamed_chunks)
        if self._last_response is None:
            return []
        return self._last_response.source_chunks_for_display


# ── Helper: fast intent check without full graph invocation ───────────────────

def _classify_intent_fast(question: str) -> str:
    """Classify without touching the graph — same rules as the node."""
    return _classify(question)


# ── Response dataclass ─────────────────────────────────────────────────────────

from dataclasses import dataclass, field  # noqa: E402


@dataclass
class GenerationProvenance:
    """
    Machine-readable provenance for one answer (EU AI Act Art. 50(2) substrate).

    ``ai_generated`` is True only when the answer text is LLM-generated prose.
    The no-context fallback, the catalog/metadata listing, and ingest status
    messages are assembled by the code path — not the model — so they are
    flagged ``ai_generated=False`` with ``model=None``.

    ``model`` is the runtime generation model id (source of truth: the RAG
    chain's ``GROQ_MODEL``), never hard-coded here.

    ``mode`` discriminates the producing path:
        "generated"  — RAG answer synthesised by the LLM from retrieved chunks
        "no_context" — static "I don't have information…" fallback
        "metadata"   — catalog/listing text from the metadata tool
        "ingest"     — ingest status message
        "static"     — defensive fallback for an unrecognised intent; always
                       ``ai_generated=False``, so a new intent that forgets to
                       register here under-claims rather than over-claims.
    """

    ai_generated: bool
    model:        str | None
    mode:         str


def _derive_provenance(intent: str, grounded: bool) -> GenerationProvenance:
    """Map (intent, grounded) to the answer's generation provenance."""
    if intent == "rag" and grounded:
        return GenerationProvenance(ai_generated=True, model=GROQ_MODEL, mode="generated")
    mode = {
        "rag":      "no_context",
        "metadata": "metadata",
        "ingest":   "ingest",
        "identity": "identity",
    }.get(intent, "static")
    return GenerationProvenance(ai_generated=False, model=None, mode=mode)


@dataclass
class _ChatResponse:
    answer:        str
    intent:        str
    rag_response:  Any | None = None
    ingest_result: Any | None = None
    provenance:    GenerationProvenance | None = None

    @property
    def sources(self) -> list[dict]:
        if self.rag_response is None:
            return []
        return self.rag_response.source_chunks_for_display


# ── CLI interactive loop ───────────────────────────────────────────────────────

def _cli() -> None:
    print("\n🎬 ScienceQ — interactive session")
    print("Commands: 'reset' | 'sources' | 'quit'\n")

    agent = YouTubeQAAgent()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "reset":
            agent.reset()
            print("Bot: Memory cleared.\n")
            continue
        if user_input.lower() == "sources":
            sources = agent.last_sources
            if not sources:
                print("Bot: No RAG sources from the last response.\n")
            else:
                print("Bot: Sources from last answer:")
                for s in sources:
                    print(
                        f"  [{s.get('title', '?')}]  {s.get('timestamp', '?')}"
                        f"  — {s.get('text', '')[:80]}..."
                    )
            print()
            continue

        response = agent.chat(user_input)
        print(f"\nBot: {response.answer}\n")
        if response.intent == "rag" and response.sources:
            titles = list({s.get("title", "?") for s in response.sources})
            print(f"  Sources: {', '.join(titles)}\n")


if __name__ == "__main__":
    _cli()
