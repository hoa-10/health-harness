"""The evidence agent's fixed pipeline (same steps, same order, every time):

    0. cache    normalised query -> verified result kept across runs
    1. search   whitelisted sources only: PubMed, Europe PMC, pinned guideline library
    2. judge    credibility by code (publication type); relevance + a supporting quote by
                one model; code verifies the quote verbatim; keep the top 5 by credibility x relevance
    3. summary  one model writes 3-5 sentences citing every statement; code checks the citations
    4. store    verified results go back into the cache

If no document passes the judge the result is `no_verified_evidence`, never a guess.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from dsh_py.engine.agent.loop import LlmCallable
from dsh_py.evidence.cache import EvidenceCache
from dsh_py.evidence.sources import (
    Doc,
    Query,
    search_europe_pmc,
    search_guideline_library,
    search_pubmed,
    search_tavily,
)
from dsh_py.prompts import load

JUDGE = load("evidence/judge")
SUMMARIZE = """You write a short evidence summary for one question about a health signal, an outcome and a population, using ONLY the verified sources given (each with an id, its type, and a verbatim supporting quote).

Rules:
- Three to five sentences in English.
- Every sentence ends with the id(s) of the source(s) it rests on, in square brackets, e.g. [pmid:12345678] or [guideline:who-physical-activity-2020]. Use only ids from the list; never cite anything else.
- State population-level associations and guideline recommendations; do not diagnose, predict an individual's outcome, or recommend treatment.
- Prefer guidelines and meta-analyses; if sources disagree, say so.

Reply with the summary text only."""

# Publication type -> credibility (first match wins). Scored by code so it is auditable
# and identical across runs; the model never rates credibility.
CREDIBILITY: list[tuple[str, int]] = [
    ("guideline", 5), ("consensus", 5), ("meta-analysis", 5), ("systematic review", 5),
    ("randomized controlled trial", 4), ("clinical trial", 4),
    ("cohort", 3), ("observational study", 3), ("multicenter study", 3), ("comparative study", 3), ("review", 3),
    ("case report", 1), ("preprint", 1),
    ("editorial", 0), ("comment", 0), ("letter", 0), ("news", 0),
]
DEFAULT_CREDIBILITY = 2      # an untyped journal article


@dataclass
class EvidenceConfig:
    max_docs: int = 15
    top_k: int = 5
    min_credibility: int = 3
    min_relevance: int = 3
    judge_batch: int = 4
    http_timeout: float = 10.0


def credibility_basis(doc: Doc) -> tuple[int, str]:
    """(score, the publication type that decided it)."""
    if doc.source == "Guideline library":
        return 5, f"Guideline ({doc.org})" if doc.org else "Guideline"
    for key, score in CREDIBILITY:
        for t in doc.pub_types:
            if key in t.lower():
                return score, t
    return DEFAULT_CREDIBILITY, (doc.pub_types or ["Journal Article"])[0]


def credibility(doc: Doc) -> int:
    return credibility_basis(doc)[0]


_STOP = {"disease", "risk", "with", "and", "the", "for", "adults", "adult", "health", "outcome", "outcomes"}


def mentions(doc: Doc, phrase: str) -> bool:
    """Code-side relevance floor: the document names the phrase (its distinctive words)."""
    words = [w for w in re.findall(r"[a-z0-9]+", phrase.lower()) if len(w) > 3 and w not in _STOP] \
        or re.findall(r"[a-z0-9]+", phrase.lower())
    text = f"{doc.title} {doc.text}".lower()
    return all(w[:6] in text for w in words)


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"}))
    return re.sub(r"\s+", " ", text).strip()


def quote_is_verbatim(quote: str, text: str, min_len: int = 20) -> bool:
    q = _norm(quote).strip(" \"'")
    return len(q) >= min_len and q in _norm(text)


_CITE = re.compile(r"\[([a-z]+:[^\]\s]+)\]")


def check_summary(summary: str, allowed_ids: set[str]) -> list[str]:
    """Problems with a summary: a sentence without a citation, or an unknown id."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", summary.strip()) if p.strip()]
    sentences: list[str] = []
    for p in parts:   # a citation that follows the full stop belongs to the previous sentence
        if p.startswith("[") and sentences:
            sentences[-1] += " " + p
        else:
            sentences.append(p)
    problems = []
    if not 1 <= len(sentences) <= 6:
        problems.append(f"write three to five sentences (got {len(sentences)})")
    for s in sentences:
        if not _CITE.search(s):
            problems.append(f"sentence without a citation: {s[:80]!r}")
    unknown = sorted(set(_CITE.findall(summary)) - allowed_ids)
    if unknown:
        problems.append(f"cites ids that are not verified sources: {unknown}")
    return problems


async def _ask(llm: LlmCallable, system: str, user: str) -> str:
    response = await llm([{"role": "system", "content": system},
                          {"role": "user", "content": [{"type": "text", "text": user}]}], [], asyncio.Event())
    return "".join(b.get("text", "") for b in response.message.get("content", [])
                   if isinstance(b, dict) and b.get("type") == "text")


def _last_json(text: str, key: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    for i in range(len(text) - 1, -1, -1):
        if text[i] == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and key in obj:
                return obj
    return None


async def gather_evidence(
    query: dict[str, Any],
    *,
    llm: LlmCallable,
    cache: EvidenceCache | None = None,
    client: httpx.AsyncClient | None = None,
    config: EvidenceConfig | None = None,
    trace: Callable[..., None] = lambda stage, **data: None,
) -> dict[str, Any]:
    """Run the fixed pipeline for one query. Raises ValueError for a malformed query;
    every other outcome is a result dict with status `verified` or `no_verified_evidence`."""
    cfg = config or EvidenceConfig()
    q = Query.from_dict(query)
    qd = q.as_dict()
    if cache and (hit := cache.get(qd)):
        trace("evidence/cache-hit", query=qd)
        return {**hit, "from_cache": True}

    # 1. search (whitelisted sources only; a failing source is recorded, not fatal)
    owns = client is None
    client = client or httpx.AsyncClient(timeout=cfg.http_timeout)
    try:
        if os.environ.get("TAVILY_API_KEY"):
            found = await asyncio.gather(search_tavily(client, q, max_results=cfg.max_docs), return_exceptions=True)
            source_names = ("tavily",)
        else:
            found = await asyncio.gather(search_pubmed(client, q), search_europe_pmc(client, q), return_exceptions=True)
            source_names = ("pubmed", "europe_pmc")
    finally:
        if owns:
            await client.aclose()
    source_errors = {name: f"{type(r).__name__}: {r}" for name, r in zip(source_names, found)
                     if isinstance(r, BaseException)}
    docs: dict[str, Doc] = {}
    titles: set[str] = set()
    for doc in [*search_guideline_library(q), *(d for r in found if not isinstance(r, BaseException) for d in r)]:
        key = re.sub(r"\W", "", doc.title.lower())
        if doc.id not in docs and key not in titles:
            docs[doc.id] = doc
            titles.add(key)
    pool = sorted(docs.values(), key=lambda d: (-credibility(d), -(d.year or 0)))[:cfg.max_docs]
    trace("evidence/searched", query=qd, documents=len(pool), ids=[d.id for d in pool], source_errors=source_errors)
    base = {"query": qd, "from_cache": False, "screened": len(pool), "source_errors": source_errors}
    if not pool:
        return {**base, "status": "no_verified_evidence", "reason": "no documents found in the trusted sources",
                "summary": "", "citations": []}

    # 2. judge: relevance + quote by the model, credibility + verbatim check by code
    async def judge(batch: list[Doc]) -> dict[str, dict[str, Any]]:
        payload = {"question": qd, "documents": [{"id": d.id, "title": d.title, "type": d.pub_types[:3],
                                                  "text": d.text[:3000]} for d in batch]}
        reply = _last_json(await _ask(llm, JUDGE, json.dumps(payload, ensure_ascii=False)), "assessments") or {}
        return {a.get("id"): a for a in reply.get("assessments", []) if isinstance(a, dict)}

    batches = [pool[i:i + cfg.judge_batch] for i in range(0, len(pool), cfg.judge_batch)]
    assessments: dict[str, dict[str, Any]] = {}
    for result in await asyncio.gather(*(judge(b) for b in batches)):
        assessments.update(result)
    kept, rejected = [], {"low_credibility": 0, "outcome_not_mentioned": 0, "signal_not_mentioned": 0, "low_relevance": 0,
                          "quote_not_verbatim": 0, "not_assessed": 0}
    for doc in pool:
        a, (cred, basis) = assessments.get(doc.id), credibility_basis(doc)
        if a is None:
            rejected["not_assessed"] += 1
            continue
        try:
            rel = max(0, min(5, int(a.get("relevance", 0))))
        except (TypeError, ValueError):
            rel = 0
        quote = str(a.get("quote") or "")
        if cred < cfg.min_credibility:
            rejected["low_credibility"] += 1
        elif not mentions(doc, q.outcome):
            rejected["outcome_not_mentioned"] += 1
        elif doc.source != "Guideline library" and not any(mentions(doc, s) for s in q.signals):
            rejected["signal_not_mentioned"] += 1
        elif rel < cfg.min_relevance:
            rejected["low_relevance"] += 1
        elif not quote_is_verbatim(quote, doc.text):
            rejected["quote_not_verbatim"] += 1
        else:
            kept.append({"id": doc.id, "source": doc.source, "org": doc.org, "title": doc.title, "year": doc.year,
                         "url": doc.url, "pub_type": basis,
                         "credibility": cred, "relevance": rel, "quote": _norm(quote).strip(" \"'")})
    kept.sort(key=lambda c: (-c["credibility"] * c["relevance"], -(c["year"] or 0)))
    top = kept[:cfg.top_k]
    trace("evidence/judged", kept=len(kept), top=[c["id"] for c in top], rejected=rejected)
    base["rejected"] = rejected
    if not top:
        return {**base, "status": "no_verified_evidence", "reason": "no document passed the judge",
                "summary": "", "citations": []}

    # 3. summary with a citation on every sentence (code-checked, one retry)
    sources = json.dumps([{k: c[k] for k in ("id", "title", "year", "pub_type", "quote")} for c in top], ensure_ascii=False)
    prompt = f"Question: {json.dumps(qd)}\n\nVerified sources:\n{sources}"
    summary, problems = "", []
    for _ in range(2):
        summary = (await _ask(llm, SUMMARIZE, prompt)).strip()
        problems = check_summary(summary, {c["id"] for c in top})
        if not problems:
            break
        prompt += "\n\nYour previous summary was rejected:\n" + "\n".join(f"- {p}" for p in problems)
    result = {**base, "status": "verified", "summary": summary if not problems else "", "citations": top}
    if problems:
        result["summary_error"] = problems
    elif cache:   # only complete results are cached, so a failed summary is retried next time
        cache.put(qd, result)
    return result


def evidence_record(result: dict[str, Any]) -> dict[str, Any]:
    """The slice of a result handed to downstream nodes and the writer."""
    return {"status": result["status"], "query": result["query"], "summary": result.get("summary", ""),
            "citations": [{k: c.get(k) for k in ("id", "title", "year", "pub_type", "org", "url", "quote")}
                          for c in result.get("citations", [])],
            **({"reason": result["reason"]} if "reason" in result else {})}
