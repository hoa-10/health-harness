"""Trusted literature sources for the evidence pipeline: PubMed (NCBI E-utilities),
Europe PMC (REST) and a pinned library of key guidelines.

Every request goes through `fetch`, which refuses any host outside ALLOWED_HOSTS:
the whitelist is enforced in code at search time, not left to a prompt.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

ALLOWED_HOSTS = frozenset({"api.tavily.com", "eutils.ncbi.nlm.nih.gov", "www.ebi.ac.uk"})
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
GUIDELINES_FILE = Path(__file__).with_name("guidelines.json")


@dataclass
class Query:
    signals: list[str]
    outcome: str
    population: str = "adults"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Query":
        signals = d.get("signals") or []
        if isinstance(signals, str):
            signals = [signals]
        def one(v: Any) -> str:   # models sometimes send ["phrase"] for a single phrase
            return str((v[0] if v else "") if isinstance(v, list) else (v or "")).strip()
        outcome = one(d.get("outcome"))
        # a signal equal to the outcome would turn the OR of signals into a search for the outcome alone
        q = cls([str(s).strip() for s in signals if str(s).strip() and str(s).strip().lower() != outcome.lower()],
                outcome, one(d.get("population")) or "adults")
        if not q.signals or not q.outcome:
            raise ValueError("evidence_query needs non-empty `signals` and `outcome`")
        return q

    def as_dict(self) -> dict[str, Any]:
        return {"signals": self.signals, "outcome": self.outcome, "population": self.population}


@dataclass
class Doc:
    id: str                    # "pmid:123", "pmc:...", "guideline:who-pa-2020"
    source: str                # PubMed | Europe PMC | Guideline library
    title: str
    year: int | None
    url: str
    pub_types: list[str] = field(default_factory=list)
    text: str = ""             # the source text quotes are verified against (abstract / excerpt)
    org: str | None = None     # issuing body, for guideline-library entries


class SourceRefused(RuntimeError):
    """A request to a host outside the whitelist."""


async def fetch(client: httpx.AsyncClient, url: str, params: dict[str, Any]) -> httpx.Response:
    host = urlparse(url).hostname
    if host not in ALLOWED_HOSTS:
        raise SourceRefused(f"host {host!r} is not in the evidence whitelist")
    resp = await client.get(url, params=params)
    resp.raise_for_status()
    return resp


async def fetch_post(client: httpx.AsyncClient, url: str, json_data: dict[str, Any]) -> httpx.Response:
    host = urlparse(url).hostname
    if host not in ALLOWED_HOSTS:
        raise SourceRefused(f"host {host!r} is not in the evidence whitelist")
    resp = await client.post(url, json=json_data)
    resp.raise_for_status()
    return resp


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def _population_term(population: str) -> str:
    p = population.lower()
    if "older" in p or "elderly" in p or "aged" in p:
        return " AND aged[mh]"
    if "adult" in p:
        return " AND adult[mh]"
    return ""


def pubmed_term(q: Query) -> str:
    # [tiab]: signal and outcome must appear in the title/abstract, not via broad MeSH expansion.
    signals = " OR ".join(f'"{s}"[tiab]' for s in q.signals)
    designs = ("meta-analysis[pt] OR systematic review[pt] OR practice guideline[pt] OR guideline[pt] "
               "OR randomized controlled trial[pt] OR cohort studies[mh]")
    return (f'({signals}) AND ("{q.outcome}"[tiab]) AND ({designs}) AND humans[mh] AND english[la]'
            + _population_term(q.population))


def _ncbi_params(extra: dict[str, Any]) -> dict[str, Any]:
    params = {"tool": "dsh_py", **extra}
    if key := os.environ.get("NCBI_API_KEY"):
        params["api_key"] = key
    if email := os.environ.get("NCBI_EMAIL"):
        params["email"] = email
    return params


def parse_pubmed_xml(xml_text: str) -> list[Doc]:
    docs = []
    for art in ET.fromstring(xml_text).iter("PubmedArticle"):
        pmid = art.findtext(".//PMID") or ""
        title = _clean("".join(art.find(".//ArticleTitle").itertext())) if art.find(".//ArticleTitle") is not None else ""
        parts = []
        for node in art.iter("AbstractText"):
            label = node.get("Label")
            body = _clean("".join(node.itertext()))
            parts.append(f"{label}: {body}" if label else body)
        year = art.findtext(".//PubDate/Year") or (art.findtext(".//PubDate/MedlineDate") or "")[:4]
        types = [_clean(t.text or "") for t in art.iter("PublicationType")]
        if pmid and parts:
            docs.append(Doc(f"pmid:{pmid}", "PubMed", title, int(year) if year.isdigit() else None,
                            f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/", types, " ".join(parts)))
    return docs


async def search_pubmed(client: httpx.AsyncClient, q: Query, retmax: int = 8) -> list[Doc]:
    found = await fetch(client, f"{EUTILS}/esearch.fcgi",
                        _ncbi_params({"db": "pubmed", "retmode": "json", "retmax": retmax,
                                      "sort": "relevance", "term": pubmed_term(q)}))
    ids = found.json().get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []
    abstracts = await fetch(client, f"{EUTILS}/efetch.fcgi",
                            _ncbi_params({"db": "pubmed", "retmode": "xml", "rettype": "abstract", "id": ",".join(ids)}))
    return parse_pubmed_xml(abstracts.text)


async def search_europe_pmc(client: httpx.AsyncClient, q: Query, page_size: int = 6) -> list[Doc]:
    def field(phrase: str) -> str:
        return f'(TITLE:"{phrase}" OR ABSTRACT:"{phrase}")'
    signals = " OR ".join(field(s) for s in q.signals)
    query = (f'({signals}) AND {field(q.outcome)} AND '
             f'(PUB_TYPE:"review" OR PUB_TYPE:"meta-analysis" OR PUB_TYPE:"guideline")')
    resp = await fetch(client, EUROPE_PMC, {"query": query, "format": "json", "resultType": "core", "pageSize": page_size})
    docs = []
    for r in resp.json().get("resultList", {}).get("result", []):
        text = _clean(r.get("abstractText", ""))
        if not text:
            continue
        pmid = r.get("pmid")
        doc_id = f"pmid:{pmid}" if pmid else f"epmc:{r.get('source', 'X')}-{r.get('id')}"
        url = f"https://europepmc.org/article/{r.get('source', 'MED')}/{r.get('id')}"
        year = r.get("pubYear")
        docs.append(Doc(doc_id, "Europe PMC", _clean(r.get("title", "")), int(year) if str(year).isdigit() else None,
                        url, list((r.get("pubTypeList") or {}).get("pubType", [])), text))
    return docs


def search_guideline_library(q: Query, path: Path = GUIDELINES_FILE) -> list[Doc]:
    """Pinned key guidelines whose topics overlap the query. Their text was fetched
    verbatim from the source API (see guidelines.json `_how`), never typed by hand."""
    if not path.exists():
        return []
    terms = {w for s in (*q.signals, q.outcome) for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2}
    docs = []
    for g in json.loads(path.read_text(encoding="utf-8")).get("guidelines", []):
        topics = {w for t in g.get("topics", []) for w in re.findall(r"[a-z0-9]+", t.lower())}
        if terms & topics:
            docs.append(Doc(g["id"], "Guideline library", g["title"], g.get("year"), g["url"],
                            ["Practice Guideline"], g["text"], g.get("org")))
    return docs


def tavily_query(q: Query) -> str:
    """Natural clinical query formatted for Tavily AI Web Search."""
    signals = " ".join(q.signals)
    return f"{signals} {q.outcome} {q.population} clinical guidelines systematic review meta-analysis trial"


def infer_pub_types(url: str, title: str, text: str) -> list[str]:
    """Infer publication types and credibility basis from web page metadata and content."""
    combined = f"{title} {text}".lower()
    types: list[str] = []

    # 1. Study design / publication type patterns
    if any(k in combined for k in ("guideline", "practice guideline", "consensus recommendation", "clinical guidance")):
        types.append("Practice Guideline")
    if "meta-analysis" in combined or "meta analysis" in combined:
        types.append("Meta-Analysis")
    if "systematic review" in combined:
        types.append("Systematic Review")
    if any(k in combined for k in ("randomized controlled trial", "clinical trial", "randomized trial")):
        types.append("Randomized Controlled Trial")
    if any(k in combined for k in ("cohort study", "cohort studies", "longitudinal study", "observational study")):
        types.append("Cohort Studies")
    if "review" in combined:
        types.append("Review")

    # 2. Authority Domain Mapping
    domain = (urlparse(url).hostname or "").lower()
    if any(h in domain for h in ("who.int", "cdc.gov", "nice.org.uk", "escardio.org", "diabetes.org", "heart.org")):
        if "Practice Guideline" not in types:
            types.append("Practice Guideline")
    elif any(h in domain for h in ("nih.gov", "ncbi.nlm.nih.gov", "cochranelibrary.com", "thelancet.com", "nejm.org", "bmj.com", "nature.com", "jamanetwork.com")):
        if not types:
            types.append("Review")
    elif any(h in domain for h in ("mayoclinic.org", "clevelandclinic.org", "hopkinsmedicine.org", "nhs.uk")):
        if not types:
            types.append("Clinical Review")

    return types or ["Journal Article"]


async def search_tavily(client: httpx.AsyncClient, q: Query, max_results: int = 10) -> list[Doc]:
    """Search clinical literature and medical guidelines using Tavily AI Search API."""
    api_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY environment variable is not set. Tavily web search requires an API key.")

    payload = {
        "api_key": api_key,
        "query": tavily_query(q),
        "search_depth": "advanced",
        "include_answer": False,
        "include_raw_content": False,
        "max_results": max_results,
    }
    resp = await fetch_post(client, TAVILY_SEARCH_URL, payload)
    results = resp.json().get("results", [])
    docs: list[Doc] = []
    for r in results:
        text = _clean(r.get("content", ""))
        title = _clean(r.get("title", ""))
        url = r.get("url", "")
        if not text or not title:
            continue

        # Generate stable, conformant doc id matching [a-z]+:[^\]\s]+
        if pmid_match := re.search(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d+)", url):
            doc_id = f"pmid:{pmid_match.group(1)}"
        else:
            url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
            doc_id = f"web:{url_hash}"

        # Extract publication year if present in url, title or content
        year_match = re.search(r"\b(20[12][0-9]|199[0-9])\b", f"{url} {title} {text[:200]}")
        year = int(year_match.group(1)) if year_match else None

        pub_types = infer_pub_types(url, title, text)
        docs.append(Doc(doc_id, "Tavily Web Search", title, year, url, pub_types, text))

    return docs

