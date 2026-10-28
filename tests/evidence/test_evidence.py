"""Evidence agent: fixed pipeline (search -> judge -> cited summary -> cache) and its DAG node."""

from __future__ import annotations

import json

import httpx
import pytest

import dsh_py.evidence.pipeline as ep
import dsh_py.orchestration.planned as hpipe
from dsh_py.orchestration import agents as ha
from dsh_py.engine.agent.loop import LlmResponse
from dsh_py.orchestration.dag import parse_plan
from dsh_py.evidence.cache import EvidenceCache
from dsh_py.evidence.sources import Doc, SourceRefused, fetch, parse_pubmed_xml
from dsh_py.orchestration.planned import RunConfig, agent_problems, run_planned
from dsh_py.engine.session.log import SessionLog
from dsh_py.state import Budget, RunInput, RunState
from dsh_py.engine.tools import ToolRegistry

QUERY = {"signals": ["resting heart rate"], "outcome": "cardiovascular disease", "population": "adults"}
A1 = ("Elevated resting heart rate was associated with a higher risk of cardiovascular disease in adults. "
      "The association was independent of physical activity.")
A2 = "In this cohort, every 10 bpm increase in resting heart rate was linked to higher cardiovascular mortality."
A3 = "Resting heart rate rose after the intervention in a single patient."

PUBMED_XML = f"""<?xml version="1.0"?><PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>111</PMID><Article><ArticleTitle>RHR and CVD: a meta-analysis</ArticleTitle>
<Abstract><AbstractText Label="RESULTS">{A1}</AbstractText></Abstract>
<PublicationTypeList><PublicationType>Meta-Analysis</PublicationType></PublicationTypeList>
<Journal><JournalIssue><PubDate><Year>2020</Year></PubDate></JournalIssue></Journal></Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>222</PMID><Article><ArticleTitle>RHR cohort</ArticleTitle>
<Abstract><AbstractText>{A2}</AbstractText></Abstract>
<PublicationTypeList><PublicationType>Journal Article</PublicationType><PublicationType>Cohort Studies</PublicationType></PublicationTypeList>
<Journal><JournalIssue><PubDate><Year>2018</Year></PubDate></JournalIssue></Journal></Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>333</PMID><Article><ArticleTitle>A case</ArticleTitle>
<Abstract><AbstractText>{A3}</AbstractText></Abstract>
<PublicationTypeList><PublicationType>Case Reports</PublicationType></PublicationTypeList>
<Journal><JournalIssue><PubDate><Year>2021</Year></PubDate></JournalIssue></Journal></Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""


def http_client(requests: list[str]) -> httpx.AsyncClient:
    def handler(req: httpx.Request) -> httpx.Response:
        requests.append(str(req.url))
        if "esearch" in req.url.path:
            return httpx.Response(200, json={"esearchresult": {"idlist": ["111", "222", "333"]}})
        if "efetch" in req.url.path:
            return httpx.Response(200, text=PUBMED_XML)
        return httpx.Response(200, json={"resultList": {"result": []}})     # Europe PMC: nothing new
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def fake_llm(judge: dict[str, dict], summaries: list[str], calls: list[str]):
    """judge: doc id -> assessment; summaries: replies of successive summary calls."""
    async def llm(messages, tools, signal):
        system = messages[0]["content"]
        if system == ep.JUDGE:
            calls.append("judge")
            docs = json.loads(messages[1]["content"][0]["text"])["documents"]
            body = {"assessments": [{"id": d["id"], **judge.get(d["id"], {"relevance": 0, "quote": ""})} for d in docs]}
            text = json.dumps(body)
        else:
            calls.append("summary")
            text = summaries.pop(0)
        return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": text}]})
    return llm


@pytest.fixture(autouse=True)
def no_library(monkeypatch):
    monkeypatch.setattr(ep, "search_guideline_library", lambda q: [])


GOOD_JUDGE = {
    "pmid:111": {"relevance": 5, "quote": "Elevated resting heart rate was associated with a higher risk of cardiovascular disease in adults."},
    "pmid:222": {"relevance": 4, "quote": "every 10 bpm rise in resting heart rate was linked to higher cardiovascular death"},   # paraphrased
    "pmid:333": {"relevance": 5, "quote": "Resting heart rate rose after the intervention in a single patient."},             # case report
}


def test_credibility_is_scored_by_publication_type():
    mk = lambda types, source="PubMed": Doc("x", source, "t", 2020, "u", types, "text")
    assert ep.credibility(mk(["Practice Guideline"])) == 5 and ep.credibility(mk(["Meta-Analysis"])) == 5
    assert ep.credibility(mk(["Journal Article", "Cohort Studies"])) == 3
    assert ep.credibility(mk(["Case Reports"])) == 1 and ep.credibility(mk(["Editorial"])) == 0
    assert ep.credibility(mk([], "Guideline library")) == 5


def test_quote_must_be_verbatim():
    text = "Elevated  resting heart rate was associated\nwith a “higher” risk of disease."
    assert ep.quote_is_verbatim('Elevated resting heart rate was associated with a "higher" risk', text)
    assert not ep.quote_is_verbatim("Higher resting heart rate was associated with a higher risk", text)
    assert not ep.quote_is_verbatim("risk", text)                                  # too short to mean anything


def test_summary_needs_a_citation_on_every_sentence():
    ok = "Higher RHR is linked to CVD [pmid:111]. The link holds after adjustment. [pmid:111]"
    assert ep.check_summary(ok, {"pmid:111"}) == []
    bad = "Higher RHR is linked to CVD [pmid:111]. Exercise lowers it."
    assert any("without a citation" in p for p in ep.check_summary(bad, {"pmid:111"}))
    assert any("not verified" in p for p in ep.check_summary("Claim [pmid:999].", {"pmid:111"}))


async def test_whitelist_is_enforced_in_code():
    async with httpx.AsyncClient() as client:
        with pytest.raises(SourceRefused):
            await fetch(client, "https://example.com/search", {})


def test_parse_pubmed_xml():
    docs = parse_pubmed_xml(PUBMED_XML)
    assert [d.id for d in docs] == ["pmid:111", "pmid:222", "pmid:333"]
    assert docs[0].text.startswith("RESULTS: Elevated") and docs[0].year == 2020 and docs[0].pub_types == ["Meta-Analysis"]


async def test_pipeline_keeps_only_verified_sources_and_caches(tmp_path):
    cache, calls, requests = EvidenceCache(tmp_path / "ev.sqlite"), [], []
    summaries = ["Higher RHR is linked to CVD.",                                    # rejected: no citation
                 "Elevated resting heart rate is associated with higher cardiovascular risk in adults [pmid:111]."]
    async with http_client(requests) as client:
        res = await ep.gather_evidence(QUERY, llm=fake_llm(GOOD_JUDGE, summaries, calls), cache=cache, client=client)
    assert res["status"] == "verified" and [c["id"] for c in res["citations"]] == ["pmid:111"]
    assert res["rejected"] == {"low_credibility": 1, "outcome_not_mentioned": 0, "signal_not_mentioned": 0, "low_relevance": 0,
                               "quote_not_verbatim": 1, "not_assessed": 0}
    assert res["citations"][0]["credibility"] == 5 and "[pmid:111]" in res["summary"]
    assert calls.count("summary") == 2                                              # one rejected, one retry
    assert all("eutils.ncbi.nlm.nih.gov" in u or "ebi.ac.uk" in u for u in requests)

    again = await ep.gather_evidence(QUERY, llm=fake_llm({}, [], calls := []), cache=cache)
    assert again["from_cache"] and again["citations"] == res["citations"] and calls == []


async def test_nothing_passing_the_judge_is_no_verified_evidence(tmp_path):
    cache, calls = EvidenceCache(tmp_path / "ev.sqlite"), []
    async with http_client([]) as client:
        res = await ep.gather_evidence(QUERY, llm=fake_llm({}, [], calls), cache=cache, client=client)
    assert res["status"] == "no_verified_evidence" and res["citations"] == [] and "summary" not in calls
    assert cache.get(res["query"]) is None                                            # non-answers are not cached


def test_plan_rules_require_an_evidence_query():
    task = {"id": "ev", "title": "Evidence", "agent": "evidence_agent", "instructions": "Find evidence.",
            "depends_on": [], "must_report": ["evidence"]}
    assert "evidence_query" in agent_problems(parse_plan(json.dumps({"tasks": [task]}), ha.AGENTS))[0]
    ok = {**task, "evidence_query": QUERY}
    assert agent_problems(parse_plan(json.dumps({"tasks": [ok]}), ha.AGENTS)) == []


async def test_evidence_node_in_the_dag_feeds_children_and_writer(tmp_path, monkeypatch):
    plan = {"tasks": [
        {"id": "ev", "title": "RHR evidence", "agent": "evidence_agent", "instructions": "Literature on RHR and CVD.",
         "depends_on": [], "must_report": ["cited evidence"], "evidence_query": QUERY},
        {"id": "risk", "title": "Risk framing", "agent": "clinical_agent", "instructions": "Frame the risk.",
         "depends_on": ["ev"], "must_report": ["risk framing"]},
    ]}
    seen: dict[str, str] = {}
    judge_calls: list[str] = []
    evidence_llm = fake_llm(GOOD_JUDGE, ["Higher resting heart rate is linked to cardiovascular disease [pmid:111]."], judge_calls)

    async def llm(messages, tools, signal):
        system = messages[0]["content"]
        user = json.dumps(messages[-1]["content"], ensure_ascii=False)
        if system in (ep.JUDGE, ep.SUMMARIZE):
            return await evidence_llm(messages, tools, signal)
        if "All tasks of the validated plan have finished" in system:  # isolated decision writer
            seen["writer"] = user
            text = "A higher resting heart rate is linked to cardiovascular disease [pmid:111]."
        elif "You are the planner" in system:
            return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": json.dumps(plan)}]})
        else:
            seen["risk"] = user
            text = json.dumps({"findings": [{"what": "Risk framing", "result": "elevated"}], "missing": []})
        return LlmResponse(message={"role": "assistant", "content": [{"type": "text", "text": text}]})

    async def jev(state, questions, api_key, **kw):
        return {"answers": {k: {"noul": 0.95} for k in questions}}

    monkeypatch.setattr(hpipe, "jev_decide", jev)
    state = RunState(input=RunInput(task="Is my heart rate a risk?", clock="now", workspace=str(tmp_path),
                                    decision={"tier": "hard"}), budget=Budget(max_llm_calls=40, max_seconds=60))
    async with http_client([]) as client:
        await run_planned(state, level="hard", session=SessionLog(), jev_api_key="k", planner_llm=llm, node_llm=llm, writer_llm=llm,
                       make_registry=lambda tools, node_id, metrics: ToolRegistry(), config=RunConfig(max_parallel=1),
                       evidence_cache=EvidenceCache(tmp_path / "ev.sqlite"), evidence_http=client)
    assert state.ok, state.failure
    assert state.nodes["ev"].status == "done" and state.nodes["ev"].evidence["status"] == "verified"
    assert state.nodes["ev"].evidence["citations"][0]["id"] == "pmid:111"
    assert "pmid:111" in seen["risk"] and "pmid:111" in seen["writer"]               # child and writer get it
    assert state.plan.nodes[0]["evidence_query"] == QUERY and state.plan.nodes[0]["agent"] == "evidence_agent"


def test_documents_must_mention_the_phrase():
    doc = Doc("pmid:9", "PubMed", "Daily steps and depression", 2024, "u", ["Meta-Analysis"],
              "Higher daily step counts were associated with fewer depressive symptoms.")
    assert not ep.mentions(doc, "cardiovascular disease")
    assert ep.mentions(doc, "depression")
    assert ep.mentions(doc, "daily steps") and not ep.mentions(doc, "obesity")


async def test_failed_summary_is_returned_but_not_cached(tmp_path):
    cache, calls = EvidenceCache(tmp_path / "ev.sqlite"), []
    async with http_client([]) as client:
        res = await ep.gather_evidence(QUERY, llm=fake_llm(GOOD_JUDGE, ["No citation.", "Still none."], calls),
                                       cache=cache, client=client)
    assert res["status"] == "verified" and res["summary"] == "" and res["summary_error"]
    assert cache.get(res["query"]) is None
