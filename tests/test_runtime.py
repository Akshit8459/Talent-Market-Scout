"""No external providers or credentials required."""
import os
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage
import httpx
import pytest

from scout import config, local
from scout.graph import (run_scout, _decode_tool_content, collect_search_results_node,
                         route_after_fetch, broaden_search_node, route_into_analysis)
from scout.nodes import fetcher, intake, planner, analyzer
from scout.offline import FixtureModel
from scout.state import ParsedIntent, SearchPlan
from scout.tools import adzuna, addons


def test_runtime_launch_reuse_shutdown(tmp_path, monkeypatch):
    import langchain_openai
    model = tmp_path / local.MODEL
    model.touch()
    binary = tmp_path / "llama-server.exe"
    binary.touch()
    monkeypatch.setattr(local, "HOME", tmp_path)
    monkeypatch.setattr(local, "SERVER", binary)
    monkeypatch.setattr(local, "_client", None)
    monkeypatch.setattr(local, "_process", None)
    process = MagicMock()
    process.poll.return_value = None
    spawn = MagicMock(return_value=process)
    monkeypatch.setattr(local.subprocess, "Popen", spawn)
    monkeypatch.setattr(local.subprocess, "CREATE_NO_WINDOW", 0, raising=False)
    monkeypatch.setattr(local.atexit, "register", MagicMock())
    monkeypatch.setattr(local.time, "sleep", lambda _: None)
    monkeypatch.setenv("ADZUNA_APP_KEY","test-secret")
    http = MagicMock()
    http.return_value.__enter__.return_value.get.side_effect = [
        httpx.ConnectError("starting"), SimpleNamespace(is_success=True)]
    monkeypatch.setattr(local.httpx, "Client", http)
    monkeypatch.setattr(langchain_openai, "ChatOpenAI", MagicMock())
    client = local.get_local_llm()
    assert local.get_local_llm() is client
    spawn.assert_called_once()
    assert "ADZUNA_APP_KEY" not in spawn.call_args.kwargs["env"]
    assert "127.0.0.1" in spawn.call_args.args[0]
    local._stop(process)
    process.terminate.assert_called_once()
    process.poll.return_value = 1
    with pytest.raises(RuntimeError):
        local.get_local_llm()
    monkeypatch.setattr(local, "SERVER", tmp_path/"missing")
    with pytest.raises(ValueError):
        local.get_local_llm()


@pytest.mark.parametrize("provider", ["gemini","openai","invalid","local"])
def test_no_cloud_fallback(monkeypatch,provider):
    monkeypatch.setattr(config,"OFFLINE_MODE",False)
    monkeypatch.setattr(config,"LLM_PROVIDER",provider)
    monkeypatch.setattr(config,"OPENAI_API_KEY","")
    monkeypatch.setattr(config,"GEMINI_API_KEY","")
    if provider == "local":
        monkeypatch.setattr(local, "get_local_llm", lambda:"local")
        assert config.get_llm()=="local"
    else:
        with pytest.raises(ValueError):
            config.get_llm()


def test_tool_message_recovery_and_guards():
    assert _decode_tool_content({"a":1}) == {"a":1}
    assert _decode_tool_content([dict(type="text",text='{"count":3}')]) == {"count":3}
    for value in [None,"oops","[]"]:
        assert _decode_tool_content(value) is None
    assert collect_search_results_node({}) == {}
    msgs=[AIMessage(content="",tool_calls=[dict(id="a",name="search_jobs",args={})]),
          AIMessage(content="skip"),
          ToolMessage(content="bad",tool_call_id="a"),
          ToolMessage(content='{"http_requests_used":"bad","status":"budget_exhausted"}',tool_call_id="a")]
    output=collect_search_results_node({"messages":msgs})
    assert output["api_error"] and output["search_exhausted"]
    assert route_after_fetch({})=="normalize"
    assert broaden_search_node(dict(broadening_attempt=2))["search_exhausted"]
    assert route_into_analysis({"http_requests_used":8})=="empty_evidence"
    with pytest.raises(ValueError):
        run_scout("role",thread_id="  ")


def test_live_style_multi_source_graph(monkeypatch):
    from datetime import datetime,timezone
    from scout.nodes import brief_generator
    now=datetime.now(timezone.utc).isoformat()
    for module in (config,fetcher,brief_generator):
        monkeypatch.setattr(module,"OFFLINE_MODE",False)
    for module in (planner,fetcher,analyzer,intake):
        monkeypatch.setattr(module,"get_llm", FixtureModel)
    monkeypatch.setattr(brief_generator,"get_llm",lambda:None)
    monkeypatch.setattr(config,"ADZUNA_APP_ID","test")
    monkeypatch.setattr(config,"ADZUNA_APP_KEY","test")
    monkeypatch.setattr(config,"ADDONS",{"greenhouse","jobicy","himalayas"})
    monkeypatch.setattr(config,"GREENHOUSE_BOARDS",("example",))
    old=FixtureModel.invoke
    def invoke(self,messages):
        response=old(self,messages)
        if isinstance(response,ParsedIntent):
            response.work_mode="remote"
        return response
    monkeypatch.setattr(FixtureModel,"invoke",invoke)
    def primary(**kwargs):
        used=adzuna._consume_budget(kwargs["thread_id"])
        return [dict(id=str(i),title="Data Analyst",company=f"Primary {i}",location="Bangalore",
                     description="Required skills include Python.",work_mode="remote",
                     redirect_url=f"https://example.org/{i}") for i in range(15)],used
    monkeypatch.setattr(adzuna,"_call_adzuna_api",primary)
    def get(url,**kwargs):
        company=url.split("/")[2]
        job=dict(id=42, companyName=company,company_name=company, title="Data Analyst",
                 jobTitle="Data Analyst", location={"name":"Bangalore"}, jobGeo="India",
                 url="https://example.org/jobicy",guid="https://example.org/himalayas",
                 absolute_url="https://example.org/greenhouse", first_published=now,pubDate=now,
                 content="Remote. Required skills include Python.", description="Python",jobDescription="Python")
        return httpx.Response(200,json={"jobs":[job]},request=httpx.Request("GET",url))
    monkeypatch.setattr(addons.httpx,"get",get)
    result=run_scout("Data Analyst, Bangalore",thread_id=uuid4().hex)
    notes=result["market_brief"].run_notes
    assert notes.http_requests_used == 4
    assert len(notes.source_counts)==4
    assert result["market_brief"].total_postings==18
    assert sum(row["unique"] for row in notes.source_counts.values())==18


def test_local_inference_and_bounded_search(monkeypatch):
    model=MagicMock()
    mock=model.with_structured_output.return_value.with_retry.return_value.invoke
    monkeypatch.setattr(intake, "get_llm",lambda:model)
    monkeypatch.setattr(intake, "LOCAL", True)
    mock.return_value={}
    with pytest.raises(ValueError):
        intake.intake_node({"raw_request":"test"})
    mock.return_value=dict(role="Designer",location="Bangalore",is_ambiguous=False,target_currency="")
    state=intake.intake_node({"raw_request":"Designer, Bangalore"})
    assert state["parsed_intent"].target_currency=="INR"
    mock.return_value.update(location="", target_currency="USD")
    saved = {"preferences": {"location": "Bangalore"}, "raw_request": "Designer"}
    assert intake.intake_node(saved)["parsed_intent"].target_currency == "INR"
    saved["raw_request"] += " in USD"
    assert intake.intake_node(saved)["parsed_intent"].target_currency == "USD"
    monkeypatch.setattr(planner,"LOCAL",True)
    state.update(planner.plan_search_node(state))
    monkeypatch.setattr(fetcher,"get_llm",lambda:model)
    monkeypatch.setattr(fetcher,"LOCAL",True)
    monkeypatch.setattr(fetcher,"OFFLINE_MODE",False)
    args=dict(what="Designer",where="Bangalore",country="in",page=1,days_back=30)
    calls=[dict(name="search_jobs",id=str(i),args={**args,"page":i}) for i in range(1,6)]
    response=model.bind_tools.return_value.invoke
    response.return_value=AIMessage(content="",tool_calls=calls[:1])
    first=fetcher.fetch_agent_node(state)["messages"][0]
    state["messages"]=[first,ToolMessage(content="malformed",tool_call_id="1")]
    response.return_value=AIMessage(content="",tool_calls=calls)
    more=fetcher.fetch_agent_node(state)["messages"][0]
    assert [c["args"]["page"] for c in more.tool_calls] == [2,3]
    state["messages"] += [more,ToolMessage(content="{}",tool_call_id="2")]
    assert not fetcher.fetch_agent_node(state)["messages"][0].tool_calls
    response.return_value="bad"
    with pytest.raises(TypeError):
        fetcher.fetch_agent_node({"search_plan":state["search_plan"]})
    with pytest.raises(ValueError):
        fetcher.fetch_agent_node({})
