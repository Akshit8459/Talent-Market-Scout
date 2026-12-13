from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from uuid import uuid4

import httpx
import pytest
from tenacity import wait_none

from scout import config
from scout.tools import adzuna


def test_concurrent_hard_cap():
    thread = uuid4().hex
    def call(i):
        return adzuna.search_jobs.func("Data Analyst", "Bangalore", thread_id=thread)["status"]
    with ThreadPoolExecutor(max_workers=12) as pool:
        statuses = list(pool.map(call, range(18)))
    assert statuses.count("ok") == 8
    assert statuses.count("budget_exhausted") == 10
    assert adzuna.get_http_requests_used(thread) == 8


@pytest.mark.parametrize("status,calls", [(429, 3), ("timeout", 3), (401, 1), (403, 1), (500, 1), (200, 1)])
def test_transport_failures(monkeypatch, status, calls):
    monkeypatch.setattr(config, "OFFLINE_MODE", False)
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "fake")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "fake")
    monkeypatch.setattr(adzuna._call_adzuna_api.retry, "wait", wait_none())
    with patch.object(adzuna.httpx, "Client") as client:
        get = client.return_value.__enter__.return_value.get
        if status == "timeout":
            get.side_effect = httpx.ReadTimeout("timeout")
        else:
            get.return_value = httpx.Response(status, json={}, request=httpx.Request("GET", "https://example.com"))
        result = adzuna.search_jobs.func("role", "city", thread_id=uuid4().hex)
        assert result["status"] == "error"
        assert result["http_requests_used"] == get.call_count == calls


def test_cumulative_live_limit(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("ADZUNA_TOTAL_LIMIT", "2")
    monkeypatch.setattr(config, "OFFLINE_MODE", False)
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "fake")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", "fake")
    monkeypatch.setattr(adzuna._call_adzuna_api.retry, "wait", wait_none())
    with patch.object(adzuna.httpx, "Client") as client:
        get = client.return_value.__enter__.return_value.get
        get.side_effect = httpx.ReadTimeout("timeout")
        for expected in (2, 0):
            result = adzuna.search_jobs.func("role", "city", thread_id=uuid4().hex)
            assert result["status"] == "budget_exhausted"
            assert result["http_requests_used"] == expected
        assert get.call_count == 2
    monkeypatch.setenv("ADZUNA_TOTAL_LIMIT", "invalid")
    with pytest.raises(adzuna.BudgetExhaustedError):
        adzuna._reserve_live_attempt()


def test_parallel_live_limit(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("ADZUNA_TOTAL_LIMIT", "12")
    def reserve(_):
        try:
            adzuna._reserve_live_attempt()
            return True
        except adzuna.BudgetExhaustedError:
            return False
    with ThreadPoolExecutor(max_workers=12) as pool:
        assert sum(pool.map(reserve, range(30))) == 12
    assert adzuna.remaining_local_calls() == 0


def test_cached_results_are_independent_and_expire(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("ADZUNA_TOTAL_LIMIT", "3")
    monkeypatch.setenv("ADZUNA_CACHE_SECONDS", "60")
    monkeypatch.setattr(config, "OFFLINE_MODE", False)
    monkeypatch.setattr(config, "ADZUNA_APP_ID", "fake")
    monkeypatch.setattr(config, "ADZUNA_APP_KEY", uuid4().hex)
    with patch.object(adzuna.httpx, "Client") as client:
        get = client.return_value.__enter__.return_value.get
        get.return_value = httpx.Response(200, json={"results": [{"title": "Nurse"}]},
                                         request=httpx.Request("GET", "https://example.com"))
        def search(page=1):
            return adzuna.search_jobs.func("Nurse", "Boston", page=page, thread_id=uuid4().hex)
        search()["postings"][0]["title"] = "changed"
        hit = search()
        assert hit["cached"] and hit["postings"][0]["title"] == "Nurse"
        assert hit["http_requests_used"] == 0 and adzuna.remaining_local_calls() == 2
        search(2)
        with patch.object(adzuna, "time") as clock:
            clock.monotonic.return_value = 1e15
            search()
        assert get.call_count == 3 and adzuna.remaining_local_calls() == 0
