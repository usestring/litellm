import json
from collections.abc import Iterator
from typing import Final

import openai
import pytest
import respx

import litellm
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.llms.usestring.search.transformation import StringSearchConfig

STRING_SEARCH_URL: Final = "https://request.usestring.ai/v1/search"


@pytest.fixture(autouse=True)
def string_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("STRING_API_KEY", raising=False)
    monkeypatch.delenv("STRING_API_BASE", raising=False)
    monkeypatch.setattr(  # test-quality-ok: select HTTPX so respx can intercept the external HTTP boundary
        litellm, "disable_aiohttp_transport", True
    )
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def test_search_maps_unified_params_and_keeps_string_fields(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(STRING_SEARCH_URL).respond(
        json={
            "results": [
                {
                    "position": 1,
                    "rank": 1,
                    "title": "A conceptual overview of asyncio",
                    "url": "https://docs.python.org/3/howto/a-conceptual-overview-of-asyncio.html",
                    "snippet": "A mental model of how asyncio works.",
                    "displayUrl": "https://docs.python.org/3/howto",
                    "source": "Python documentation",
                    "timestamp": "2026-10-24T00:00:00.000Z",
                },
                {
                    "position": 2,
                    "rank": 2,
                    "title": "Coroutines and tasks",
                    "snippet": "A result whose destination is not known is still returned.",
                    "displayUrl": "https://docs.python.org/3/library",
                },
            ],
            "zeroResults": False,
            "relatedSearches": ["python asyncio example"],
            "paging": {"pages": 2, "complete": True, "stoppedBy": "search_count"},
        }
    )
    params: Final = {
        "max_results": 12,
        "country": "GB",
        "search_domain_filter": ["docs.python.org", "-pinterest.com"],
        "max_tokens_per_page": 512,
        "engine": "google",
        "dateRange": "week",
    }
    before: Final = dict(params)

    response: Final = litellm.search(
        query=["python", "asyncio"], search_provider="usestring", api_key="caller-key", **params
    )

    assert params == before
    assert route.calls.last.request.headers["authorization"] == "Bearer caller-key"
    assert route.calls.last.request.headers["content-type"] == "application/json"
    assert json.loads(route.calls.last.request.content) == {
        "query": "(python asyncio) (site:docs.python.org) -site:pinterest.com",
        "searchCount": 12,
        "country": "GB",
        "engine": "google",
        "dateRange": "week",
    }
    assert response.model_dump() == {
        "object": "search",
        "zeroResults": False,
        "relatedSearches": ["python asyncio example"],
        "paging": {"pages": 2, "complete": True, "stoppedBy": "search_count"},
        "results": [
            {
                "title": "A conceptual overview of asyncio",
                "url": "https://docs.python.org/3/howto/a-conceptual-overview-of-asyncio.html",
                "snippet": "A mental model of how asyncio works.",
                "date": "2026-10-24T00:00:00.000Z",
                "last_updated": None,
                "position": 1,
                "rank": 1,
                "displayUrl": "https://docs.python.org/3/howto",
                "source": "Python documentation",
            },
            {
                "title": "Coroutines and tasks",
                "url": "",
                "snippet": "A result whose destination is not known is still returned.",
                "date": None,
                "last_updated": None,
                "position": 2,
                "rank": 2,
                "displayUrl": "https://docs.python.org/3/library",
            },
        ],
    }


def test_native_search_count_wins_over_max_results_and_the_key_stays_out_of_the_body() -> None:
    params: Final = {"max_results": 5, "searchCount": 30, "api_key": "must-not-be-in-the-body", "drop_params": True}
    before: Final = params.copy()

    assert StringSearchConfig().transform_search_request("asyncio", params) == {"query": "asyncio", "searchCount": 30}
    assert params == before


@pytest.mark.parametrize(
    ("domains", "query"),
    [
        ([], "asyncio"),
        (["", "-"], "asyncio"),
        (["docs.python.org"], "(asyncio) (site:docs.python.org)"),
        (["docs.python.org", "peps.python.org"], "(asyncio) (site:docs.python.org OR site:peps.python.org)"),
        (["-pinterest.com"], "(asyncio) -site:pinterest.com"),
    ],
)
def test_search_domain_filter_becomes_site_clauses_on_the_query(domains: list[str], query: str) -> None:
    assert StringSearchConfig().transform_search_request("asyncio", {"search_domain_filter": domains}) == {
        "query": query
    }


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        (None, STRING_SEARCH_URL),
        ("https://request.usestring.ai", STRING_SEARCH_URL),
        ("https://request.usestring.ai/", STRING_SEARCH_URL),
        ("https://request.usestring.ai/v1", STRING_SEARCH_URL),
        ("https://request.usestring.ai/v1/search", STRING_SEARCH_URL),
        ("https://gateway.example/string", "https://gateway.example/string/v1/search"),
    ],
)
def test_search_url_is_appended_once(api_base: str | None, expected: str) -> None:
    assert StringSearchConfig().get_complete_url(api_base, {}) == expected


def test_environment_base_and_key_are_used_when_the_caller_omits_them(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STRING_API_KEY", "environment-key")
    monkeypatch.setenv("STRING_API_BASE", "https://string.example")
    route: Final = respx_mock.post("https://string.example/v1/search").respond(
        json={"results": [], "zeroResults": True}
    )

    response: Final = litellm.search(query="no matches", search_provider="usestring")

    assert response.model_dump() == {"object": "search", "results": [], "zeroResults": True}
    assert route.calls.last.request.headers["authorization"] == "Bearer environment-key"
    assert json.loads(route.calls.last.request.content) == {"query": "no matches"}


async def test_asearch_uses_an_explicit_key_at_a_custom_base(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post("https://gateway.example/string/v1/search").respond(
        json={"results": [], "zeroResults": True}
    )

    response: Final = await litellm.asearch(
        query="no matches",
        search_provider="usestring",
        api_key="custom-key",
        api_base="https://gateway.example/string/",
    )

    assert response.results == []
    assert route.calls.last.request.headers["authorization"] == "Bearer custom-key"


def test_environment_key_cannot_be_sent_to_a_caller_selected_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRING_API_KEY", "server-key")
    with pytest.raises(ValueError, match="Refusing to send"):
        StringSearchConfig().validate_environment({}, api_base="https://untrusted.example")


def test_missing_key_fails_before_network() -> None:
    with pytest.raises(ValueError, match="STRING_API_KEY"):
        StringSearchConfig().validate_environment({})


@pytest.mark.parametrize(
    "body",
    ["not json", "{}", '{"results": null}', '{"results": [{"url": "https://example.com"}]}'],
)
def test_malformed_response_is_not_reported_as_empty_success(respx_mock: respx.MockRouter, body: str) -> None:
    respx_mock.post(STRING_SEARCH_URL).respond(text=body)
    with pytest.raises(openai.APIError, match="invalid search response") as error:
        litellm.search(query="query", search_provider="usestring", api_key="key")
    assert error.value.status_code == 502


@pytest.mark.parametrize("status", [400, 401, 402, 429])
def test_upstream_http_errors_keep_status(respx_mock: respx.MockRouter, status: int) -> None:
    respx_mock.post(STRING_SEARCH_URL).respond(
        status_code=status,
        json={"error": "upstream failure", "code": "upstream_failure"},
        headers={"Retry-After": "2"},
    )
    with pytest.raises(openai.APIError, match="upstream failure") as error:
        litellm.search(query="query", search_provider="usestring", api_key="key")
    assert error.value.status_code == status


def test_string_fields_cannot_replace_standard_result_fields(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(STRING_SEARCH_URL).respond(
        json={
            "object": "upstream",
            "results": [
                {
                    "title": "A source",
                    "url": "https://example.com",
                    "snippet": "A passage",
                    "timestamp": "2026-01-02T00:00:00.000Z",
                    "date": "upstream",
                    "last_updated": "upstream",
                }
            ],
        }
    )

    response: Final = litellm.search(query="query", search_provider="usestring", api_key="key")

    assert isinstance(response, SearchResponse)
    assert response.model_dump() == {
        "object": "search",
        "results": [
            {
                "title": "A source",
                "url": "https://example.com",
                "snippet": "A passage",
                "date": "2026-01-02T00:00:00.000Z",
                "last_updated": None,
            }
        ],
    }


@pytest.mark.parametrize("tool_parameter", ["model", "search_tool_name"])
async def test_router_resolves_named_string_tool_and_forwards_its_configuration(
    respx_mock: respx.MockRouter, tool_parameter: str
) -> None:
    route: Final = respx_mock.post("https://string.example/v1/search").respond(
        json={"results": [{"title": "A source", "url": "https://example.com", "snippet": "Grounding"}]}
    )
    router: Final = litellm.Router(
        model_list=[],
        search_tools=[
            {
                "search_tool_name": "string-search",
                "litellm_params": {
                    "search_provider": "usestring",
                    "api_key": "tool-key",
                    "api_base": "https://string.example",
                    "engine": "brave",
                },
            }
        ],
        num_retries=0,
    )

    response: Final = await router.asearch(**{tool_parameter: "string-search"}, query="ground this", max_results=2)

    assert isinstance(response, SearchResponse)
    assert response.results[0].snippet == "Grounding"
    assert route.calls.last.request.headers["authorization"] == "Bearer tool-key"
    assert json.loads(route.calls.last.request.content) == {
        "query": "ground this",
        "searchCount": 2,
        "engine": "brave",
    }
