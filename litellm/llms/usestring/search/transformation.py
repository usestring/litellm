"""
String Search API.

Endpoint: POST https://request.usestring.ai/v1/search
Docs: https://usestring.ai/docs/api-reference/search
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.search.transformation import BaseSearchConfig, SearchResponse, SearchResult
from litellm.secret_managers.main import get_secret_str

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj


_API_VERSION: Final = "/v1"
_SEARCH_ROUTE: Final = f"{_API_VERSION}/search"
_NEVER_SENT: Final = frozenset({"api_key", "drop_params"})
_DOMAINS: Final = TypeAdapter(tuple[str, ...])


class _StringResult(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    title: str
    url: str | None = None
    snippet: str
    timestamp: str | None = None


class _StringSearchResponse(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)

    results: tuple[_StringResult, ...]


def _extra_fields(model: BaseModel, reserved: Mapping[str, object]) -> MappingProxyType[str, object]:
    extra: Final[Mapping[str, object]] = model.model_extra or {}
    return MappingProxyType({key: value for key, value in extra.items() if key not in reserved})


def _query_with_domains(query: str, domains: object) -> str:
    if domains is None:
        return query
    parsed: Final = _DOMAINS.validate_python(domains)
    included: Final = tuple(f"site:{domain}" for domain in parsed if domain and not domain.startswith("-"))
    excluded: Final = tuple(f"-site:{domain[1:]}" for domain in parsed if domain.startswith("-") and len(domain) > 1)
    if not included and not excluded:
        return query
    include_clause: Final = f"({' OR '.join(included)})" if included else ""
    return " ".join(part for part in (f"({query})", include_clause, *excluded) if part)


def _mapped_fields(params: Mapping[str, object]) -> tuple[tuple[str, object], ...]:
    search_count: Final = (("searchCount", params["max_results"]),) if "max_results" in params else ()
    country: Final = (("country", params["country"]),) if "country" in params else ()
    return search_count + country


def _search_result(result: _StringResult) -> SearchResult:
    return SearchResult.model_validate(
        {
            **_extra_fields(result, SearchResult.model_fields),
            "title": result.title,
            "url": result.url or "",
            "snippet": result.snippet,
            "date": result.timestamp,
            "last_updated": None,
        }
    )


class StringSearchConfig(BaseSearchConfig):
    STRING_API_BASE: Final = "https://request.usestring.ai"

    @staticmethod
    def ui_friendly_name() -> str:
        return "String"

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        api_key: str | None = None,
        api_base: str | None = None,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: the http handler passes this straight to httpx
        resolved_key: Final = self.resolve_server_api_key(
            caller_api_key=api_key,
            caller_api_base=api_base,
            key_env_vars=("STRING_API_KEY",),
            base_env_var="STRING_API_BASE",
            default_api_base=self.STRING_API_BASE,
        )
        if not resolved_key:
            raise ValueError(
                "STRING_API_KEY is not set. Set the `STRING_API_KEY` environment variable or pass `api_key`."
            )
        return {**headers, "Authorization": f"Bearer {resolved_key}", "Content-Type": "application/json"}

    def get_complete_url(
        self,
        api_base: str | None,
        optional_params: dict[str, object],  # mutable-ok: BaseSearchConfig interface
        data: dict[str, object] | list[dict[str, object]] | None = None,  # mutable-ok: base signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> str:
        resolved_base: Final = api_base or get_secret_str("STRING_API_BASE") or self.STRING_API_BASE
        return ensure_api_route(resolved_base.rstrip("/").removesuffix(_API_VERSION), _SEARCH_ROUTE)

    def transform_search_request(
        self,
        query: str | list[str],  # mutable-ok: BaseSearchConfig interface
        optional_params: dict[str, object],  # mutable-ok: base signature
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> dict[str, object]:  # mutable-ok: the http handler sends this as the JSON body
        """
        Unified params -> String body: ``query`` (a list is joined with spaces), ``max_results`` -> ``searchCount``,
        ``country`` kept, ``search_domain_filter`` -> ``site:`` clauses on the query (a ``-`` prefix excludes the
        domain). ``max_tokens_per_page`` has no String field, since String returns snippets rather than page text.
        Native String params (``engine``, ``language``, ``dateRange``, ``page`` and the rest) pass through and
        override a mapped key of the same name.
        """
        query_text: Final = " ".join(query) if isinstance(query, list) else query
        blocked: Final = self.get_supported_perplexity_optional_params() | _NEVER_SENT
        native: Final = {key: value for key, value in optional_params.items() if key not in blocked}
        mapped: Final = {key: value for key, value in _mapped_fields(optional_params) if key not in native}
        return {
            **mapped,
            **native,
            "query": _query_with_domains(query_text, optional_params.get("search_domain_filter")),
        }

    def transform_search_response(
        self,
        raw_response: httpx.Response,
        logging_obj: LiteLLMLoggingObj,
        **kwargs: object,  # kwargs-ok: BaseSearchConfig interface
    ) -> SearchResponse:
        try:
            parsed: Final = _StringSearchResponse.model_validate_json(raw_response.content)
        except ValidationError as exc:
            raise BaseLLMException(
                status_code=502,
                message=f"String returned an invalid search response: {exc}",
                headers=dict(raw_response.headers),
            ) from exc
        return SearchResponse.model_validate(
            {
                **_extra_fields(parsed, SearchResponse.model_fields),
                "object": "search",
                "results": [_search_result(result) for result in parsed.results],
            }
        )
