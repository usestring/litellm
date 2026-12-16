from collections.abc import Mapping
from typing import Final

from pydantic import BaseModel, ConfigDict, NonNegativeInt, ValidationError

from litellm.litellm_core_utils.core_helpers import attribute_or_none
from litellm.llms.base_llm.search.transformation import SearchResponse

USESTRING_PROVIDER: Final = "usestring"


class _Paging(BaseModel):
    model_config = ConfigDict(frozen=True)

    pages: NonNegativeInt


def _answered_pages(search_response: SearchResponse | None) -> int:
    try:
        return _Paging.model_validate(attribute_or_none(search_response, "paging")).pages
    except ValidationError:
        return 1


def usestring_billed_searches(
    optional_params: Mapping[str, object] | None,
    search_response: SearchResponse | None,
) -> int:
    """String bills each results page that answered as one search and reports the count in ``paging.pages`` when
    ``searchCount`` was sent. Without it the response is one page. ``aiOverview`` bills one more search."""
    ai_overview: Final = optional_params is not None and optional_params.get("aiOverview") is True
    return _answered_pages(search_response) + (1 if ai_overview else 0)
