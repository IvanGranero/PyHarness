"""Shared setup for the examples: read ``models.json`` and the API key, and build an ``LLMClient``.

Environment:
    PYHARNESS_API_KEY   your API key (required)
    PYHARNESS_MODELS    path to the catalog (default: ./models.json; copy models.example.json and edit it)
    PYHARNESS_MODEL     the model to use, as "Provider/model" (default: BMF Azure OpenAI/gpt-5-nano)

PyHarness itself never reads these variables: this file is the 20 lines a host application writes once.
"""

import asyncio
import os

from pyharness import LLMClient, TokenPricing, load_catalog
from pyharness.providers.client import ProviderConnectionError, ProviderHTTPError

DEFAULT_MODEL = "BMF Azure OpenAI/gpt-5-nano"


def load_model() -> tuple[LLMClient, TokenPricing]:
    api_key = os.environ.get("PYHARNESS_API_KEY")
    if not api_key:
        raise SystemExit("Set PYHARNESS_API_KEY to your API key.")
    path = os.environ.get("PYHARNESS_MODELS", "models.json")
    try:
        catalog = load_catalog(path)
    except ValueError as error:
        raise SystemExit(f"{error}\nCopy models.example.json to models.json and edit it, or set PYHARNESS_MODELS.")
    reference = os.environ.get("PYHARNESS_MODEL", DEFAULT_MODEL)
    if reference not in catalog:
        raise SystemExit(f"{reference!r} is not in {path}. Set PYHARNESS_MODEL to one of: {', '.join(catalog)}")
    model = catalog[reference]
    client = LLMClient(
        api_key=api_key, model_name=model.model_name, deployment=model.deployment, base_url=model.base_url,
        api_version=model.api_version, api_style=model.api_style, capabilities=model.capabilities,
        sticky_session_instance=model.sticky_session_instance, vertex_project_id=model.vertex_project_id,
        vertex_region=model.vertex_region,
    )
    return client, model.pricing


def run(main) -> None:
    """Run ``await main(client, pricing)`` with a client built from the environment, and close it afterwards."""
    async def go() -> None:
        client, pricing = load_model()
        try:
            await main(client, pricing)
        finally:
            await client.aclose()

    try:
        asyncio.run(go())
    except ProviderHTTPError as error:
        raise SystemExit(f"The endpoint refused the request (HTTP {error.status_code}): {error.message[:300]}")
    except ProviderConnectionError as error:
        raise SystemExit(f"Cannot reach the endpoint: {error.message}")
