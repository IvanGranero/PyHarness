"""Validated model catalog: a JSON file that lists providers and their models, with prices.

``load_catalog(path)`` returns ``{"Provider/model": CatalogModel}``. The library never searches for the file: the host
passes its path. API keys are not part of the catalog; the host passes them to ``LLMClient``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from pyharness.capabilities import DEFAULT_CAPABILITIES, ModelCapabilities
from pyharness.usage import TokenPricing


class _ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    deployment_name: str = ""
    model_name: str = Field(min_length=1)
    input: float = Field(ge=0, allow_inf_nan=False)
    output: float = Field(ge=0, allow_inf_nan=False)
    cached: float = Field(ge=0, allow_inf_nan=False)
    capabilities: ModelCapabilities = Field(default=DEFAULT_CAPABILITIES, strict=False)


class _ProviderSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    base_url: str = Field(min_length=1)
    deployment_endpoint: str = ""
    api_style: Literal["chat_completions", "responses", "anthropic_vertex", "messages"]
    api_version: str = ""
    # Bosch Model Farm (BMF) sticky session routing for Anthropic models: pinning requests to one backend
    # instance makes prompt caching effective. Allowed only for the Anthropic styles.
    sticky_session_instance: Literal["", "01", "02"] = ""
    # GCP project and region of the Anthropic Vertex transport. Required for, and only allowed on,
    # the anthropic_vertex style.
    vertex_project_id: str = ""
    vertex_region: str = ""

    @model_validator(mode="after")
    def _style_specific_settings(self) -> "_ProviderSettings":
        if self.api_style == "anthropic_vertex":
            if not (self.vertex_project_id.strip() and self.vertex_region.strip()):
                raise ValueError("anthropic_vertex requires vertex_project_id and vertex_region")
        elif self.vertex_project_id or self.vertex_region:
            raise ValueError("vertex_project_id and vertex_region apply only to api_style anthropic_vertex")
        if self.sticky_session_instance and self.api_style not in ("anthropic_vertex", "messages"):
            raise ValueError("sticky_session_instance applies only to the Anthropic api styles")
        return self


PROVIDER_SETTING_KEYS = frozenset(_ProviderSettings.model_fields)

__all__ = ["CatalogModel", "PROVIDER_SETTING_KEYS", "load_catalog"]


@dataclass(frozen=True)
class CatalogModel:
    reference: str
    provider: str
    model_id: str
    model_name: str
    base_url: str
    deployment: str
    api_style: str
    api_version: str
    pricing: TokenPricing
    capabilities: ModelCapabilities = DEFAULT_CAPABILITIES
    sticky_session_instance: str = ""
    vertex_project_id: str = ""
    vertex_region: str = ""

    @property
    def endpoint(self) -> str:
        return "/".join(part for part in (self.base_url.rstrip("/"), self.deployment) if part)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate catalog key: {key}")
        result[key] = value
    return result


def load_catalog(path: str | Path) -> dict[str, CatalogModel]:
    """Load all entries or fail with ``ValueError``; never return a partially valid catalog."""
    path = Path(path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot load model catalog at {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Model catalog must be a JSON object")
    result = {}
    for provider, group in raw.items():
        if provider == "base_url":
            raise ValueError("Move the catalog's top-level base_url into each provider group")
        if not isinstance(group, dict):
            raise ValueError(f"Catalog provider {provider} must be an object")
        try:
            settings = _ProviderSettings.model_validate({
                key: group[key] for key in PROVIDER_SETTING_KEYS if key in group
            })
            _validate_base_url(settings.base_url)
            prefix = settings.deployment_endpoint.strip("/")
            if settings.deployment_endpoint:
                _validate_path(prefix)
            if settings.deployment_endpoint.startswith("/"):
                raise ValueError("Catalog deployment_endpoint must not start with a slash")
            for model_id, entry in group.items():
                if model_id in PROVIDER_SETTING_KEYS:
                    continue
                if not isinstance(entry, dict):
                    raise ValueError(
                        f"Unknown setting {model_id!r} in provider {provider!r}; a model entry must be an object. "
                        "API keys are not read from the catalog: pass them to LLMClient"
                    )
                model = _ModelEntry.model_validate(entry)
                if model.deployment_name:
                    _validate_path(model.deployment_name)
                if prefix and not model.deployment_name:
                    raise ValueError(f"Catalog model {provider}/{model_id} requires a deployment_name")
                if not model_id.strip() or not model.model_name.strip():
                    raise ValueError(f"Blank model identifier in {provider}")
                reference = f"{provider}/{model_id}"
                if reference in result:
                    raise ValueError(f"Duplicate catalog model reference: {reference}")
                result[reference] = CatalogModel(
                    reference=reference,
                    provider=provider,
                    model_id=model_id,
                    model_name=model.model_name,
                    base_url=settings.base_url.rstrip("/"),
                    deployment="/".join(part for part in (prefix, model.deployment_name) if part),
                    api_style=settings.api_style,
                    api_version=settings.api_version,
                    pricing=TokenPricing(input=model.input, output=model.output, cached=model.cached),
                    capabilities=model.capabilities,
                    sticky_session_instance=settings.sticky_session_instance,
                    vertex_project_id=settings.vertex_project_id,
                    vertex_region=settings.vertex_region,
                )
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(map(str, error['loc']))}: {error['msg']}"
                for error in exc.errors(include_input=False)
            )
            raise ValueError(f"Invalid catalog provider {provider}: {details}") from exc
        except ValueError as exc:
            raise ValueError(f"Invalid catalog provider {provider}: {exc}") from exc
    if not result:
        raise ValueError("Model catalog contains no models")
    return result


def _validate_base_url(value: str) -> None:
    parsed = urlsplit(value)
    if (any(char.isspace() for char in value)
            or parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise ValueError("Provider base_url must be an HTTP(S) URL without credentials, query or fragment")
    try:
        parsed.port
    except ValueError as exc:
        raise ValueError("Provider base_url has an invalid port") from exc


def _validate_path(path: str) -> None:
    if (not path or any(char.isspace() for char in path)
            or any(char in path for char in "\\?#%:")
            or any(part in {"", ".", ".."} for part in path.split("/"))):
        raise ValueError("Catalog deployment paths must be relative paths without traversal, query or fragment")
