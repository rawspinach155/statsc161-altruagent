
"""Structured LLM provider for AltruAgent.

Supports OpenAI and Gemini's OpenAI-compatible API.

Features:
- Shared Gemini request and token budgeting
- Deadline-aware request scheduling
- Retry-After support
- Structured quota diagnostics
- API token usage logging
"""

from __future__ import annotations

import json
import math
import os

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Protocol

import httpx

from .rate_limiter import (
    wait_for_slot,
    apply_cooldown,
    estimate_tokens,
)


DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

DEFAULT_OPENAI_BASE_URL = (
    "https://api.openai.com/v1"
)

REQUEST_TIMEOUT_SECONDS = 60.0


class ProviderError(RuntimeError):

    """Model request or response failure."""


class LLMProvider(Protocol):

    model: str

    def complete_structured(
        self,
        messages: list[dict],
        schema_name: str,
        schema: dict,
        *,
        timeout: float | None = None,
    ) -> dict:

        ...


# ============================================================
# ERROR AND RETRY HELPERS
# ============================================================

def parse_retry_after(value):

    if not value:
        return None

    try:

        seconds = float(value)

        if math.isfinite(seconds):
            return max(0.0, seconds)

        return None

    except (ValueError, TypeError):
        pass

    try:

        retry_date = parsedate_to_datetime(value)

        if retry_date.tzinfo is None:

            retry_date = retry_date.replace(
                tzinfo=timezone.utc
            )

        return max(
            0.0,
            (
                retry_date
                - datetime.now(timezone.utc)
            ).total_seconds(),
        )

    except (ValueError, TypeError, OverflowError):
        return None


def parse_google_duration(value):

    if not isinstance(value, str):
        return None

    if not value.endswith("s"):
        return None

    try:

        seconds = float(value[:-1])

        if math.isfinite(seconds):
            return max(0.0, seconds)

    except ValueError:
        pass

    return None


def get_error_diagnostics(response):
    """Extract useful quota information.

    Does not print API keys, request headers,
    full prompts, or complete error bodies.
    """

    diagnostics = {
        "status": None,
        "quota_ids": [],
        "quota_metrics": [],
        "retry_after": parse_retry_after(
            response.headers.get("Retry-After")
        ),
    }

    try:

        payload = response.json()

    except ValueError:
        return diagnostics

    if isinstance(payload, list):

        payload = (
            payload[0]
            if payload
            else {}
        )

    if not isinstance(payload, dict):
        return diagnostics

    error = payload.get("error") or {}

    if not isinstance(error, dict):
        return diagnostics

    diagnostics["status"] = error.get(
        "status"
    )

    details = error.get("details") or []

    for detail in details:

        if not isinstance(detail, dict):
            continue

        detail_type = detail.get(
            "@type", ""
        )

        if detail_type.endswith("RetryInfo"):

            delay = parse_google_duration(
                detail.get("retryDelay")
            )

            if delay is not None:

                diagnostics["retry_after"] = max(
                    diagnostics["retry_after"] or 0,
                    delay,
                )

        elif detail_type.endswith("QuotaFailure"):

            violations = (
                detail.get("violations") or []
            )

            for violation in violations:

                if not isinstance(violation, dict):
                    continue

                quota_id = violation.get(
                    "quotaId"
                )

                metric = violation.get(
                    "quotaMetric"
                )

                if quota_id:

                    diagnostics["quota_ids"].append(
                        quota_id
                    )

                if metric:

                    diagnostics["quota_metrics"].append(
                        metric
                    )

    return diagnostics


# ============================================================
# TOKEN USAGE LOGGING
# ============================================================

def log_token_usage(
    payload,
    estimated_tokens,
):

    usage = payload.get("usage") or {}

    if not isinstance(usage, dict):
        usage = {}

    prompt_tokens = usage.get(
        "prompt_tokens"
    )

    completion_tokens = usage.get(
        "completion_tokens"
    )

    total_tokens = usage.get(
        "total_tokens"
    )

    print(
        "[usage] "
        f"estimated_tokens={estimated_tokens} "
        f"prompt_tokens={prompt_tokens} "
        f"completion_tokens={completion_tokens} "
        f"total_tokens={total_tokens}",
        flush=True,
    )


# ============================================================
# OPENAI-COMPATIBLE PROVIDER
# ============================================================

class OpenAIProvider:

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_OPENAI_MODEL,
        *,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:

        self.model = model

        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {api_key}"
            },
            timeout=timeout,
            transport=transport,
        )

    def __repr__(self):

        return (
            f"OpenAIProvider(model={self.model!r})"
        )

    def complete_structured(
        self,
        messages: list[dict],
        schema_name: str,
        schema: dict,
        *,
        timeout: float | None = None,
    ) -> dict:

        body = {
            "model": self.model,

            "messages": messages,

            "response_format": {
                "type": "json_schema",

                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
        }

        is_gemini = (
            self._http.base_url.host
            == "generativelanguage.googleapis.com"
        )

        estimated_tokens = estimate_tokens(
            body
        )

        # ----------------------------------------
        # Reserve a shared request slot
        # ----------------------------------------

        if is_gemini:

            try:

                timeout = wait_for_slot(
                    timeout,
                    estimated_tokens=estimated_tokens,
                )

            except TimeoutError as exc:

                raise ProviderError(
                    "Rate limiter would exceed "
                    f"decision deadline: {exc}"
                ) from None

        extra = (
            {"timeout": timeout}
            if timeout is not None
            else {}
        )

        # ----------------------------------------
        # Execute the request
        # ----------------------------------------

        try:

            response = self._http.post(
                "/chat/completions",
                json=body,
                **extra,
            )

        except httpx.HTTPError as exc:

            raise ProviderError(
                "OpenAI request failed "
                f"({type(exc).__name__})"
            ) from None

        # ----------------------------------------
        # Handle provider failures
        # ----------------------------------------

        if response.status_code != 200:

            diagnostics = get_error_diagnostics(
                response
            )

            if is_gemini:

                if response.status_code == 429:

                    retry_after = diagnostics[
                        "retry_after"
                    ]

                    cooldown = (
                        max(5.0, retry_after)
                        if retry_after is not None
                        else 15.0
                    )

                    apply_cooldown(cooldown)

                    print(
                        "[rate-limit] HTTP 429: "
                        f"cooldown={cooldown:.1f}s "
                        f"status={diagnostics['status']} "
                        f"quota_ids={diagnostics['quota_ids']} "
                        f"quota_metrics="
                        f"{diagnostics['quota_metrics']}",
                        flush=True,
                    )

                elif response.status_code == 503:

                    retry_after = diagnostics[
                        "retry_after"
                    ]

                    if retry_after is not None:

                        apply_cooldown(
                            retry_after
                        )

                    print(
                        "[provider] HTTP 503: "
                        f"retry_after={retry_after}",
                        flush=True,
                    )

            raise ProviderError(
                "OpenAI request failed "
                f"(HTTP {response.status_code})"
            )

        # ----------------------------------------
        # Decode response
        # ----------------------------------------

        try:

            payload = response.json()

            message = (
                payload["choices"][0]["message"]
            )

        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
        ):

            raise ProviderError(
                "OpenAI response had no message"
            ) from None

        log_token_usage(
            payload,
            estimated_tokens,
        )

        if message.get("refusal"):

            raise ProviderError(
                "the model refused to answer"
            )

        # ----------------------------------------
        # Validate JSON output
        # ----------------------------------------

        try:

            data = json.loads(
                message.get("content") or ""
            )

        except ValueError:

            raise ProviderError(
                "the model's reply was not valid JSON"
            ) from None

        if not isinstance(data, dict):

            raise ProviderError(
                "the model's reply was not a JSON object"
            )

        return data


# ============================================================
# ENVIRONMENT CONFIGURATION
# ============================================================

def provider_from_env() -> LLMProvider:

    api_key = os.environ.get(
        "OPENAI_API_KEY"
    )

    if not api_key:

        raise RuntimeError(
            "OPENAI_API_KEY is not set — add it to "
            "your environment or the starter's .env."
        )

    return OpenAIProvider(
        api_key,

        os.environ.get("OPENAI_MODEL")
        or DEFAULT_OPENAI_MODEL,

        base_url=(
            os.environ.get("OPENAI_BASE_URL")
            or DEFAULT_OPENAI_BASE_URL
        ),
    )
