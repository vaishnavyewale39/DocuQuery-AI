"""Gemini API client wrapper using the official Google GenAI SDK."""

from __future__ import annotations

import os
import time
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from langchain_google_genai import GoogleGenerativeAIEmbeddings

DEFAULT_GENERATION_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"


class GeminiError(Exception):
    """Base exception for Gemini API failures with user-safe messages."""


class GeminiConfigurationError(GeminiError):
    """Raised when the API key is missing or invalid."""


class GeminiModelNotFoundError(GeminiError):
    """Raised when the requested Gemini model is unavailable."""


class GeminiQuotaExceededError(GeminiError):
    """Raised when API quota or rate limits are exceeded."""


class GeminiNetworkError(GeminiError):
    """Raised on network or timeout errors when contacting Gemini."""


class GeminiEmptyResponseError(GeminiError):
    """Raised when Gemini returns an empty response."""


def _read_secret(key: str) -> Optional[str]:
    """Read a configuration value from environment variables or Streamlit secrets."""
    load_dotenv()
    val = os.getenv(key)
    if val and val.strip():
        return val.strip()

    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = str(st.secrets[key]).strip()
            if secret_val:
                return secret_val
    except Exception:
        pass

    return None


def get_api_key(override: Optional[str] = None) -> str:
    """Return the configured Google API key or raise GeminiConfigurationError."""
    key = (override or "").strip() or _read_secret("GOOGLE_API_KEY")
    if not key or key == "your_google_api_key_here":
        raise GeminiConfigurationError(
            "Google API key is not configured. Set GOOGLE_API_KEY in your .env file "
            "or in Streamlit Secrets (.streamlit/secrets.toml)."
        )
    return key


def get_generation_model(override: Optional[str] = None) -> str:
    """Return the configured Gemini generation model name."""
    model = (override or "").strip() or _read_secret("GEMINI_MODEL") or DEFAULT_GENERATION_MODEL
    # Guard against deprecated/unavailable 2.5-flash references
    if model == "gemini-2.5-flash":
        return DEFAULT_GENERATION_MODEL
    return model


def get_embedding_model(override: Optional[str] = None) -> str:
    """Return the configured Gemini embedding model name."""
    return (
        (override or "").strip()
        or _read_secret("GEMINI_EMBEDDING_MODEL")
        or DEFAULT_EMBEDDING_MODEL
    )


def _sanitize_error_message(message: str, api_key: Optional[str] = None) -> str:
    """Ensure API keys are never leaked in error strings."""
    cleaned = message
    if api_key and len(api_key) > 6:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    return cleaned


def _classify_and_raise(exc: Exception, model: str, api_key: Optional[str] = None) -> None:
    """Map SDK and transport exceptions to user-friendly GeminiError subclasses."""
    raw = _sanitize_error_message(str(exc), api_key)
    lower = raw.lower()

    if any(tok in lower for tok in ("api_key_invalid", "api key not valid", "invalid api key", "401", "403", "permission_denied", "unauthenticated")):
        raise GeminiConfigurationError(
            "Invalid or unauthorized Google API key. Please verify your GOOGLE_API_KEY."
        ) from exc

    if any(tok in lower for tok in ("not_found", "404", "is no longer available", "not found for api version")):
        raise GeminiModelNotFoundError(
            f"The configured Gemini model '{model}' was not found or is unavailable. "
            f"Try switching to '{DEFAULT_GENERATION_MODEL}'."
        ) from exc

    if any(tok in lower for tok in ("resource_exhausted", "429", "quota", "rate limit", "too many requests")):
        raise GeminiQuotaExceededError(
            "Gemini API rate limit or quota exceeded. Please wait a moment and try again."
        ) from exc

    if any(tok in lower for tok in ("timeout", "timed out", "connection", "network", "dns", "name resolution", "ssl")):
        raise GeminiNetworkError(
            "Network error while contacting the Gemini API. Please check your internet connection and retry."
        ) from exc

    raise GeminiError(f"Gemini API request failed: {raw}") from exc


def get_genai_client(api_key: Optional[str] = None) -> genai.Client:
    """Create a Google GenAI SDK client."""
    resolved_key = get_api_key(api_key)
    return genai.Client(api_key=resolved_key)


def get_embeddings(
    api_key: Optional[str] = None,
    embedding_model: Optional[str] = None,
) -> GoogleGenerativeAIEmbeddings:
    """Return a LangChain-compatible GoogleGenerativeAIEmbeddings instance."""
    resolved_key = get_api_key(api_key)
    model = get_embedding_model(embedding_model)
    return GoogleGenerativeAIEmbeddings(
        model=model,
        google_api_key=resolved_key,
    )


def generate_text(
    prompt: str,
    *,
    system_instruction: Optional[str] = None,
    temperature: float = 0.0,
    max_output_tokens: Optional[int] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    max_retries: int = 2,
) -> str:
    """Generate text via the Google GenAI Interactions API with retry & error handling."""
    resolved_key = get_api_key(api_key)
    model = get_generation_model(model_name)
    client = genai.Client(api_key=resolved_key)

    gen_config: dict = {"temperature": temperature}
    if max_output_tokens is not None:
        gen_config["max_output_tokens"] = max_output_tokens

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            kwargs: dict = {
                "model": model,
                "input": prompt,
                "generation_config": gen_config,
            }
            if system_instruction:
                kwargs["system_instruction"] = system_instruction

            interaction = client.interactions.create(**kwargs)
            text = (getattr(interaction, "output_text", None) or "").strip()

            if not text and getattr(interaction, "steps", None):
                parts = []
                for step in interaction.steps:
                    content = getattr(step, "content", None)
                    if isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and item.get("text"):
                                parts.append(str(item["text"]))
                            elif getattr(item, "text", None):
                                parts.append(str(item.text))
                text = "\n".join(parts).strip()

            if not text:
                raise GeminiEmptyResponseError(
                    "Gemini returned an empty response. Please try rephrasing your request."
                )

            return text

        except GeminiEmptyResponseError:
            raise
        except genai_errors.APIError as exc:
            last_exc = exc
            msg_lower = str(exc).lower()
            is_transient = any(
                tok in msg_lower
                for tok in ("429", "resource_exhausted", "rate limit", "503", "unavailable", "timeout")
            )
            if is_transient and attempt < max_retries:
                time.sleep(1.5 * (2 ** attempt))
                continue
            _classify_and_raise(exc, model, resolved_key)
        except Exception as exc:
            last_exc = exc
            msg_lower = str(exc).lower()
            is_transient = any(tok in msg_lower for tok in ("429", "timeout", "temporarily"))
            if is_transient and attempt < max_retries:
                time.sleep(1.5 * (2 ** attempt))
                continue
            _classify_and_raise(exc, model, resolved_key)

    if last_exc is not None:
        _classify_and_raise(last_exc, model, resolved_key)
    raise GeminiError("Gemini API request failed unexpectedly.")


def test_connection(
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> dict:
    """Test Gemini API connectivity and return status details."""
    model = get_generation_model(model_name)
    reply = generate_text(
        "Reply with the single word: OK",
        temperature=0.0,
        max_output_tokens=16,
        model_name=model,
        api_key=api_key,
        max_retries=1,
    )
    return {
        "ok": True,
        "model": model,
        "reply": reply,
    }
