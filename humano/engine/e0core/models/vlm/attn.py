"""Resolve VLM ``attn_implementation`` for train / infer (default flash_attention_2)."""

from __future__ import annotations

import os


def resolve_vlm_attn_implementation(preferred: str | None = None) -> str:
    """Env ``HERON_E0_VLM_ATTN`` overrides ``preferred``; default ``flash_attention_2``."""
    raw = (
        str(preferred).strip()
        if preferred is not None and str(preferred).strip()
        else ""
    )
    env = os.environ.get("HERON_E0_VLM_ATTN", "").strip()
    attn = env or raw or "flash_attention_2"
    aliases = {
        "fa2": "flash_attention_2",
        "flash": "flash_attention_2",
        "flash_attn": "flash_attention_2",
        "flash-attn": "flash_attention_2",
    }
    return aliases.get(attn.lower(), attn)


def require_vlm_flash_attn(preferred: str | None = None) -> str:
    """VLM tower attention. Anything other than flash_attention_2 raises."""
    attn = resolve_vlm_attn_implementation(preferred)
    if attn != "flash_attention_2":
        raise RuntimeError(
            f"VLM tower requires flash_attention_2, got {attn!r}. SDPA is disabled."
        )
    return attn


def allow_sdpa_attn_fallback() -> bool:
    """Silent sdpa fallback is opt-in only (``HERON_E0_ALLOW_SDPA_FALLBACK=1``)."""
    return os.environ.get("HERON_E0_ALLOW_SDPA_FALLBACK", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
