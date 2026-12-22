"""Import-time shims for third-party version skew (TF/protobuf, TF log noise)."""

from __future__ import annotations

import os

_applied = False


def apply_compat() -> None:
    """Idempotent; call before ``transformers`` / ``tensorflow`` import."""
    global _applied
    if _applied:
        return
    _applied = True
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    _patch_protobuf_get_prototype()


def _patch_protobuf_get_prototype() -> None:
    # tensorflow 2.15 expects protobuf<=4 API; env may ship protobuf 6.
    from google.protobuf import message_factory

    if hasattr(message_factory.MessageFactory, "GetPrototype"):
        return

    def _get_prototype(self, descriptor):
        return self.GetMessageClass(descriptor)()

    message_factory.MessageFactory.GetPrototype = _get_prototype  # type: ignore[attr-defined]
