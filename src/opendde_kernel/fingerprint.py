"""Stable semantic fingerprints for source-backed integration contracts."""

from __future__ import annotations

import hashlib
import inspect
import io
import token
import tokenize
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class SemanticContractError(RuntimeError):
    """Raised before optimization when an upstream semantic contract changed."""


@dataclass(frozen=True)
class SemanticFingerprint:
    """A portable fingerprint that ignores comments and source formatting."""

    algorithm: str
    digest: str
    token_count: int


_IGNORED_TOKEN_TYPES = {
    tokenize.ENCODING,
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENDMARKER,
}


def callable_semantic_fingerprint(
    function: Callable[..., Any], *, algorithm: str = "python-token-sha256-v1"
) -> SemanticFingerprint:
    """Fingerprint executable Python tokens without depending on line numbers.

    The legacy v1 digest is retained for public API compatibility. It ignores
    indentation and therefore is not sufficient to guard replaced control flow.
    The v2 structured digest preserves block/statement boundaries while ignoring
    comments, indentation width and parenthesized line wrapping. Neither digest
    proves mathematical equivalence; it recognizes a reviewed source contract.
    Source-less/generated callables are intentionally rejected: an adapter
    must not claim a model transformation is safe when it cannot inspect the
    semantic boundary it replaces.
    """

    if algorithm not in {"python-token-sha256-v1", "python-structured-token-sha256-v2"}:
        raise ValueError(f"unknown source fingerprint algorithm: {algorithm}")
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError) as error:
        raise SemanticContractError(
            f"cannot inspect semantic source for {function!r}"
        ) from error
    ignored = _IGNORED_TOKEN_TYPES
    structured = algorithm == "python-structured-token-sha256-v2"
    if structured:
        ignored = ignored - {tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE}
    try:
        tokens = [
            (token.tok_name[item.type], "" if structured and item.type in
                {tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE} else item.string)
            for item in tokenize.generate_tokens(io.StringIO(source).readline)
            if item.type not in ignored
        ]
    except (tokenize.TokenError, IndentationError) as error:
        raise SemanticContractError("cannot tokenize consumer source contract") from error
    if structured and tokens and tokens[0] == ("INDENT", ""):
        # inspect.getsource(method) retains the class indentation; it is not
        # part of the callable's control flow. Remove that one enclosing pair,
        # without dedenting STRING contents (which can alter literal values).
        if tokens[-1] != ("DEDENT", ""):
            raise SemanticContractError("unbalanced enclosing source indentation")
        tokens = tokens[1:-1]
    payload = repr(tokens).encode("utf-8")
    return SemanticFingerprint(
        algorithm=algorithm,
        digest=hashlib.sha256(payload).hexdigest(),
        token_count=len(tokens),
    )


def require_semantic_fingerprint(
    function: Callable[..., Any],
    *,
    expected_digest: str,
    label: str,
    algorithm: str = "python-token-sha256-v1",
) -> SemanticFingerprint:
    """Return the observed fingerprint or fail before mutating the model."""

    observed = callable_semantic_fingerprint(function, algorithm=algorithm)
    if observed.digest != expected_digest:
        raise SemanticContractError(
            f"{label} changed: expected semantic fingerprint "
            f"{expected_digest}, observed {observed.digest}. OpenDDE-Kernel did not "
            "replace this structure; register/validate a matching adapter or "
            "run the original model backend."
        )
    return observed
