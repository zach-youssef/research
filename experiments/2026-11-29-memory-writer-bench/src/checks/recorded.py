"""A recorded-response stand-in for llama-server: a ``LocalClient`` transport with no network.

``RecordedTransport(calls)`` serves, for each call key, its list of recorded entries in try
order. An entry is ``{"status": 200, "body": <chat.completion JSON>}`` or
``{"transport_error": "<message>"}``. It keeps every request it got (``received``) and fails on a
key or try it has no entry for, so a test sees exactly what would have left the machine.

With ``expect`` (call key -> ``{"attempt": k, "messages_sha256": ...}``) it also checks the
request, not just its key: the user message must show ``Attempt k:`` (none for the probe, k = 0)
and the messages must hash (``messages_sha256``) to the recorded value. A changed or broken
prompt then fails the run instead of being answered as if it were the recorded one.

``envelope`` builds a response body in llama-server's shape (``choices[0].message.content`` and
``reasoning_content``, ``usage`` with ``prompt_tokens_details.cached_tokens``, ``timings``), for
the checks' hand-made responses and the smoke's fixture.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from clients.local import CHAT_PATH, TransportError


def envelope(content: str, *, reasoning: str, prompt_tokens: int, cached_tokens: int,
             completion_tokens: int, prompt_ms: float, predicted_ms: float,
             finish_reason: str = "stop", model: str = "recorded") -> Dict[str, Any]:
    return {
        "id": "chatcmpl-recorded", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": {
            "role": "assistant", "content": content, "reasoning_content": reasoning}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens,
                  "prompt_tokens_details": {"cached_tokens": cached_tokens}},
        "timings": {"cache_n": cached_tokens, "prompt_n": prompt_tokens - cached_tokens,
                    "prompt_ms": prompt_ms,
                    "prompt_per_second": round((prompt_tokens - cached_tokens)
                                               / (prompt_ms / 1000.0), 3) if prompt_ms else None,
                    "predicted_n": completion_tokens, "predicted_ms": predicted_ms,
                    "predicted_per_second": round(completion_tokens / (predicted_ms / 1000.0), 3)
                    if predicted_ms else None},
    }


def messages_sha256(messages: Sequence[Mapping[str, str]]) -> str:
    """The sha256 of a request's messages, as canonical JSON."""
    return hashlib.sha256(json.dumps(list(messages), sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


class RecordedTransport:
    def __init__(self, calls: Mapping[str, Sequence[Mapping[str, Any]]],
                 expect: Optional[Mapping[str, Mapping[str, Any]]] = None) -> None:
        self.calls = calls
        self.expect = expect
        self.received: List[Dict[str, Any]] = []

    def __call__(self, method: str, path: str, body: Optional[bytes], timeout_s: float,
                 key: str, try_: int) -> Tuple[int, bytes]:
        self.received.append({"method": method, "path": path, "key": key, "try": try_,
                              "timeout_s": timeout_s, "raw": body,
                              "body": json.loads(body.decode("utf-8")) if body else None})
        if method != "POST" or path != CHAT_PATH:
            raise AssertionError("unexpected %s %s" % (method, path))
        if self.expect is not None:
            self._check_request(key, self.received[-1]["body"])
        entries = self.calls.get(key)
        if entries is None or try_ >= len(entries):
            raise AssertionError("no recorded response for %s try %d" % (key, try_))
        e = entries[try_]
        if "transport_error" in e:
            raise TransportError(e["transport_error"])
        return int(e["status"]), json.dumps(e["body"]).encode("utf-8")

    def _check_request(self, key: str, body: Optional[Mapping[str, Any]]) -> None:
        want = self.expect.get(key)
        if want is None or body is None:
            raise AssertionError("no recorded request for %s" % key)
        msgs = body["messages"]
        user = msgs[-1]["content"]
        k = want["attempt"]
        if (("Attempt %d:" % k) not in user) if k else ("Attempt " in user):
            raise AssertionError("%s: the prompt doesn't show attempt %d" % (key, k))
        if messages_sha256(msgs) != want["messages_sha256"]:
            raise AssertionError("%s: the prompt differs from the recorded one" % key)

    def unused(self) -> List[str]:
        """Recorded keys never requested (a smoke that skipped a call)."""
        got = {r["key"] for r in self.received}
        return sorted(k for k in self.calls if k not in got)
