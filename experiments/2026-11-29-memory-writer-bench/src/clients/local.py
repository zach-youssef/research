"""The L-family writer client: llama.cpp ``llama-server``'s OpenAI-compatible chat endpoint.

The server runs on TheaterPC bound to 127.0.0.1 and is reached through
``ssh -L 8080:127.0.0.1:8080 theaterpc``, so ``base_url`` must be a loopback address (D6-D a:
only text summaries leave the Mac, and only over that tunnel). Stdlib only (``urllib``).

One call (``LocalClient.call``) is one writer step: up to two HTTP requests ("tries").
- The request carries the output's JSON schema as ``response_format`` (llama-server turns it
  into a grammar), pinned to the call's cluster ids, the sampling settings, ``max_tokens`` and
  ``seed = zlib.crc32(key) + repeat`` (the plan's rule; a retry uses ``crc32(key + "/retry")``
  + repeat, so it doesn't replay the same sample).
- The answer is the message ``content`` (any ``<think>...</think>`` block removed; the server
  normally returns the thinking in ``reasoning_content``), parsed by ``schema.parse_output``.
- A try fails on an invalid output or a transport error (timeout, connection refused, HTTP
  5xx). A failed first try gets the one retry. The call is valid if either try gives a valid
  output (the plan's ``schema_valid``: "valid after at most one retry"). If no try is valid and
  any try failed on the server's side (``NOT_MODEL_ERRORS``: a transport error or a malformed
  response, e.g. a timeout then an invalid answer), ``ServerError`` is raised: that isn't the
  writer's fault and must stop the run rather than count as invalid; the call is re-made on
  resume. ``ledger_totals`` counts exactly such a call as aborted, so the two agree. Only two
  schema-invalid tries give an invalid ``CallResult``. An HTTP 4xx is a bug in the request and
  raises ``RequestError`` at once, without a retry.

Logs, all append-only JSONL under ``log_dir`` (git-ignored ``runs/<id>/...``):
- ``payloads/<arm>/requests.jsonl``: every request body that left the machine, one line per
  try, written before it is sent: ``{"key", "try", "sha256", "body"}``;
- ``payloads/<arm>/responses.jsonl``: every response body (or the transport error);
- ``ledger.jsonl``: one line per try with the arm, key, seed, request sha256 and bytes,
  response bytes, wall time, the server's token counts and timings (prompt, cached and
  generated tokens; prefill and decode tok/s), finish reason, thinking size, validity.
``ledger_totals`` sums a ledger per arm; ``results.json`` takes its per-arm totals from it.

``timeout_s`` is urllib's socket timeout. With ``stream: false`` the server sends nothing until
the answer is complete, so it bounds the whole call in practice.

Thinking: the plan's 2,048-token thinking budget is the server's setting (W3 records the
command). The client sends ``chat_template_kwargs.enable_thinking`` and ``max_tokens`` (thinking
plus answer), and records ``finish_reason == "length"`` (truncated) and the thinking's size.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import schema

# Ledger ``error`` values that say nothing about the writer (see ``ledger_totals``).
NOT_MODEL_ERRORS = ("transport", "http", "response")
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
CHAT_PATH = "/v1/chat/completions"
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)

# A transport sends one request and returns (HTTP status, response bytes). It raises
# ``TransportError`` when no response arrived. ``key`` and ``try_`` are for test doubles; the
# HTTP transport ignores them.
Transport = Callable[[str, str, Optional[bytes], float, str, int], Tuple[int, bytes]]


class TransportError(Exception):
    """No response from the server (timeout, refused connection, HTTP 5xx)."""


class ServerError(RuntimeError):
    """No try of a call was valid and a try failed server-side: stop the run, re-make the call."""


class RequestError(RuntimeError):
    """The server rejected the request (HTTP 4xx): a bug in the request, not the model."""


@dataclass(frozen=True)
class ServerConfig:
    """Everything a request depends on. No defaults: each value is a recorded choice (W3 and the
    pilot set them; ``results.json`` ``env`` records them)."""
    base_url: str                  # e.g. http://127.0.0.1:8080, the ssh tunnel
    model: str                     # the model file name, echoed in every request
    timeout_s: float
    max_tokens: int                # thinking plus answer
    sampling: Mapping[str, float]  # the model card's thinking-mode settings (temperature, ...)
    enable_thinking: bool

    def __post_init__(self) -> None:
        u = urllib.parse.urlsplit(self.base_url)
        if u.scheme != "http" or u.hostname not in LOOPBACK_HOSTS or u.path not in ("", "/"):
            raise ValueError("base_url must be http://<loopback>:<port> (the ssh tunnel), not %r"
                             % self.base_url)
        if self.timeout_s <= 0 or self.max_tokens <= 0:
            raise ValueError("timeout_s and max_tokens must be positive")
        allowed = {"temperature", "top_p", "top_k", "min_p", "presence_penalty",
                   "repeat_penalty", "frequency_penalty"}
        extra = set(self.sampling) - allowed
        if extra:
            raise ValueError("unknown sampling keys %s" % sorted(extra))


def http_transport(base_url: str, method: str, path: str, body: Optional[bytes],
                   timeout_s: float, key: str, try_: int) -> Tuple[int, bytes]:
    req = urllib.request.Request(base_url.rstrip("/") + path, data=body, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        if e.code >= 500:
            raise TransportError("HTTP %d" % e.code) from e
        return e.code, e.read()
    except (urllib.error.URLError, socket.timeout, ConnectionError) as e:
        raise TransportError("%s: %s" % (type(e).__name__, e)) from e


def call_seed(key: str, repeat: int, retry: bool) -> int:
    """The plan's per-request seed: ``zlib.crc32(call key) + repeat`` (stable across runs)."""
    return zlib.crc32((key + "/retry" if retry else key).encode("utf-8")) + repeat


def answer_text(content: str) -> str:
    """The message content without any inline thinking block."""
    return THINK_RE.sub("", content).strip()


@dataclass
class CallResult:
    key: str
    valid: bool
    output: Optional[Dict[str, Any]]   # parse_output's normalised output, None if invalid
    tries: List[Dict[str, Any]]        # the ledger lines, one per try
    reasoning: List[str]               # the thinking text of each try that got a response


class LocalClient:
    """Writer calls for one arm. Not thread-safe: run one client per worker thread, each with its
    own ``log_dir`` or a lock around ``call`` (the logs are appended without locking)."""

    def __init__(self, cfg: ServerConfig, arm: str, log_dir: str,
                 transport: Optional[Transport] = None) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", arm):
            raise ValueError("bad arm name %r" % arm)
        self.cfg, self.arm = cfg, arm
        self.ledger_path = os.path.join(log_dir, "ledger.jsonl")
        pdir = os.path.join(log_dir, "payloads", arm)
        os.makedirs(pdir, exist_ok=True)
        self.requests_path = os.path.join(pdir, "requests.jsonl")
        self.responses_path = os.path.join(pdir, "responses.jsonl")
        if transport is None:
            def transport(method, path, body, timeout_s, key, try_):
                return http_transport(cfg.base_url, method, path, body, timeout_s, key, try_)
        self.transport = transport

    # ------------------------------------------------------------------------- requests

    def request_body(self, messages: Sequence[Mapping[str, str]],
                     cluster_ids: Sequence[str], kind: str, seed: int) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.cfg.model,
            "messages": [dict(m) for m in messages],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "memory_writer_%s" % kind, "strict": True,
                "schema": schema.output_schema(sorted(cluster_ids), kind)}},
            "max_tokens": self.cfg.max_tokens,
            "seed": seed,
            "stream": False,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": self.cfg.enable_thinking},
        }
        body.update(self.cfg.sampling)
        return body

    def call(self, key: str, messages: Sequence[Mapping[str, str]],
             cluster_ids: Sequence[str], kind: str, repeat: int) -> CallResult:
        """One writer step (see the module docstring for the retry and error rules)."""
        res = CallResult(key=key, valid=False, output=None, tries=[], reasoning=[])
        for try_ in (0, 1):
            seed = call_seed(key, repeat, retry=try_ == 1)
            body = self.request_body(messages, cluster_ids, kind, seed)
            line, output, reasoning = self._try(key, try_, seed, body, cluster_ids, kind)
            res.tries.append(line)
            if reasoning is not None:
                res.reasoning.append(reasoning)
            if line["valid"]:
                res.valid, res.output = True, output
                break
        if not res.valid and any(t["error"] in NOT_MODEL_ERRORS for t in res.tries):
            raise ServerError("%s: no valid answer and a server-side failure (%s)"
                              % (key, "; ".join("%s: %s" % (t["error"], t["detail"])
                                                for t in res.tries if t["error"])))
        return res

    def _try(self, key: str, try_: int, seed: int, body: Dict[str, Any],
             cluster_ids: Sequence[str], kind: str
             ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], Optional[str]]:
        # Insertion order, never sort_keys: llama-server's grammar follows the schema's key
        # order, and sorting puts "cluster" before "op", so only `clear` ops could finish.
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        sha = hashlib.sha256(raw).hexdigest()
        _append(self.requests_path, {"key": key, "try": try_, "sha256": sha, "body": body})
        line: Dict[str, Any] = {
            "arm": self.arm, "key": key, "try": try_, "seed": seed, "sha256": sha,
            "bytes_out": len(raw), "bytes_in": 0, "status": None, "wall_s": None,
            "prompt_tokens": None, "cached_tokens": None, "completion_tokens": None,
            "prompt_ms": None, "predicted_ms": None, "prompt_tok_s": None,
            "decode_tok_s": None, "finish_reason": None, "reasoning_chars": 0,
            "truncated": False, "valid": False, "error": None, "detail": ""}
        t0 = time.monotonic()
        try:
            status, resp = self.transport("POST", CHAT_PATH, raw, self.cfg.timeout_s, key, try_)
        except TransportError as e:
            line.update(wall_s=round(time.monotonic() - t0, 3), error="transport",
                        detail=str(e))
            _append(self.responses_path, {"key": key, "try": try_, "error": str(e)})
            _append(self.ledger_path, line)
            return line, None, None
        line.update(wall_s=round(time.monotonic() - t0, 3), status=status, bytes_in=len(resp))
        try:
            rj = json.loads(resp.decode("utf-8"))
        except ValueError:
            rj = None
        _append(self.responses_path, {"key": key, "try": try_, "status": status,
                                      "body": rj if rj is not None
                                      else resp.decode("utf-8", "replace")})
        if status != 200:
            line.update(error="http", detail="HTTP %d" % status)
            _append(self.ledger_path, line)
            raise RequestError("%s: HTTP %d: %s" % (key, status, resp[:300]))
        output, reasoning = None, None
        try:
            choice = rj["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            inline = THINK_RE.findall(content)
            if inline:
                reasoning += "".join(inline)
            usage = rj.get("usage") or {}
            timings = rj.get("timings") or {}
            line.update(
                finish_reason=choice.get("finish_reason"),
                truncated=choice.get("finish_reason") == "length",
                reasoning_chars=len(reasoning),
                prompt_tokens=usage.get("prompt_tokens"),
                cached_tokens=(usage.get("prompt_tokens_details") or {}).get(
                    "cached_tokens", timings.get("cache_n")),
                completion_tokens=usage.get("completion_tokens"),
                prompt_ms=timings.get("prompt_ms"), predicted_ms=timings.get("predicted_ms"),
                prompt_tok_s=timings.get("prompt_per_second"),
                decode_tok_s=timings.get("predicted_per_second"))
        except (TypeError, KeyError, IndexError) as e:
            line.update(error="response", detail="malformed response: %r" % (e,))
            _append(self.ledger_path, line)
            return line, None, reasoning
        try:
            output = schema.parse_output(answer_text(content), cluster_ids, kind)
            line["valid"] = True
        except schema.SchemaError as e:
            line.update(error="invalid", detail=str(e)[:300])
        _append(self.ledger_path, line)
        return line, output, reasoning

    # ---------------------------------------------------------------------- server info

    def tokenize(self, text: str) -> int:
        """The server's token count of ``text`` (for the pilot's prompt-size measurement)."""
        status, resp = self.transport("POST", "/tokenize",
                                      json.dumps({"content": text}).encode("utf-8"),
                                      self.cfg.timeout_s, "tokenize", 0)
        if status != 200:
            raise RequestError("tokenize: HTTP %d" % status)
        return len(json.loads(resp.decode("utf-8"))["tokens"])

    def props(self) -> Dict[str, Any]:
        """The server's ``/props`` (model path, slots, chat template), for the load check."""
        status, resp = self.transport("GET", "/props", None, self.cfg.timeout_s, "props", 0)
        if status != 200:
            raise RequestError("props: HTTP %d" % status)
        return json.loads(resp.decode("utf-8"))


def _append(path: str, obj: Mapping[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, sort_keys=True, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------------- ledger

def read_ledger(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def ledger_totals(lines: Iterable[Mapping[str, Any]], warmup_calls: int) -> Dict[str, Any]:
    """Per-arm totals of a ledger.

    A call is identified by (arm, key). A resumed run can append a call again: each ``try == 0``
    line starts a new attempt at it, and only the call's last attempt decides its outcome.
    - ``tries``, bytes, tokens, ``truncated_tries``, ``transport_errors`` (timeouts, refused
      connections, 5xx), ``http_errors`` (4xx) and ``wall_s`` count every line: they are cost.
    - ``calls``, ``valid_calls`` and ``schema_valid`` count the calls whose last attempt the
      model fully answered: a valid try, or two schema-invalid tries. A last attempt that ended
      without a valid answer because of the server (a transport, HTTP or malformed-response
      error on some try) is an ``aborted_call`` and stays out of ``schema_valid``: it says
      nothing about the writer.
    - ``retries`` counts the last attempts that used the second try (aborted ones included),
      so a resume doesn't count an earlier attempt's retry again; ``resumed_calls`` counts the
      calls with more than one attempt.

    ``decode_tok_s_per_slot`` is the steady-state decode speed the fallback rule reads:
    generated tokens over the server's decode time, summed over every try of every call after
    the first ``warmup_calls`` of the arm (in ledger order); None without timings.
    """
    arms: Dict[str, Dict[str, Any]] = {}
    calls: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for ln in lines:
        a = arms.setdefault(ln["arm"], {
            "tries": 0, "bytes_out": 0, "bytes_in": 0, "prompt_tokens": 0, "cached_tokens": 0,
            "completion_tokens": 0, "truncated_tries": 0, "transport_errors": 0,
            "http_errors": 0, "wall_s": 0.0, "_dec_n": 0, "_dec_ms": 0.0})
        ac = calls.setdefault(ln["arm"], {})
        c = ac.setdefault(ln["key"], {"index": len(ac), "attempts": []})
        if ln["try"] == 0 or not c["attempts"]:
            c["attempts"].append([])
        c["attempts"][-1].append(ln)
        a["tries"] += 1
        a["bytes_out"] += ln["bytes_out"]
        a["bytes_in"] += ln["bytes_in"]
        for f in ("prompt_tokens", "cached_tokens", "completion_tokens"):
            a[f] += ln[f] or 0
        a["truncated_tries"] += 1 if ln["truncated"] else 0
        a["transport_errors"] += 1 if ln["error"] == "transport" else 0
        a["http_errors"] += 1 if ln["error"] == "http" else 0
        a["wall_s"] += ln["wall_s"] or 0.0
        if (c["index"] >= warmup_calls and ln["predicted_ms"]
                and ln["completion_tokens"] is not None):
            a["_dec_n"] += ln["completion_tokens"]
            a["_dec_ms"] += ln["predicted_ms"]
    for arm, a in arms.items():
        a.update(calls=0, valid_calls=0, aborted_calls=0, retries=0, resumed_calls=0)
        for c in calls[arm].values():
            last = c["attempts"][-1]
            a["resumed_calls"] += 1 if len(c["attempts"]) > 1 else 0
            a["retries"] += 1 if any(t["try"] > 0 for t in last) else 0
            if any(t["valid"] for t in last):
                a["calls"] += 1
                a["valid_calls"] += 1
            elif any(t["error"] in NOT_MODEL_ERRORS for t in last):
                a["aborted_calls"] += 1
            else:
                a["calls"] += 1
        n, ms = a.pop("_dec_n"), a.pop("_dec_ms")
        a["decode_tok_s_per_slot"] = round(n / (ms / 1000.0), 3) if ms else None
        a["schema_valid"] = a["valid_calls"] / a["calls"] if a["calls"] else None
        a["wall_s"] = round(a["wall_s"], 3)
    return arms
