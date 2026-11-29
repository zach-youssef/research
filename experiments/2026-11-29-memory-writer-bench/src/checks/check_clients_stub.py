"""The local client against recorded responses (``recorded.RecordedTransport``), no network.

- The request: the model, ``seed = crc32(key) + repeat`` (``crc32(key + "/retry")`` on the
  retry), the output schema pinned to the call's ids, the sampling settings, ``max_tokens``,
  the thinking switch and the messages, as sent.
- Validation and the one retry: a valid first try is one request; an invalid output (an
  insight naming a cluster id, non-JSON, an unknown cluster id), a malformed response or a
  transport error gets exactly one retry; two schema-invalid tries give an invalid call, unless
  one try failed on the server's side (a transport error or malformed response) and none is
  valid (``ServerError``: "i", "j", "m", agreeing with the ledger's aborted calls); an HTTP 4xx
  raises at once (``RequestError``).
  An inline ``<think>`` block is removed from the answer and kept as thinking; a
  ``finish_reason`` of ``length`` is flagged as truncated.
- Recorded requests: with ``expect``, the transport answers only the recorded request (its
  attempt number and messages hash) and fails on any other.
- The guard: a non-loopback ``base_url`` (or https, or an unknown sampling key) is refused.
- The payload log: one request line per HTTP request, its body and sha256 equal to the bytes
  the transport got, written before the send (so the 4xx request is logged too).
- The key order: the serialized request keeps every schema's `properties` in insertion order
  (`op` first in each edit variant, never sorted), for the writer and x18 outputs (L, the
  probe and Lh all send the writer schema), and the ledger's sha256 is the hash of those bytes.
- The ledger arithmetic: ``ledger_totals`` over this set of calls gives hand-computed totals,
  with the warm-up call left out of the decode speed. Calls the server failed (two transport
  errors, a half-failed call, a 4xx) are aborted, not schema-invalid; resuming the aborted
  call "e" later (the ledger then holds two attempts at it) replaces its outcome and doesn't
  count its first attempt's retry again.
- The smoke's recorded responses (``fixtures/smoke_recorded.json``) are current: equal to what
  ``smoke_fixture.build()`` makes now.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import zlib

import _util  # noqa: F401  (puts src/ on sys.path)

import schema
from clients import local
import smoke_fixture
from recorded import RecordedTransport, envelope, messages_sha256

IDS = ["c1", "c2", "c10"]
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "user"}]
GOOD = {"edits": [{"op": "set", "cluster": "c10", "field": "contact", "value": "death",
                   "confidence": 0.7}], "insights": ["big slow grey things take many hits"]}


def cfg(base_url="http://127.0.0.1:8080", sampling=SAMPLING):
    return local.ServerConfig(base_url=base_url, model="qwen-test.gguf", timeout_s=30.0,
                              max_tokens=3072, sampling=sampling, enable_thinking=True)


def ok(content, n, ms, finish="stop", reasoning="thinking..."):
    return {"status": 200, "body": envelope(
        content if isinstance(content, str) else json.dumps(content), reasoning=reasoning,
        prompt_tokens=1000, cached_tokens=600, completion_tokens=n, prompt_ms=400.0,
        predicted_ms=ms, finish_reason=finish)}


BAD_INSIGHT = {"edits": [], "insights": ["c2 kills on contact"]}
UNKNOWN_ID = {"edits": [{"op": "set", "cluster": "c99", "field": "contact", "value": "death",
                         "confidence": 0.5}], "insights": []}
CALLS = {
    "a": [ok(GOOD, 100, 1000.0)],
    "b": [ok(BAD_INSIGHT, 50, 2500.0), ok(GOOD, 100, 5000.0)],
    "c": [ok("not json {", 40, 2000.0), ok(UNKNOWN_ID, 60, 3000.0)],
    "d": [{"transport_error": "timed out"}, ok(GOOD, 100, 5000.0)],
    "e": [{"transport_error": "refused"}, {"transport_error": "refused"}],
    "f": [{"status": 400, "body": {"error": {"code": 400, "message": "context too long"}}}],
    "g": [ok("<think>inline plan</think>\n" + json.dumps(GOOD), 80, 4000.0, finish="length",
             reasoning="")],
    "h": [{"status": 200, "body": {"foo": 1}}, ok(GOOD, 100, 5000.0)],
    # Half-failed calls: a server-side failure on one try and no valid answer on the other.
    "i": [{"transport_error": "timed out"}, ok(UNKNOWN_ID, 60, 3000.0)],
    "j": [{"status": 200, "body": {"foo": 1}}, {"status": 200, "body": {"foo": 2}}],
    "m": [ok(BAD_INSIGHT, 50, 2500.0), {"transport_error": "timed out"}],
}


def _raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc:
        return
    raise AssertionError("%s not raised" % exc.__name__)


class _Obj(list):
    """A JSON object as its (key, value) pairs in the order sent."""


def _check_key_order():
    """The bytes sent keep the schema's key order (llama-server's grammar follows it)."""
    for kind in ("writer", "x18"):
        for ids in (IDS, ["c10"]):
            with tempfile.TemporaryDirectory() as d:
                tr = RecordedTransport({"k": [ok(GOOD if kind == "writer" else {"edits": GOOD["edits"]}, 10, 100.0)]})
                cl = local.LocalClient(cfg(), "L", d, transport=tr)
                cl.call("k", MESSAGES, ids, kind, repeat=0)
                raw = tr.received[0]["raw"]
                sent = json.loads(raw.decode("utf-8"), object_pairs_hook=_Obj)
                want = cl.request_body(MESSAGES, ids, kind, tr.received[0]["body"]["seed"])
                assert raw == json.dumps(want, ensure_ascii=False).encode("utf-8")
                lines = local.read_ledger(os.path.join(d, "ledger.jsonl"))
                assert lines[0]["sha256"] == hashlib.sha256(raw).hexdigest()

                def walk(node, found):
                    if isinstance(node, _Obj):
                        for k, v in node:
                            if k == "properties":
                                found.append([pk for pk, _ in v])
                            walk(v, found)
                    elif isinstance(node, list):
                        for x in node:
                            walk(x, found)
                found = []
                walk(sent, found)
                variants = [f for f in found if "op" in f]
                assert len(variants) == 8, len(variants)
                assert all(f[0] == "op" for f in variants), variants
                assert sum(f[0] == "edits" for f in found) == 1, found


def run():
    _check_key_order()
    with open(smoke_fixture.PATH, encoding="utf-8") as f:
        assert f.read() == smoke_fixture.dump(smoke_fixture.build()), \
            "fixtures/smoke_recorded.json is stale: run checks/smoke_fixture.py"
    _raises(ValueError, cfg, base_url="http://192.168.1.5:8080")
    _raises(ValueError, cfg, base_url="https://127.0.0.1:8080")
    _raises(ValueError, cfg, base_url="http://127.0.0.1:8080/v1")
    _raises(ValueError, cfg, sampling={"temp": 0.6})
    with tempfile.TemporaryDirectory() as d:
        tr = RecordedTransport(CALLS)
        cl = local.LocalClient(cfg(), "L", d, transport=tr)
        res = {}
        for key in "abcdgh":
            res[key] = cl.call(key, MESSAGES, IDS, "writer", repeat=1)
        _raises(local.ServerError, cl.call, "e", MESSAGES, IDS, "writer", repeat=1)
        _raises(local.RequestError, cl.call, "f", MESSAGES, IDS, "writer", repeat=1)
        for key in "ijm":   # no valid answer and a server-side failure: aborted, not invalid
            _raises(local.ServerError, cl.call, key, MESSAGES, IDS, "writer", repeat=1)
        assert not tr.unused()

        # The request as sent.
        r0 = tr.received[0]
        b = r0["body"]
        assert r0["key"] == "a" and r0["try"] == 0 and r0["timeout_s"] == 30.0
        assert b["model"] == "qwen-test.gguf" and b["max_tokens"] == 3072
        assert b["messages"] == MESSAGES and b["stream"] is False
        assert b["chat_template_kwargs"] == {"enable_thinking": True}
        assert {k: b[k] for k in SAMPLING} == SAMPLING
        assert b["seed"] == zlib.crc32(b"a") + 1
        rf = b["response_format"]
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["schema"] == schema.output_schema(sorted(IDS), "writer")
        retry = [r for r in tr.received if r["key"] == "b"][1]
        assert retry["try"] == 1 and retry["body"]["seed"] == zlib.crc32(b"b/retry") + 1

        # Validation and the retry.
        tries = {k: len(v.tries) for k, v in res.items()}
        assert tries == {"a": 1, "b": 2, "c": 2, "d": 2, "g": 1, "h": 2}, tries
        valid = {k: v.valid for k, v in res.items()}
        assert valid == {"a": True, "b": True, "c": False, "d": True, "g": True, "h": True}
        assert res["c"].output is None
        assert [t["error"] for t in res["c"].tries] == ["invalid", "invalid"]
        assert "names a cluster id" in res["b"].tries[0]["detail"]
        assert "unknown cluster id" in res["c"].tries[1]["detail"]
        assert res["d"].tries[0]["error"] == "transport"
        assert res["h"].tries[0]["error"] == "response"
        want = schema.parse_output(GOOD, IDS, "writer")
        for k in "abdgh":
            assert res[k].output == want, k
        assert res["g"].tries[0]["truncated"] and res["g"].reasoning == ["inline plan"]
        assert res["a"].reasoning == ["thinking..."]

        # The payload log: one line per request, the bytes that were sent.
        pdir = os.path.join(d, "payloads", "L")
        reqs = [json.loads(x) for x in open(os.path.join(pdir, "requests.jsonl"))]
        assert len(reqs) == len(tr.received) == 19, len(reqs)
        for p, r in zip(reqs, tr.received):
            assert (p["key"], p["try"]) == (r["key"], r["try"])
            assert p["body"] == r["body"]
            assert p["sha256"] == hashlib.sha256(r["raw"]).hexdigest()
        resps = [json.loads(x) for x in open(os.path.join(pdir, "responses.jsonl"))]
        assert len(resps) == 19

        # The ledger arithmetic.
        lines = local.read_ledger(os.path.join(d, "ledger.jsonl"))
        assert len(lines) == 19
        assert all(ln["bytes_out"] == len(r["raw"]) and ln["sha256"] == p["sha256"]
                   for ln, r, p in zip(lines, tr.received, reqs))
        tot = local.ledger_totals(lines, warmup_calls=1)
        assert set(tot) == {"L"}
        t = tot["L"]
        # Calls: a b c d g h answered (c invalid); e f i j m aborted. Tries: 13 + i, j, m (2 each).
        expect = {"calls": 6, "aborted_calls": 5, "tries": 19, "retries": 8, "valid_calls": 5,
                  "resumed_calls": 0, "transport_errors": 5, "http_errors": 1,
                  "truncated_tries": 1,
                  "completion_tokens": 100 + 50 + 100 + 40 + 60 + 100 + 80 + 100 + 60 + 50,
                  "prompt_tokens": 10 * 1000, "cached_tokens": 10 * 600,
                  "bytes_out": sum(len(r["raw"]) for r in tr.received)}
        for k, v in expect.items():
            assert t[k] == v, (k, t[k], v)
        assert t["schema_valid"] == 5 / 6
        # Warm-up call "a" left out: 640 tokens over 32 s of decoding.
        assert t["decode_tok_s_per_slot"] == 20.0, t["decode_tok_s_per_slot"]
        assert local.ledger_totals(lines, warmup_calls=0)["L"]["decode_tok_s_per_slot"] == \
            round(740 / 33.0, 3)

        # Recorded requests: the right one is answered, a different prompt or attempt isn't.
        um = [MESSAGES[0], {"role": "user", "content": "Attempt 2: reached stage 1"}]
        exp = {"k": {"attempt": 2, "messages_sha256": messages_sha256(um)}}
        with tempfile.TemporaryDirectory() as d2:
            calls = {"k": [ok(GOOD, 10, 500.0)]}
            cl2 = local.LocalClient(cfg(), "L", d2,
                                    transport=RecordedTransport(calls, expect=exp))
            assert cl2.call("k", um, IDS, "writer", repeat=0).valid
            for bad in ([MESSAGES[0], {"role": "user", "content": "Attempt 2: reached stage 2"}],
                        [MESSAGES[0], {"role": "user", "content": "Attempt 3: reached stage 1"}]):
                cl2 = local.LocalClient(cfg(), "L", d2,
                                        transport=RecordedTransport(calls, expect=exp))
                _raises(AssertionError, cl2.call, "k", bad, IDS, "writer", repeat=0)
            exp0 = {"k": {"attempt": 0, "messages_sha256": messages_sha256(um)}}
            cl2 = local.LocalClient(cfg(), "L", d2,
                                    transport=RecordedTransport(calls, expect=exp0))
            _raises(AssertionError, cl2.call, "k", um, IDS, "writer", repeat=0)

        # Resume: "e" again after the server came back, appended to the same ledger.
        tr2 = RecordedTransport({"e": [ok(GOOD, 100, 5000.0)]})
        assert local.LocalClient(cfg(), "L", d, transport=tr2).call(
            "e", MESSAGES, IDS, "writer", repeat=1).valid
        t = local.ledger_totals(local.read_ledger(os.path.join(d, "ledger.jsonl")),
                                warmup_calls=1)["L"]
        expect = {"calls": 7, "aborted_calls": 4, "tries": 20, "retries": 7, "valid_calls": 6,
                  "resumed_calls": 1, "transport_errors": 5, "http_errors": 1}
        for k, v in expect.items():
            assert t[k] == v, ("resumed", k, t[k], v)
        assert t["schema_valid"] == 6 / 7 and t["decode_tok_s_per_slot"] == 20.0
    return ("13 calls, 19 requests, 1 resumed: retry, errors, payload log and ledger totals as "
            "expected")
