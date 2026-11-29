"""The smoke's recorded responses: ``fixtures/smoke_recorded.json``, served by
``recorded.RecordedTransport`` to the smoke's writer client.

No model has run yet (the server is W3's), so the responses are made here, not captured: each
is the llama-server envelope (``recorded.envelope``) around the edits that turn the table into
C's table after that attempt, with fixed token counts and a 20 tok/s decode time. One call
(``s000`` attempt 2) first answers with an insight that names a cluster id, so the smoke goes
through the retry. Once the pilot has real responses, a captured set can replace this one.

Each call also records its request (``expect``: the attempt number and the sha256 of the
messages the smoke's writer step must send, built here independently of ``smoke.py`` with
``prompt.build_messages`` over the table the previous recorded answers made), and
``RecordedTransport`` refuses any other request, so a wrong or broken prompt fails the smoke.

``check_clients_stub`` asserts the committed file equals ``build()``; after a change to the
generator, the baselines, the prompt or this file, regenerate it with ``python
smoke_fixture.py``.

Keys: ``S/<game id>/w/k<k>/r0``, the smoke's call keys.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

import prompt  # noqa: E402
import schema  # noqa: E402
import synth  # noqa: E402
from score import baselines  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from recorded import envelope, messages_sha256  # noqa: E402

PATH = os.path.join(os.path.dirname(os.path.realpath(__file__)), "fixtures",
                    "smoke_recorded.json")
SEEDS = (0, 1)
RETRY_KEY = "S/s000/w/k2/r0"
PROMPT_TOKENS, CACHED_TOKENS, DECODE_TOK_S = 3000, 1100, 20.0


def call_key(game_id: str, k: int, repeat: int) -> str:
    return "S/%s/w/k%d/r%d" % (game_id, k, repeat)


def _entry(out):
    content = json.dumps(out, sort_keys=True)
    n = prompt.approx_tokens(content)
    return {"status": 200, "body": envelope(
        content, reasoning="(recorded stub: no thinking)", prompt_tokens=PROMPT_TOKENS,
        cached_tokens=CACHED_TOKENS, completion_tokens=n, prompt_ms=950.0,
        predicted_ms=round(1000.0 * n / DECODE_TOK_S, 1), model="recorded-stub")}


def build():
    calls, expect = {}, {}
    for seed in SEEDS:
        g = synth.generate_game(seed, synth.SMOKE)
        h = synth.simulate_history(g, synth.SMOKE)
        ids = h["cluster_ids"]
        sums = [a["summary"] for a in h["attempts"]]
        table = schema.empty_table()
        for k in range(1, len(sums) + 1):
            target = baselines.counting_table(sums[:k], ids)
            good = {"edits": schema.table_to_edits(target, 0.8),
                    "insights": ["stand-in: counting rules"]}
            key = call_key(g["game_id"], k, 0)
            msgs = prompt.build_messages(
                mode="incremental", k=k, descriptors=synth.descriptors(g, h, k),
                summaries=sums[:k], table=table, name_shown=False, game_name=None)
            expect[key] = {"attempt": k, "messages_sha256": messages_sha256(msgs)}
            table = schema.apply_edits(table, schema.parse_output(good, ids, "writer")["edits"],
                                       ids)
            entries = [_entry(good)]
            if key == RETRY_KEY:
                entries.insert(0, _entry({"edits": [], "insights": ["%s kills" % ids[0]]}))
            calls[key] = entries
    return {"note": "made by smoke_fixture.py, not captured from a model (see its docstring)",
            "calls": calls, "expect": expect}


def load():
    with open(PATH, encoding="utf-8") as f:
        return json.load(f)


def dump(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=True) + "\n"


if __name__ == "__main__":
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with open(PATH, "w", encoding="utf-8") as f:
        f.write(dump(build()))
    print(PATH)
