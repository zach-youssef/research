"""The shared prompt (``prompt.py``) shows the writer what the plan says, and nothing else.

- Name switch: withheld, the game name appears nowhere in the messages; shown, it appears in
  the user message. The system prompt is the same string in every condition and mode.
- Lossless for the evidence: C's three decisive event types, parsed back out of the rendered
  text, equal what ``baselines`` reads from the summaries (on the smoke's games and 8 FULL
  ones), and every death, score event and contact gets one line.
- Modes: an incremental call shows only the latest attempt and the table; a history call shows
  attempts 1..k and no table; the probe (k=0) shows no attempt; insights appear only when
  given. Bad argument combinations raise, and so does a summary field the rendering doesn't know.
- No leak: the system prompt restates the legend only. Phrases from the synthetic genre's
  rules (``synth/genre.py``) and the simulator's confounds (``synth/generate.py``) must not
  appear anywhere in ``prompt.py``.
- Answer size: ``prompt.answer_sizes`` estimates the answer per mode (L's edit delta; the probe
  and Lh write a whole table). It is a report against ``max_tokens``, not an assert: the full-table
  answers exceed 3,072 with thinking, which is W3's to size. The check asserts only that the
  biggest call plus thinking plus the biggest answer fits a slot at ``--parallel 1``.
- Size, per server slot (``prompt.slot_fit``: ``n_ctx // n_parallel`` holds the prompt and the
  ``ANSWER_TOKENS`` answer budget, 2,048 thinking + ~1K answer, the smoke's ``max_tokens``):
  on all 48 FULL tier S games, every incremental and history call fits one slot of the 32K
  context at ``--parallel 1``. At the plan's ``--parallel 4`` (8K slots) the check reports the
  share that fits rather than failing: the server config is W3's call. By ``approx_tokens``.
"""

from __future__ import annotations

import re
from collections import Counter

import _util  # noqa: F401  (puts src/ on sys.path)

import prompt
import schema
import synth
import synth.generate
import synth.genre
from score import baselines

CTX = 32768
PLAN_PARALLEL = 4
ANSWER_TOKENS = 3072   # the smoke's max_tokens: thinking plus answer
THINKING_TOKENS = 2048
# Genre rules and simulator confounds, as written in synth/genre.py and synth/generate.py, and
# the hints an earlier prompt draft derived from them. None may reach the writer's prompt.
LEAK_PHRASES = [
    "small fast red", "small, fast, red", "heading down kill", "kill on contact", "decoy",
    "cancel", "explosion", "invulnerab", "respawn", "out of contact", "crowd",
    "never involved", "first few seconds", "red or pink things", "air enemy", "ground enemy",
    "hazard",
    # Stems that catch a paraphrase of the same hints (review W5-2).
    "invincib", "killer", "bystander", "most of the time",
]
NAME = "Strikers 1945"


def _parsed_evidence(texts):
    """C's evidence, read back from rendered summaries."""
    deaths, contact, shot = Counter(), set(), set()
    for text in texts:
        section = None
        for ln in text.split("\n"):
            if ln.startswith(("Deaths", "Score events", "Contacts")):
                section = ln.split(" ")[0]
                continue
            if section == "Deaths":
                m = re.search(r" overlap (\S+) ", ln)
                if m.group(1) != "none":
                    deaths[m.group(1)] += 1
            elif section == "Score":
                shot.update(t[:-1] for t in ln.split(" ")[2:] if t.endswith("*"))
            elif section == "Contacts" and ln.endswith(" v"):
                contact.add(ln.split(" ")[1])
    return deaths, contact, shot


def _game(seed, cfg):
    g = synth.generate_game(seed, cfg)
    h = synth.simulate_history(g, cfg)
    return g, h, [a["summary"] for a in h["attempts"]]


def _contents(msgs):
    return "\n".join(m["content"] for m in msgs)


def run():
    n = 0
    # Token estimate on hand cases.
    for text, want in (("c17 123", 6), ("Deaths: none", 3), ("abcdefghijklm", 3)):
        got = prompt.approx_tokens(text)
        assert got == want, "approx_tokens(%r) = %d, want %d" % (text, got, want)
    games = [_game(s, synth.SMOKE) for s in range(2)] + [_game(s, synth.FULL) for s in range(8)]
    for g, h, sums in games:
        ids = h["cluster_ids"]
        k = len(sums)
        desc = synth.descriptors(g, h, k)
        table = baselines.counting_table(sums, ids)
        base = dict(k=k, descriptors=desc, summaries=sums)
        withheld = prompt.build_messages(mode="incremental", table=table, name_shown=False,
                                         game_name=None, **base)
        shown = prompt.build_messages(mode="incremental", table=table, name_shown=True,
                                      game_name=NAME, **base)
        hist = prompt.build_messages(mode="history", table=None, name_shown=False,
                                     game_name=None, **base)
        for msgs in (withheld, shown, hist):
            assert [m["role"] for m in msgs] == ["system", "user"]
            assert msgs[0]["content"] == prompt.SYSTEM_PROMPT
        assert NAME not in _contents(withheld) and NAME not in _contents(hist)
        assert "title is withheld" in withheld[1]["content"]
        assert NAME in shown[1]["content"]
        assert (withheld[1]["content"].split("\n", 1)[1] == shown[1]["content"].split("\n", 1)[1]
                ), "the name conditions differ beyond the first line"
        for cid in ids:
            assert re.search(r"^%s " % cid, withheld[1]["content"], re.M), cid
        # Incremental: the latest attempt and the table only.
        u = withheld[1]["content"]
        assert ("Attempt %d:" % k) in u and ("Attempt %d:" % (k - 1)) not in u
        assert "Current table" in u and "Rules learned" not in u
        # History: every attempt, no table.
        uh = hist[1]["content"]
        assert all(("Attempt %d:" % i) in uh for i in range(1, k + 1))
        assert "Current table" not in uh
        # Lossless for C's evidence, and one line per event.
        rendered = [prompt.render_summary(s) for s in sums]
        assert _parsed_evidence(rendered) == baselines._evidence(sums), g["game_id"]
        for s, r in zip(sums, rendered):
            want = 4 + len(s["deaths"]) + len(s["score_events"]) + len(s["contacts"])
            assert len(r.split("\n")) == want, (g["game_id"], s["attempt"])
        n += 1
    # Probe, insights and argument errors, on the first smoke game.
    g, h, sums = games[0]
    desc0 = synth.descriptors(g, h, 0)
    probe = prompt.build_messages(mode="incremental", k=0, descriptors=desc0, summaries=[],
                                  table=schema.empty_table(), name_shown=False, game_name=None)
    assert "Attempt " not in probe[1]["content"].replace("No attempt", "")
    assert "Current table: empty" in probe[1]["content"]
    ins = ["large slow green things heading up give points when shot"]
    lx = prompt.build_messages(mode="incremental", k=1, descriptors=desc0, summaries=sums[:1],
                               table=schema.empty_table(), name_shown=False, game_name=None,
                               insights=ins)
    assert ("- " + ins[0]) in lx[1]["content"]
    bad = [
        dict(mode="history", k=1, summaries=sums[:1], table=schema.empty_table(),
             name_shown=False, game_name=None),
        dict(mode="incremental", k=1, summaries=sums[:1], table=None, name_shown=False,
             game_name=None),
        dict(mode="incremental", k=1, summaries=sums[:1], table=schema.empty_table(),
             name_shown=True, game_name=None),
        dict(mode="incremental", k=2, summaries=sums[:1], table=schema.empty_table(),
             name_shown=False, game_name=None),
        dict(mode="incremental", k=2, summaries=[sums[1], sums[0]],
             table=schema.empty_table(), name_shown=False, game_name=None),
        dict(mode="history", k=0, summaries=[], table=None, name_shown=False, game_name=None),
        dict(mode="other", k=1, summaries=sums[:1], table=schema.empty_table(),
             name_shown=False, game_name=None),
    ]
    for kw in bad:
        try:
            prompt.build_messages(descriptors=desc0, **kw)
        except ValueError:
            continue
        raise AssertionError("build_messages accepted %r" % ({k: v for k, v in kw.items()
                                                              if k != "summaries"},))
    # Unknown summary fields raise instead of silently missing the prompt; ids sort by number.
    extra = [dict(sums[0], hint=1)]
    if sums[0]["deaths"]:
        extra.append(dict(sums[0], deaths=[dict(sums[0]["deaths"][0], cause="x")]))
    for s in extra:
        try:
            prompt.render_summary(s)
        except ValueError:
            continue
        raise AssertionError("render_summary accepted an unknown field")
    assert sorted(["c10", "x1", "c2", "c0"], key=prompt.id_order) == ["c0", "c2", "c10", "x1"]
    # No leak: the prompt module carries none of the generator's rules or confounds.
    def flat(path):  # lower case, line continuations and wraps folded to single spaces
        with open(path, encoding="utf-8") as f:
            return " ".join(f.read().replace("\\\n", " ").lower().split())

    src = flat(prompt.__file__)
    leaked = [ph for ph in LEAK_PHRASES if ph in src]
    assert not leaked, "prompt.py contains generator phrases %s" % leaked
    assert "small, fast, red or pink things heading down kill" in flat(synth.genre.__file__), \
        "LEAK_PHRASES is stale against synth/genre.py"
    assert "bullets cancelled" in flat(synth.generate.__file__), \
        "LEAK_PHRASES is stale against synth/generate.py"
    # The same scan over the messages one call of each mode builds (a hint put into the user
    # message by a runner would bypass the source scan). Review is still the real guard.
    for name, msgs in (("withheld", withheld), ("shown", shown), ("history", hist),
                       ("probe", probe), ("insights", lx)):
        text = " ".join(_contents(msgs).lower().split())
        leaked = [ph for ph in LEAK_PHRASES if ph in text]
        assert not leaked, "the %s messages contain generator phrases %s" % (name, leaked)
    # Slot fit: the rule, then every call at --parallel 1 and the share at the plan's 4.
    assert prompt.slot_fit(8192 - ANSWER_TOKENS, n_ctx=CTX, n_parallel=4,
                           answer_tokens=ANSWER_TOKENS)
    assert not prompt.slot_fit(8193 - ANSWER_TOKENS, n_ctx=CTX, n_parallel=4,
                               answer_tokens=ANSWER_TOKENS)
    for kw in (dict(n_ctx=0, n_parallel=4), dict(n_ctx=CTX, n_parallel=0)):
        try:
            prompt.slot_fit(1, answer_tokens=0, **kw)
        except ValueError:
            continue
        raise AssertionError("slot_fit accepted %r" % kw)
    # The dense table answer parses (so its size estimate is a real answer's).
    dense = prompt.dense_edits(games[0][1]["cluster_ids"])
    schema.parse_output(prompt._answer(dense), games[0][1]["cluster_ids"], "writer")
    sizes = prompt.call_tokens(range(48))
    ans = prompt.answer_sizes(range(48))
    notes = []
    for mode in ("incremental", "history"):
        xs = sizes[mode]
        assert prompt.slot_fit(max(xs), n_ctx=CTX, n_parallel=1, answer_tokens=ANSWER_TOKENS), \
            "%s call ~%d tokens + %d > %d" % (mode, max(xs), ANSWER_TOKENS, CTX)
        share = sum(prompt.slot_fit(x, n_ctx=CTX, n_parallel=PLAN_PARALLEL,
                                    answer_tokens=ANSWER_TOKENS) for x in xs) / len(xs)
        notes.append("%s max ~%d, %.1f%% fit a %d-token slot" % (
            mode, max(xs), 100 * share, CTX // PLAN_PARALLEL))
    # The answer estimates, as a report: the probe and Lh write a whole table, L an edit delta.
    # At --parallel 1 the biggest prompt plus thinking plus the biggest answer must still fit
    # the slot (the server's config is W3's; max_tokens per mode is W3's open item).
    big = max(ans["probe"] + ans["Lh"] + ans["L"])
    for mode in ("incremental", "history"):
        assert prompt.slot_fit(max(sizes[mode]), n_ctx=CTX, n_parallel=1,
                               answer_tokens=THINKING_TOKENS + big), \
            "%s call ~%d + thinking + answer ~%d > %d" % (mode, max(sizes[mode]), big, CTX)
    for mode in ("L", "probe", "Lh"):
        xs = ans[mode]
        notes.append("%s answer max ~%d (+%d thinking vs max_tokens %d; %.0f%% over)" % (
            mode, max(xs), THINKING_TOKENS, ANSWER_TOKENS,
            100 * sum(x + THINKING_TOKENS > ANSWER_TOKENS for x in xs) / len(xs)))
    return "%d games; %s (est.)" % (n, "; ".join(notes))
