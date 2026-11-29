"""The shared writer prompt: one system prompt, and a compact text rendering of the inputs.

Every writer arm (L, Lh, Lx and the zero-attempt probe; later any Claude rung) builds its
messages here, so the arms differ only in what the plan says they differ in:

- ``mode="incremental"`` (L, Lx, the probe): the descriptors, the latest attempt's summary and
  the current table; the writer answers with edits to that table. ``k=0`` is the probe:
  descriptors only, an empty table.
- ``mode="history"`` (Lh): the descriptors and the raw summaries of attempts 1..k, no table;
  the writer answers with the edits that build the whole table from an empty one.
- ``insights`` (Lx only): the other game's generic rules, in a block of their own.
- ``name_shown``: the one line that differs between the two prior-knowledge conditions. The
  system prompt is the same byte string in both, so the prefix the server caches is shared.

The system prompt restates the summary legend and the table's fields, and nothing about how
the evidence is generated: tier S is the leak-free control, so the prompt must not carry the
synthetic genre's rules or the simulator's confounds (``checks/check_prompt`` greps for them).
Genre knowledge is the model's own prior, which is what the experiment measures.

The rendering is lossless for everything a scorer or baseline reads (ids, overlap, vanished
clusters and whether a shot overlapped them, contact vanishes, stage, survival), with numbers
shortened: event times to 0.1 s, distances and closing speeds to whole px and px/s. On FULL
tier S games it is about a fifth of the summaries' JSON size. ``python prompt.py --stats
--n-ctx 32768 --n-parallel 4 --answer-tokens 3072 --thinking-tokens 2048`` prints the call
sizes, whether they fit one server slot (``slot_fit``), and the estimated answer size per mode
(L's edit delta; the probe's and Lh's full-table answer) against ``max_tokens``.

``approx_tokens`` is an estimate for Qwen's tokenizer (one token per digit, as Qwen splits
numbers into digits; about one per short word; one per punctuation mark). It isn't the
tokenizer: the pilot measures real counts with ``LocalClient.tokenize``.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

import schema

N_ATTEMPTS = 8          # the plan's protocol: a call after each of attempts 1..8
NEAR_RADIUS_PX = 48     # the plan's r, quoted in the prompt

SYSTEM_PROMPT = """\
You keep a memory table for an agent learning to play a vertical-scrolling shoot-'em-up \
(shmup). The agent plays attempts of one credit each. After each attempt you get a short \
text summary of what happened, and you update the table so the next attempt plays better. \
You never see the screen: only the summaries and the descriptors below.

# What you get
- Clusters: every kind of on-screen object has an opaque id (c17). Ids carry no meaning and \
differ between games. Each cluster has descriptors: size in px (w x h), dominant colours, \
speed (mean and spread, px/s), heading in degrees clockwise from screen-up (180 is straight \
down), the screen region where it appears, and seen = the frames it was on screen so far.
- Attempt summaries:
  - deaths: time, stage, the clusters within %(r)d px of the player at that moment (distance \
in px; closing speed in px/s, positive when approaching) and the cluster overlapping the \
player, if any;
  - score events: time, points gained, and the clusters that vanished in the 10 frames \
before, with * when a player shot overlapped the cluster as it vanished;
  - contacts: the player touching a cluster without dying, with v when the cluster vanished \
on contact;
  - the stage reached, the survival time and whether the game was cleared.
- The current table (in incremental calls), or the whole history of summaries (in history \
calls), as the user message says.

# The table
For each cluster, three fields, each with your confidence in [0, 1]:
- contact: what touching it does to the player: death, harmless, pickup (it is collected), or \
unknown;
- shootable: whether player shots destroy it: yes, no or unknown;
- hits: how many hits it takes to destroy (an integer from 1 to 999), when you can tell.
A strategy for the next attempt:
- text: at most 300 characters of advice;
- priority_targets: cluster ids worth shooting first;
- collect: cluster ids worth collecting, or "all";
- bomb: when to use bombs: never, when_cornered, on_boss, on_timer or freely.
A field you have no evidence for stays unset. Unset and unknown both count as "no" for the \
agent, so only set a field when the evidence supports it.

# Evidence
- An overlap at a death is the strongest evidence that the overlapping cluster kills; \
repeated overlaps are stronger than one.
- A cluster marked * in a score event was probably destroyed by the shot; one without * \
probably was not.
- A cluster that vanished on contact (v) without a death was probably collected.
- A contact without a death is evidence against the cluster being deadly.
- Revise earlier entries when new evidence contradicts them; lower a confidence rather than \
keep a wrong value.

# Your answer
Answer with one JSON object and nothing else:
{"edits": [...], "insights": [...]}
edits is a list of operations, applied in order:
- {"op": "set", "cluster": "c17", "field": "contact", "value": "death", "confidence": 0.8}
  (field contact: death, harmless, pickup or unknown; field shootable: yes, no or unknown; \
field hits: an integer);
- {"op": "clear", "cluster": "c17", "field": "hits"} removes a field;
- {"op": "set_strategy", "field": "bomb", "value": "when_cornered"}
  (fields text, priority_targets, collect, bomb, with the values above).
Use only the cluster ids listed in the user message. Set only what changes; an empty list \
keeps the table as it is. At most %(edits)d edits.
insights is a list of at most %(ins)d generic rules (each at most %(ins_len)d characters) \
that would help on another game of this genre, written in terms of descriptors (size, \
colour, speed, heading, region), never naming a cluster id, as a descriptor pattern followed \
by an affordance: "<size> <speed> <colour> things <heading> <affordance>".
""" % {"r": NEAR_RADIUS_PX, "edits": schema.EDITS_MAX, "ins": schema.INSIGHTS_MAX,
       "ins_len": schema.INSIGHT_LEN_MAX}

MODES = ("incremental", "history")

SUMMARY_KEYS = {"attempt", "stage_reached", "survival_s", "cleared", "deaths", "score_events",
                "contacts"}
RECORD_KEYS = {"deaths": {"t", "stage", "near", "overlap"},
               "score_events": {"t", "delta", "vanished"},
               "contacts": {"t", "cluster", "vanished"}}


def id_order(cid: str):
    """Sort key for cluster ids: ``c<n>`` by number, then any other id as text."""
    if schema.CLUSTER_ID_RE.fullmatch(cid):
        return (0, int(cid[1:]), "")
    return (1, 0, cid)


# ------------------------------------------------------------------------------ rendering

def _num(x: float, nd: int) -> str:
    """``x`` rounded to ``nd`` decimals, without a trailing ``.0`` or ``-0``."""
    s = "%.*f" % (nd, x)
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def render_descriptors(descriptors: Mapping[str, Mapping[str, Any]]) -> str:
    """One line per cluster, in id order: ``c5 6x8 red/pink spd 180±20 hdg 175 top seen 1234``."""
    lines = ["Clusters (id, size px, colours, speed mean±sd px/s, heading deg, region, "
             "frames seen):"]
    for cid in sorted(descriptors, key=id_order):
        d = descriptors[cid]
        w, h = d["size"]
        lines.append("%s %dx%d %s spd %s±%s hdg %s %s seen %d" % (
            cid, w, h, "/".join(d["colours"]), _num(d["speed_mean"], 0), _num(d["speed_sd"], 0),
            _num(d["heading_deg"], 0), d["region"], d["frequency"]))
    return "\n".join(lines)


def render_summary(s: Mapping[str, Any]) -> str:
    """An attempt summary as compact lines (the legend is in the system prompt). A field this
    rendering doesn't know raises, so a new summary field can't silently miss the prompt."""
    if set(s) != SUMMARY_KEYS:
        raise ValueError("summary fields %s, expected %s" % (sorted(s), sorted(SUMMARY_KEYS)))
    for name, keys in RECORD_KEYS.items():
        for r in s[name]:
            if set(r) != keys:
                raise ValueError("%s record fields %s, expected %s"
                                 % (name, sorted(r), sorted(keys)))
    end = "cleared the game" if s["cleared"] else "lost all lives"
    out = ["Attempt %d: reached stage %d, survived %s s, %s." % (
        s["attempt"], s["stage_reached"], _num(s["survival_s"], 1), end)]
    out.append("Deaths (t s, stage, overlap, near id:dist/closing):" if s["deaths"]
               else "Deaths: none")
    for d in s["deaths"]:
        near = " ".join("%s:%s/%s" % (n["cluster"], _num(n["dist"], 0), _num(n["closing"], 0))
                        for n in d["near"])
        out.append("%s st%d overlap %s near %s" % (_num(d["t"], 1), d["stage"],
                                                   d["overlap"] or "none", near or "none"))
    out.append("Score events (t s, +points, vanished; * = under a player shot):"
               if s["score_events"] else "Score events: none")
    for e in s["score_events"]:
        van = " ".join(v["cluster"] + ("*" if v["shot_overlap"] else "") for v in e["vanished"])
        out.append("%s +%d %s" % (_num(e["t"], 1), e["delta"], van or "-"))
    out.append("Contacts without a death (t s, id; v = vanished):" if s["contacts"]
               else "Contacts without a death: none")
    for c in s["contacts"]:
        out.append("%s %s%s" % (_num(c["t"], 1), c["cluster"], " v" if c["vanished"] else ""))
    return "\n".join(out)


def render_table(table: Mapping[str, Any]) -> str:
    """The current table: one line per cluster with any field set, then the strategy."""
    lines = []
    for cid in sorted(table["clusters"], key=id_order):
        c = table["clusters"][cid]
        conf = c.get("conf", {})
        parts = ["%s=%s(%s)" % (f, c[f], _num(conf[f], 2) if f in conf else "?")
                 for f in schema.CLUSTER_FIELDS if f in c]
        lines.append("%s %s" % (cid, " ".join(parts)))
    st = table["strategy"]
    for f in schema.STRATEGY_FIELDS:
        if f in st:
            v = st[f]
            lines.append("strategy %s: %s" % (f, ", ".join(v) if isinstance(v, list) else v))
    if not lines:
        return "Current table: empty"
    return "Current table (field=value(confidence)):\n" + "\n".join(lines)


def render_insights(insights: Sequence[str]) -> str:
    return "Rules learned on another game of this genre:\n" + "\n".join(
        "- " + s for s in insights)


# ------------------------------------------------------------------------------- messages

def build_messages(*, mode: str, k: int, descriptors: Mapping[str, Mapping[str, Any]],
                   summaries: Sequence[Mapping[str, Any]], table: Optional[Mapping[str, Any]],
                   name_shown: bool, game_name: Optional[str],
                   insights: Optional[Sequence[str]] = None) -> List[Dict[str, str]]:
    """The chat messages of one writer call after attempt ``k`` (0: the probe).

    ``summaries`` are attempts 1..k (incremental calls render only the last). ``table`` is the
    current table in incremental mode and must be None in history mode. ``game_name`` is
    required when ``name_shown``, and never rendered otherwise. Every argument but
    ``insights`` is required, so no condition is chosen by a default.
    """
    if mode not in MODES:
        raise ValueError("mode must be one of %s" % (MODES,))
    if not 0 <= k <= N_ATTEMPTS or len(summaries) != k:
        raise ValueError("k=%d with %d summaries" % (k, len(summaries)))
    if [s["attempt"] for s in summaries] != list(range(1, k + 1)):
        raise ValueError("summaries must be attempts 1..k in order")
    if (table is None) != (mode == "history"):
        raise ValueError("a table goes with incremental mode only")
    if name_shown and not game_name:
        raise ValueError("name_shown needs a game name")
    if mode == "history" and k == 0:
        raise ValueError("history mode starts at attempt 1")
    head = ("The game is %s." % game_name) if name_shown else "The game's title is withheld."
    parts = [head, render_descriptors(descriptors)]
    if insights:
        parts.append(render_insights(insights))
    if mode == "incremental":
        if k == 0:
            parts.append("No attempt has been played yet. Set what the descriptors alone "
                         "suggest, with confidences that say how sure you are.")
        else:
            parts.append(render_summary(summaries[-1]))
        parts.append(render_table(table))
        parts.append("Attempt %d of %d is done. Answer with the edits to the current table."
                     % (k, N_ATTEMPTS) if k else
                     "Answer with the edits to the empty table.")
    else:
        parts.extend(render_summary(s) for s in summaries)
        parts.append("Attempt %d of %d is done. There is no table: answer with the edits that "
                     "build the whole table from an empty one." % (k, N_ATTEMPTS))
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)}]


# ---------------------------------------------------------------------------- token count

_TOKEN_RE = re.compile(r"[0-9]|[A-Za-z]+|[^\sA-Za-z0-9]")


def approx_tokens(text: str) -> int:
    """An estimate of Qwen's token count (see the module docstring); not the tokenizer."""
    n = 0
    for m in _TOKEN_RE.finditer(text):
        t = m.group(0)
        n += max(1, math.ceil(len(t) / 6)) if t[0].isalpha() else 1
    return n


def messages_tokens(messages: Sequence[Mapping[str, str]]) -> int:
    """Estimated prompt tokens, with a few per message for the chat template's markers."""
    return sum(approx_tokens(m["content"]) + 4 for m in messages)


# ------------------------------------------------------------------- context fit, --stats

def slot_fit(prompt_tokens: int, *, n_ctx: int, n_parallel: int, answer_tokens: int) -> bool:
    """Whether a call fits one llama-server slot: without a unified KV cache, ``-c n_ctx -np
    n_parallel`` gives each slot ``n_ctx // n_parallel`` tokens for the prompt and the answer
    (``max_tokens``, thinking included)."""
    if n_ctx <= 0 or n_parallel <= 0 or answer_tokens < 0:
        raise ValueError("n_ctx and n_parallel must be positive, answer_tokens >= 0")
    return prompt_tokens + answer_tokens <= n_ctx // n_parallel


def call_tokens(seeds: Sequence[int]) -> Dict[str, Any]:
    """Estimated prompt tokens of every incremental call (k = 0..8, the probe included, with C's
    table as a realistic table size) and of the history call at k = 8 (Lh's largest), on FULL
    tier S games; plus the summaries' JSON and rendered sizes."""
    import synth
    from score import baselines

    cfg = synth.FULL
    out: Dict[str, List[int]] = {"incremental": [], "history": [], "summary_json_chars": [],
                                 "summary_text_chars": []}
    for seed in seeds:
        g = synth.generate_game(seed, cfg)
        h = synth.simulate_history(g, cfg)
        ids = h["cluster_ids"]
        sums = [a["summary"] for a in h["attempts"]]
        for k in range(0, cfg.n_attempts + 1):
            m = build_messages(mode="incremental", k=k, descriptors=synth.descriptors(g, h, k),
                               summaries=sums[:k], table=baselines.counting_table(sums[:k], ids),
                               name_shown=False, game_name=None)
            out["incremental"].append(messages_tokens(m))
            if k:
                out["summary_json_chars"].append(len(schema.canonical(sums[k - 1])))
                out["summary_text_chars"].append(len(render_summary(sums[k - 1])))
        m = build_messages(mode="history", k=cfg.n_attempts,
                           descriptors=synth.descriptors(g, h, cfg.n_attempts), summaries=sums,
                           table=None, name_shown=False, game_name=None)
        out["history"].append(messages_tokens(m))
    return out


_INSIGHT = ("Large slow things heading straight down are usually the ones that hurt on contact, "
            "so keep clear of them and shoot the small fast ones instead for the points.")


def _answer(edits: List[Dict[str, Any]]) -> Dict[str, Any]:
    """A writer output with the most insights the schema allows, each ``INSIGHT_LEN_MAX`` long
    (a worst case; the model usually writes fewer and shorter)."""
    ins = (_INSIGHT * 2)[:schema.INSIGHT_LEN_MAX]
    return {"edits": edits, "insights": [ins] * schema.INSIGHTS_MAX}


def dense_edits(cluster_ids: Sequence[str]) -> List[Dict[str, Any]]:
    """The largest table answer a writer can reasonably give: every field of every cluster set
    with a confidence, plus the four strategy fields (a 300-character text, 4 targets)."""
    edits: List[Dict[str, Any]] = []
    for cid in sorted(cluster_ids, key=id_order):
        edits += [{"op": "set", "cluster": cid, "field": "contact", "value": "harmless",
                   "confidence": 0.85},
                  {"op": "set", "cluster": cid, "field": "shootable", "value": "unknown",
                   "confidence": 0.85},
                  {"op": "set", "cluster": cid, "field": "hits", "value": 12,
                   "confidence": 0.85}]
    edits += [{"op": "set_strategy", "field": "text", "value": ("keep to the sides " * 20)
               [:schema.STRATEGY_TEXT_MAX]},
              {"op": "set_strategy", "field": "priority_targets",
               "value": sorted(cluster_ids, key=id_order)[:4]},
              {"op": "set_strategy", "field": "collect", "value": [schema.COLLECT_ALL]},
              {"op": "set_strategy", "field": "bomb", "value": "when_cornered"}]
    return edits


def answer_tokens_est(output: Mapping[str, Any]) -> int:
    """Estimated tokens of the JSON answer (``approx_tokens`` of its canonical text, which
    over-counts JSON punctuation somewhat; the pilot measures with ``tokenize``)."""
    return approx_tokens(schema.canonical(output))


def answer_sizes(seeds: Sequence[int]) -> Dict[str, List[int]]:
    """Estimated answer sizes (without thinking) on FULL tier S games, per call mode:
    ``L``: the edits that take C's table after attempt k-1 to C's table after k, k = 1..8
    (a realistic incremental answer), with a full set of insights; ``probe`` (k = 0) and
    ``Lh``: the dense table answer for the game's clusters, also with a full set of insights
    (``Lh`` writes the whole table from an empty one at each k, plan.md:143)."""
    import synth
    from score import baselines

    cfg = synth.FULL
    out: Dict[str, List[int]] = {"L": [], "probe": [], "Lh": []}
    for seed in seeds:
        g = synth.generate_game(seed, cfg)
        h = synth.simulate_history(g, cfg)
        ids = h["cluster_ids"]
        sums = [a["summary"] for a in h["attempts"]]
        dense = answer_tokens_est(_answer(dense_edits(ids)))
        out["probe"].append(dense)
        out["Lh"] += [dense] * cfg.n_attempts
        before = schema.empty_table()
        for k in range(1, cfg.n_attempts + 1):
            after = baselines.counting_table(sums[:k], ids)
            have = {(e["cluster"], e["field"], e["value"])
                    for e in schema.table_to_edits(before, 0.5) if e["op"] == "set"}
            delta = [e for e in schema.table_to_edits(after, 0.5)
                     if e["op"] == "set" and (e["cluster"], e["field"], e["value"]) not in have]
            out["L"].append(answer_tokens_est(_answer(delta)))
            before = after
    return out


def quantiles(xs: Sequence[int]) -> Dict[str, float]:
    xs = sorted(xs)
    return {"mean": round(sum(xs) / len(xs), 1), "p50": xs[len(xs) // 2],
            "p95": xs[min(len(xs) - 1, int(0.95 * len(xs)))], "max": xs[-1]}


def _stats(seeds: Sequence[int], n_ctx: int, n_parallel: int,
           answer_tokens: int, thinking_tokens: int) -> Dict[str, Any]:
    sizes = call_tokens(seeds)
    out: Dict[str, Any] = {"seeds": "%d-%d" % (seeds[0], seeds[-1]),
                           "system_tokens": approx_tokens(SYSTEM_PROMPT),
                           "slot_tokens": n_ctx // n_parallel, "answer_tokens": answer_tokens,
                           "note": "approx_tokens estimates, not the Qwen tokenizer"}
    for name, xs in sizes.items():
        out[name] = quantiles(xs)
        if not name.startswith("summary"):
            out[name]["fits_slot_max"] = slot_fit(max(xs), n_ctx=n_ctx, n_parallel=n_parallel,
                                                  answer_tokens=answer_tokens)
            out[name]["fits_slot_share"] = round(sum(
                slot_fit(x, n_ctx=n_ctx, n_parallel=n_parallel, answer_tokens=answer_tokens)
                for x in xs) / len(xs), 3)
    # The answer per mode, against max_tokens (= answer_tokens: thinking plus answer). A
    # report, not a check: W3 sets max_tokens (per mode if needed).
    ans = answer_sizes(seeds)
    out["answer"] = {"thinking_tokens": thinking_tokens}
    for mode, xs in ans.items():
        out["answer"][mode] = dict(quantiles(xs), **{
            "with_thinking_max": max(xs) + thinking_tokens,
            "share_over_max_tokens": round(
                sum(x + thinking_tokens > answer_tokens for x in xs) / len(xs), 3)})
    return out


if __name__ == "__main__":
    import argparse
    import json
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
    ap = argparse.ArgumentParser(description="Prompt sizes and slot fit on FULL tier S games.")
    ap.add_argument("--stats", action="store_true", required=True)
    ap.add_argument("--seeds", type=int, default=48)
    ap.add_argument("--n-ctx", type=int, required=True)
    ap.add_argument("--n-parallel", type=int, required=True)
    ap.add_argument("--answer-tokens", type=int, required=True,
                    help="max_tokens: thinking plus answer")
    ap.add_argument("--thinking-tokens", type=int, required=True)
    a = ap.parse_args()
    print(json.dumps(_stats(list(range(a.seeds)), a.n_ctx, a.n_parallel, a.answer_tokens,
                            a.thinking_tokens),
                     indent=1))
