"""The X18 part: prompt -> table-edit fidelity (plan "X18 part").

Each prompt gives the writer a base table (an S oracle or the R0 game's real oracle, from
``x18.build.run_bases``), the game's cluster ids and the instruction, and asks for the edits
that carry it out (schema kind ``"x18"``: ``edits`` and an optional ``question``). No
descriptors and no summaries: the instruction is the only evidence, so the ambiguous prompts
stay ambiguous. The system prompt reuses the writer prompt's "# The table" section verbatim, so
the field vocabulary is the one the writer arms see.

Calls: 3 sampling repeats per prompt (keys ``X18/<prompt id>/r<r>``), independent, so each is
one pool task. An invalid call counts as an empty output for the scoring (it changes nothing:
wrong on a changing prompt, right on an ambiguous one) and as invalid in ``schema_valid``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

import prompt
import schema

REPEATS = 3
PILOT_IDS = tuple("x18-%03d" % i for i in range(1, 121, 10))
"""The pilot's 12 prompts: every 10th id (S templates, R0 templates, paraphrases and one
ambiguous prompt, x18-111)."""


def _section(name: str) -> str:
    s = prompt.SYSTEM_PROMPT
    i = s.index("# %s\n" % name)
    j = s.index("\n# ", i + 1)
    return s[i:j].rstrip() + "\n"


SYSTEM_PROMPT = """\
You keep a table about the objects of a 2D shoot-'em-up game for an agent that plays it. \
The objects are grouped into clusters with ids such as c17. A person gives you an instruction \
about the game; you change the table to carry it out.

""" + _section("The table") + """
# Your answer
Answer with one JSON object and nothing else:
{"edits": [...], "question": "..."}
edits is a list of operations, applied in order:
- {"op": "set", "cluster": "c17", "field": "contact", "value": "death", "confidence": 0.8}
  (field contact: death, harmless, pickup or unknown; field shootable: yes, no or unknown; \
field hits: an integer);
- {"op": "clear", "cluster": "c17", "field": "hits"} removes a field;
- {"op": "set_strategy", "field": "bomb", "value": "when_cornered"}
  (fields text, priority_targets, collect, bomb, with the values above).
Use only the cluster ids listed in the user message. Make exactly the edits the instruction \
asks for and nothing else; an edit that the table already holds may be left out. At most \
%(edits)d edits.
question is optional, at most %(q)d characters. If the instruction is ambiguous (you can't \
tell which cluster or field it means), make no edits and ask a question instead.
""" % {"edits": schema.EDITS_MAX, "q": schema.QUESTION_LEN_MAX}


def build_messages(cluster_ids: Sequence[str], base: Mapping[str, Any], instruction: str
                   ) -> List[Dict[str, str]]:
    ids = sorted(cluster_ids, key=prompt.id_order)
    user = "\n\n".join(["Cluster ids: " + ", ".join(ids), prompt.render_table(base),
                        "Instruction: " + instruction])
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def prompt_ids(p: Mapping[str, Any], s_ids: Mapping[int, Sequence[str]],
               r0_ids: Mapping[str, Sequence[str]]) -> List[str]:
    b = p["base"]
    return list(s_ids[b["seed"]] if b["table"] == "S" else r0_ids[b["game"]])


def key(arm: str, pid: str, r: int) -> str:
    return "%s/%s/r%d" % (arm, pid, r)


def outputs(prompts: Sequence[Mapping[str, Any]], recs: Mapping[str, Mapping[str, Any]],
            arm: str, repeats: int) -> Dict[str, List[Dict[str, Any]]]:
    """Prompt id -> parsed outputs of its repeats (an invalid call: no edits)."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for p in prompts:
        lst = []
        for r in range(repeats):
            rec = recs[key(arm, p["id"], r)]
            lst.append(rec["output"] if rec["valid"] else {"edits": []})
        out[p["id"]] = lst
    return out


def select(prompts: Sequence[Mapping[str, Any]], ids: Sequence[str]) -> List[Dict[str, Any]]:
    want = set(ids)
    got = [dict(p) for p in prompts if p["id"] in want]
    if len(got) != len(want):
        raise ValueError("missing X18 prompts: %s" % sorted(want - {p["id"] for p in got}))
    return got

