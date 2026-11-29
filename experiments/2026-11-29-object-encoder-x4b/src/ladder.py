"""Stage L's stopping rules (plan.md, "Stage L: the gated ladder"), as a pure controller.

The training loop calls `Controller.on_eval` at every evaluation (every `eval_every` steps) with
the validation loss and the collapse metrics, runs the G1 check on the validation frames when the
controller asks for one and reports it with `on_g1`, and runs the confirming evaluation when
`on_g1` asks for it and reports it with `on_confirm`. The controller keeps everything the rules
need, serialises to a plain dict (`to_dict` / `from_dict`) for the checkpoints, and changes
nothing outside itself: the loop reads `lr_scale` and `outcome`.

Rules, with the plan's numbers as defaults (`Rules`; the smoke scales them down):
- qualifying evaluation: slot_cos <= 0.8, spread_slot >= 0.5, top_share < 0.8. **separated**:
  the latest two evaluations qualify; otherwise collapsed.
- loss EMA over the evaluations, half-life 500 steps: factor 2^(-eval_every / 500) per one.
- **G1 check**: when separated, at the first separated evaluation and then every 1,000 steps, and
  before any plateau decision. A validation obj_recall_large >= 0.3 asks for the confirming
  evaluation; >= 0.3 there is a **pass**; otherwise `val-pass-unconfirmed` is logged and the
  periodic G1 check repeats 1,000 steps later.
- **plateau**: separated, and the EMA improved by less than 1% over the last W_p = 1,000 steps
  (the EMA at step - W_p against now; the window restarts at an lr halving). The first plateau
  whose G1 check doesn't pass halves the lr (never below half the peak) and restarts the window;
  the second ends the rung as **converged-fail**.
- **stuck**: collapsed, step >= 2,500, and the median spread_slot of the last 3 evaluations is
  below 1.5x the minimum over the evaluations in the last W_s = 1,500 steps (step - W_s
  inclusive).

Time (`share_s`, `pick_continuation`): a rung's share is (cap - used) / rungs left; the loop
stops training at the cap minus 6 min; the continuation pick is the separated timeout with the
highest validation obj_recall_large, else the collapsed timeout with the largest spread growth.
"""

import math

import numpy as np

STUCK = "stuck"
PASS = "pass"
CONVERGED_FAIL = "converged-fail"
TIMEOUT_SHARE = "timeout (share)"
TIMEOUT_CAP = "timeout (cap)"


class Rules:
    def __init__(self, warmup=1000, eval_every=250, w_s=1500, w_p=1000, half_life=500, g1_every=1000, stuck_min_step=None, cos_max=0.8, spread_min=0.5, top_max=0.8, plateau_rel=0.01, stuck_ratio=1.5, g1_min=0.3, lr_floor=0.5):
        self.warmup = warmup
        self.eval_every = eval_every
        self.w_s = w_s
        self.w_p = w_p
        self.half_life = half_life
        self.g1_every = g1_every
        self.stuck_min_step = warmup + w_s if stuck_min_step is None else stuck_min_step
        self.cos_max = cos_max
        self.spread_min = spread_min
        self.top_max = top_max
        self.plateau_rel = plateau_rel
        self.stuck_ratio = stuck_ratio
        self.g1_min = g1_min
        self.lr_floor = lr_floor

    def to_dict(self):
        return dict(self.__dict__)

    @property
    def ema_factor(self):
        return 2.0 ** (-self.eval_every / self.half_life)


def qualifies(r, cos, spread, top):
    return cos <= r.cos_max and spread >= r.spread_min and top < r.top_max


def spread_growth(evals, step, w_s):
    """median of the last 3 evaluations' spread_slot over the minimum in the last w_s steps."""
    window = [e["spread_slot"] for e in evals if e["step"] >= step - w_s]
    last3 = [e["spread_slot"] for e in evals[-3:]]
    lo = min(window) if window else float("nan")
    return float(np.median(last3)) / lo if lo > 0 else float("inf")


class Controller:
    def __init__(self, rules):
        self.r = rules
        self.evals = []  # dicts: step, loss, slot_cos, spread_slot, top_share, qual, ema, separated
        self.separated_at = None  # first step the rung was separated
        self.last_g1 = None
        self.window_start = 0
        self.plateaus = 0
        self.plateau_pending = False
        self.lr_scale = 1.0
        self.outcome = None
        self.events = []  # (step, what)

    # --- state ---------------------------------------------------------------------------------

    def to_dict(self):
        return {k: (v.to_dict() if k == "r" else v) for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d):
        c = cls(Rules(**d["r"]))
        for k, v in d.items():
            if k != "r":
                setattr(c, k, v)
        return c

    @property
    def separated(self):
        return len(self.evals) >= 2 and self.evals[-1]["qual"] and self.evals[-2]["qual"]

    def _event(self, step, what):
        self.events.append([int(step), what])

    # --- rules ---------------------------------------------------------------------------------

    def on_eval(self, step, loss, slot_cos, spread_slot, top_share):
        """Returns {"separated", "g1": reason or None, "outcome"}."""
        r = self.r
        ema = loss if not self.evals else r.ema_factor * self.evals[-1]["ema"] + (1 - r.ema_factor) * loss
        q = qualifies(r, slot_cos, spread_slot, top_share)
        self.evals.append({"step": int(step), "loss": float(loss), "slot_cos": float(slot_cos), "spread_slot": float(spread_slot), "top_share": float(top_share), "qual": bool(q), "ema": float(ema)})
        sep = self.separated
        self.evals[-1]["separated"] = sep
        g1 = None
        if sep:
            if self.separated_at is None:
                self.separated_at = int(step)
                self._event(step, "separated")
            if self._plateau(step):
                self.plateau_pending = True
                g1 = "plateau"
            elif self.last_g1 is None or step - self.last_g1 >= r.g1_every:
                g1 = "periodic"
        elif step >= r.stuck_min_step and spread_growth(self.evals, step, r.w_s) < r.stuck_ratio:
            self.outcome = STUCK
            self._event(step, STUCK)
        return {"separated": sep, "g1": g1, "outcome": self.outcome}

    def _plateau(self, step):
        then = step - self.r.w_p
        if then < self.window_start:
            return False
        old = [e for e in self.evals if e["step"] == then]
        if not old:
            return False
        e0, e1 = old[0]["ema"], self.evals[-1]["ema"]
        return (e0 - e1) / abs(e0) < self.r.plateau_rel

    def on_g1(self, step, recall_large):
        """Returns "confirm" (run the confirming evaluation), "halve", or None; may set
        outcome converged-fail."""
        self.last_g1 = int(step)
        self._event(step, "g1 %.4f" % recall_large)
        if recall_large >= self.r.g1_min:
            return "confirm"
        return self._plateau_action(step)

    def on_confirm(self, step, recall_large, merge_rate):
        self._event(step, "confirm %.4f merge %.4f" % (recall_large, merge_rate))
        if recall_large >= self.r.g1_min:
            self.outcome = PASS
            self._event(step, PASS)
            return PASS
        self._event(step, "val-pass-unconfirmed")
        return self._plateau_action(step)

    def _plateau_action(self, step):
        if not self.plateau_pending:
            return None
        self.plateau_pending = False
        self.plateaus += 1
        if self.plateaus == 1:
            self.lr_scale = max(self.r.lr_floor, self.lr_scale / 2)
            self.window_start = int(step)
            self._event(step, "plateau 1: lr x%.2f" % self.lr_scale)
            return "halve"
        self.outcome = CONVERGED_FAIL
        self._event(step, CONVERGED_FAIL)
        return None

    def timeout(self, step, kind=TIMEOUT_SHARE):
        self.outcome = kind
        self._event(step, kind)

    def growth(self):
        if not self.evals:
            return float("nan")
        return spread_growth(self.evals, self.evals[-1]["step"], self.r.w_s)


def lr_at(step, peak, warmup, scale=1.0):
    """Linear warm-up from 0 over `warmup` steps (step 0 gets peak / warmup), then constant
    peak x scale."""
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * scale


def share_s(cap_s, used_s, rungs_left):
    return max(0.0, (cap_s - used_s) / max(1, rungs_left))


def pick_continuation(records):
    """records: dicts with rung, outcome, separated, val_recall_large (or None), growth.
    Returns the rung to continue, or None."""
    to = [r for r in records if r["outcome"] == TIMEOUT_SHARE]
    sep = [r for r in to if r["separated"]]
    if sep:
        return max(sep, key=lambda r: -math.inf if r.get("val_recall_large") is None else r["val_recall_large"])["rung"]
    col = [r for r in to if not r["separated"]]
    if col:
        return max(col, key=lambda r: r["growth"])["rung"]
    return None
