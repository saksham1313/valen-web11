# %% [markdown]
r"""
# Personalised muscle recovery in Valen: a hierarchical Bayesian replacement for a hand-tuned heuristic

**Author:** Saksham Bhatia (Valen). **Status:** standalone research study. Nothing in this notebook changes the Valen app.

**Contents**

1. Motivation
2. What the app's engine actually does (read from source, with commit references)
3. Faithful reimplementation of the engine and of the personalisation heuristic
4. Formal model
5. Synthetic data generator
6. Fitting the hierarchical model (PyMC, NUTS via numpyro)
7. Diagnostics: R-hat, ESS, divergences, posterior predictive checks
8. Validation: recovery of true rates, shrinkage, interval coverage, error against baselines, held-out prediction
9. Cold start: on-device sequential updating for new users
10. Case study: one real user (N = 1, illustrative only)
11. Assumptions and things that could not be found
12. Limitations
13. How this maps back into the app

Everything labelled *synthetic* comes from simulated users whose true recovery rates are known. The only real data is one person's own training log (section 10), which is summarised as aggregates only.
"""

# %% [markdown]
r"""
## 1. Motivation

Valen shows a per-muscle "fatigue" score between 0 and 100. Each logged set adds a stimulus to the muscle zones it works, and the score then decays exponentially:

$$\text{score}(t) = \text{score}_0 \cdot r^{\,t}, \qquad t \text{ in hours},$$

with a baseline hourly retention of $r = 0.978$ (half-life $\ln 2 / -\ln 0.978 \approx 31$ h) and per-zone overrides (faster for core, arms and shoulders, slower for back and legs).

People do not all recover at the same speed. The engine tried to personalise this with a hand-tuned rule: a per-zone `personalDecayOffset`, nudged after each session and clamped to $\pm 0.008$, alongside a `confidence` value that rose by 0.12 per logged session. This study asks three questions:

1. Can a **hierarchical Bayesian model** recover each user's own recovery rate, borrowing strength from the population while data are scarce and moving toward the individual as data accumulate?
2. Are its uncertainty statements **calibrated** (do 90% intervals contain the truth about 90% of the time)?
3. Does it beat the existing heuristic, and **in which regimes does it not**?

A key requirement for any personalisation is an *outcome*: something observed about the user's recovery. The heuristic did not use one (section 3 shows this formally). This study assumes a simple, cheap outcome: a periodic per-zone self-report on the app's existing five-level body-check scale.
"""

# %%
import json, os, platform, time, warnings
# PyTensor C compilation is not needed (sampling runs in JAX via numpyro) and fails with some macOS toolchains
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")
from collections import Counter, defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
from scipy.special import expit

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import pymc as pm
import pytensor
import pytensor.tensor as pt
import arviz as az
import numpyro, jax

SEED = 20261214
rng_master = np.random.default_rng(SEED)
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)
RESULTS = {}  # every number quoted on the research page is written here and exported at the end

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "semibold",
})
C_MODEL, C_HEUR, C_CONST, C_NOPOOL, C_TRUE = "#0F766E", "#C2410C", "#6B7280", "#7C3AED", "#111827"

print("python", platform.python_version(), "| pymc", pm.__version__, "| arviz", az.__version__,
      "| numpyro", numpyro.__version__, "| jax", jax.__version__, "| numpy", np.__version__)
print("CPU cores visible:", os.cpu_count(), "(sampling deliberately limited to 2 chains)")

# %% [markdown]
r"""
## 2. What the app's engine actually does

I read the engine in the private `valen-app` repository rather than working from memory. **One finding changes the framing of this study:**

* The heuristic described above (hourly retention 0.978 with per-zone overrides, `personalDecayOffset` bounded to $\pm 0.008$, confidence +0.12 per session) is present from the repository's first commit (`5ebd83e`, 22 August 2026) through commit `6b0610e` (14 September 2026), the last commit before it was removed, in `src/engine/core.js` (`applySessionStimulusMapAtTime` and `applyDecayInPlace`). This study ports the **last version that contained it**, `6b0610e`. Between the two commits the per-zone overrides were extended from core only to five zones, and systemic fatigue became RPE-weighted; the offset learner itself did not change.
* The **current** engine (fatigue model version 2, committed in `8ad692e` on 15 November 2026; its design note `docs/fatigue-model.md` is dated 13 October 2026) has replaced the single exponential with three components (acute, residual and metabolic, with half-lives of 6, 36 and 12 hours). It **explicitly zeroes** `personalDecayOffset` on every write, with the comment *"Old offsets were inferred from the model's own output, not observations."* The current app therefore does no per-user recovery personalisation. `DECAY_BASE = 0.978` survives in `core.js` only to back-date onboarding body-check scores. `CONFIDENCE_GAIN_PER_SESSION = 0.12` is still present.

So the baseline in this study is the **legacy** heuristic, reimplemented faithfully from `6b0610e`. The hierarchical model is built on the same single-exponential, per-zone score that the heuristic personalised. Section 13 discusses how the approach would carry over to the current three-component kernel.

Constants used, with their source (`src/engine/core.js` at commit `6b0610e` unless stated):

| Constant | Value | Where |
|---|---|---|
| `DECAY_BASE` (hourly retention, chest) | 0.978 (half-life 31.2 h) | line 11 |
| `ZONE_DECAY_RATE` overrides | core 0.971, arms 0.973, shoulders 0.9745, back 0.9805, legs 0.9815 | line 83 |
| `DECAY_SORE`, `DECAY_INJURED`, `DECAY_CARDIO` | 0.990, 0.9998, 0.968 | lines 12 to 14 |
| Offset learner | needs 5 prior sessions in the zone; nudge = 10% of difference; clamp $\pm 0.008$ | lines 490 to 505 |
| Effective rate clamp | [0.960, 0.9999] | line 842 |
| `STIMULUS_SCALE`, `MAX_SCORE` | 13, 100 | line 17 |
| `RPE_TABLE` | 0.40 ... 1.00 | line 44 |
| `INTENSITY_MULT` | heavy 1.25, moderate 1.0, light 0.75 | line 49 |
| Spike cap | 2.5 x rolling mean of the last 11 doses (2.8 at 5+ sessions per week), floor 15, needs 3 entries | lines 19, 436 to 470 |
| Systemic fatigue | +fatigueCost x 0.3 x RPE factor per set; decays 0.992 per hour | lines 653 to 675, 850 |
| `CONFIDENCE_GAIN_PER_SESSION` | 0.12 | line 23 |
| Session effort adjustment | wiped +6, good 0, easy -5 (added to every zone) | `src/state/AppContext.js` line 661 |
| Body-check scores | fresh 8, good 32, decent 55, tired 72, sore 90 | line 26 |
| Exercise library (zones, intensity, equipment) | 209 exercises | `src/data/exercises.js` at `6b0610e`, exported to `exercise_library_legacy.json` |
"""

# %%
# ---- Constants copied from valen-app commit 6b0610e (see table above) ----
ZONES = ["chest", "back", "shoulders", "arms", "legs", "core"]
Z = len(ZONES)
DECAY_BASE = 0.978
ZONE_DECAY_RATE = {"core": 0.971, "arms": 0.973, "shoulders": 0.9745, "back": 0.9805, "legs": 0.9815}
R_LEGACY = np.array([ZONE_DECAY_RATE.get(z, DECAY_BASE) for z in ZONES])   # hourly retention per zone
K_LEGACY = -np.log(R_LEGACY)                                                  # hourly decay constant
STIMULUS_SCALE, MAX_SCORE = 13, 100
RPE_TABLE = [0.40, 0.45, 0.50, 0.55, 0.60, 0.68, 0.76, 0.85, 0.93, 1.00]
INTENSITY_MULT = {"heavy": 1.25, "moderate": 1.0, "light": 0.75}
SPIKE_CAP_MULTIPLIER, SPIKE_CAP_HIGH_FREQ = 2.5, 2.8
CONFIDENCE_GAIN_PER_SESSION, CONFIDENCE_MAX = 0.12, 1.0
OFFSET_BOUND, OFFSET_LR, RATE_MIN, RATE_MAX = 0.008, 0.1, 0.960, 0.9999
SYSTEMIC_DECAY = 0.992
EFFORT_ADJ = {"wiped": 6, "good": 0, "easy": -5}            # any other label (e.g. "tough") maps to 0 in the code
BODY_CHECK_SCORE_MAP = {"fresh": 8, "good": 32, "decent": 55, "tired": 72, "sore": 90}
BODYWEIGHT_COEFFICIENTS = {"pushups": 0.64, "pullups": 1.05, "chinups": 1.00, "dips": 0.95, "squats": 0.70,
                           "lunges": 0.75, "core_dynamic": 0.50, "core_static": 0.35, "default": 0.65}
DEFAULT_BODYWEIGHT_KG = 65
SUBZONE_PARENT = {"upper_chest": "chest", "mid_chest": "chest", "lower_chest": "chest", "lats": "back",
                  "rhomboids": "back", "upper_back": "back", "lower_back": "back", "traps": "shoulders",
                  "front_delt": "shoulders", "lateral_delt": "shoulders", "rear_delt": "shoulders",
                  "bicep": "arms", "tricep": "arms", "forearm_flexors": "arms", "forearm_extensors": "arms",
                  "quads": "legs", "hamstrings": "legs", "glutes": "legs", "calves": "legs", "adductors": "legs",
                  "upper_abs": "core", "lower_abs": "core", "obliques": "core", "hip_flexors": "core"}
ZONE_ADJACENCY_SPILLOVER = {"chest": {"shoulders": 0.14, "arms": 0.10}, "back": {"shoulders": 0.12, "arms": 0.10},
                            "shoulders": {"chest": 0.08, "back": 0.08, "arms": 0.08},
                            "arms": {"shoulders": 0.05, "chest": 0.05}, "legs": {"core": 0.12}, "core": {"back": 0.08}}

# Self-report scale: midpoints between adjacent body-check scores become ordinal cutpoints
CATS = list(BODY_CHECK_SCORE_MAP)
_v = np.array(list(BODY_CHECK_SCORE_MAP.values()), float)
CUTPOINTS = (_v[:-1] + _v[1:]) / 2

half_life = lambda r: np.log(0.5) / np.log(r)
print("Legacy half-lives (h):", {z: round(float(half_life(r)), 1) for z, r in zip(ZONES, R_LEGACY)})
print("Self-report cutpoints on the 0-100 score:", CUTPOINTS)
RESULTS["legacy_half_life_h"] = round(float(half_life(DECAY_BASE)), 1)
RESULTS["legacy_zone_half_life_h"] = {z: round(float(half_life(r)), 1) for z, r in zip(ZONES, R_LEGACY)}

if not os.path.exists("exercise_library_legacy.json"):
    raise FileNotFoundError("exercise_library_legacy.json (the app's exercise metadata, exported from valen-app @6b0610e) "
                            "is needed to generate synthetic sessions. Download it from https://www.valenapp.tech/research/exercise_library_legacy.json "
                            "and place it next to this notebook.")
LIB = [e for e in json.load(open("exercise_library_legacy.json"))
       if e.get("group") in ZONES and e.get("type") not in ("cardio", "combat") and not e.get("trackingType")]
LIB_BY_GROUP = defaultdict(list)
for e in LIB:
    LIB_BY_GROUP[e["group"]].append(e)
print("Strength exercises used by the generator:", len(LIB), {g: len(v) for g, v in LIB_BY_GROUP.items()})

# %% [markdown]
r"""
## 3. Faithful reimplementation of the engine and of the heuristic

The functions below are line-by-line ports of the legacy JavaScript (`calculateSetStimulus`, `getBodyweightExerciseLoadProfile`, `_applyWorkoutStimulusAtTime`, `estimateQuickLogMetrics`, `applySessionStimulusMapAtTime`, `applyDecayInPlace`). Cardio and combat exercises, soreness and injury flags are out of scope (see section 11).

A structural property becomes visible once the heuristic is written out. When a zone is trained, the code compares the score *before* decay with the score *after* the app's own decay:

$$\hat d_{\text{obs}} = \frac{s_{\text{pre}} - s_{\text{pre}}\,\tilde r^{\,h}}{s_{\text{pre}}\,h} = \frac{1-\tilde r^{\,h}}{h}, \qquad \tilde r = r_0 + \text{offset},$$

and moves the offset by $0.1\,\big((1-r_0) - \hat d_{\text{obs}}\big)$. The "observation" is a deterministic function of the app's own parameters and the gap $h$ between sessions. **No user outcome enters the update**, so two users with very different true recovery rates but the same training schedule receive identical offsets. Because $(1-\tilde r^{\,h})/h < 1-\tilde r$ for any $h > 1$, the increment is positive whenever the gap exceeds an hour, so once the learner is active (from the sixth session that trains a zone) the offset can only move upward, toward the $+0.008$ bound (slower predicted recovery). The cell below checks the first step numerically, and section 8.1 reports how often the bound is reached.
"""

# %%
def set_stimulus(ex, reps, rpe=7, systemic=0.0, weight=None, load_mode="standard", bw=DEFAULT_BODYWEIGHT_KG,
                 experience="intermediate"):
    """Port of calculateSetStimulus (core.js @6b0610e line 563)."""
    denom = {"beginner": 200, "intermediate": 250, "advanced": 310}.get(experience, 250)
    bw = bw if (bw and bw > 0) else DEFAULT_BODYWEIGHT_KG
    rpe = 7 if rpe is None else rpe
    rpe_idx = max(0, min(9, int(np.floor(rpe + 0.5)) - 1))   # JS Math.round
    rpe_mult = RPE_TABLE[rpe_idx]
    int_mult = INTENSITY_MULT.get(ex.get("intensity"), 1.0)
    reps = reps if (reps and reps > 0) else (ex.get("defaultReps") or 10)
    norm_reps = reps / 5 if ex.get("trackingType") == "time" else reps
    reps_factor = max(0, min(norm_reps / 10, 1.5))
    fatigue_pen = max(0.5, 1 - systemic / denom)
    weight_mult = 1.0
    if ex.get("equipment") == "bodyweight":
        coeff = BODYWEIGHT_COEFFICIENTS.get(ex.get("movementKey") or "default", BODYWEIGHT_COEFFICIENTS["default"])
        ext = weight if isinstance(weight, (int, float)) else 0
        base = bw * coeff
        ref = DEFAULT_BODYWEIGHT_KG * coeff
        eff = base
        if load_mode == "assisted":
            eff = max(base * 0.35, base - ext)
        elif load_mode == "weighted":
            eff = base + ext
        rel = eff / bw if bw > 0 else coeff
        normd = rel / coeff if coeff > 0 else 1
        absr = eff / ref if ref > 0 else 1
        weight_mult = max(0.72, min(1.35, 0.68 + normd * 0.20 + absr * 0.12))
    elif isinstance(weight, (int, float)) and weight > 0:
        baseline = {"heavy": 80, "moderate": 40, "light": 20}.get(ex.get("intensity"), 40)
        per_side = ex.get("equipment") == "dumbbell" or (ex.get("bilateral") is False and ex.get("equipment") != "bodyweight")
        ratio = (weight * 2 if per_side else weight) / baseline
        weight_mult = max(0.7, min(1.3, 0.7 + ratio * 0.3))
    return {z: reps_factor * a * rpe_mult * int_mult * weight_mult * max(0.5, fatigue_pen) * STIMULUS_SCALE
            for z, a in (ex.get("zones") or {}).items()}


def quicklog_stimulus(q):
    """Port of estimateQuickLogMetrics + _applyEstimatedSessionStimulusAtTime (core.js @6b0610e)."""
    stim = {z: 0.0 for z in ZONES}
    vol_sets = 0.0
    def distribute(subzones, n, per_set, set_w):
        nonlocal vol_sets
        if not subzones or n <= 0:
            return
        per = n / len(subzones)
        for sz in subzones:
            p = SUBZONE_PARENT.get(sz)
            if p in stim:
                vol_sets += per * set_w
                stim[p] += per * per_set * 0.75
    prim, sec = q.get("primarySubzones", []), q.get("secondarySubzones", [])
    distribute(prim, q.get("primarySets", 0), 5.0, 1.0)
    distribute(sec, q.get("secondarySets", 0), 3.8, 0.72)
    spill = 3.8 * 0.25 * 0.75
    for src in dict.fromkeys(SUBZONE_PARENT[s] for s in prim if s in SUBZONE_PARENT):
        for tgt, frac in ZONE_ADJACENCY_SPILLOVER.get(src, {}).items():
            if tgt in stim and stim[tgt] <= 0:
                stim[tgt] += frac * q.get("primarySets", 0) * spill
    return stim, round(vol_sets, 1) * 1.15


def session_raw_stimulus(session, systemic, bw, experience="intermediate"):
    """Port of _applyWorkoutStimulusAtTime: summed per-zone stimulus and systemic fatigue cost of one session."""
    if session.get("quickLog"):
        return quicklog_stimulus(session["quickLog"])
    stim = {z: 0.0 for z in ZONES}
    cost = 0.0
    for e in session["exercises"]:
        ex = e["ex"]
        sets = [s for s in e["sets"] if s.get("completed") is not False]
        f_cost = ex.get("fatigueCost") if ex.get("fatigueCost") is not None else 5
        for s in sets:
            rpe = s.get("rpe") or 7
            cost += f_cost * 0.3 * RPE_TABLE[max(0, min(9, int(np.floor(rpe + 0.5)) - 1))] / RPE_TABLE[6]
            reps = s.get("reps") if (s.get("reps") or 0) > 0 else ex.get("defaultReps")
            if ex.get("trackingType") == "time":
                reps = s.get("time") or 0
            w = s.get("weight")
            if isinstance(w, str):
                try:
                    w = float(w.replace(",", "."))
                except ValueError:
                    w = None
            for z, amt in set_stimulus(ex, reps, rpe, systemic, w or None,
                                       s.get("loadMode") or e.get("loadMode") or "standard", bw, experience).items():
                if z in stim:
                    stim[z] += amt
    return stim, cost


def replay_app(sessions, bw=DEFAULT_BODYWEIGHT_KG, experience="intermediate", true_k=None):
    """Replays a session list through the legacy engine.

    Returns the k-independent per-session score increments (after the spike cap and effort adjustment),
    the capped stimulus alone (to know which zones were actually trained),
    and the heuristic's personalDecayOffset and confidence after every session.
    sessions: list of dicts with 't' (hours), 'exertion', and 'exercises' or 'quickLog'.
    """
    n = len(sessions)
    inc = np.zeros((n, Z)); stim_c = np.zeros((n, Z)); offsets = np.zeros((n, Z)); conf = np.zeros((n, Z))
    score = np.zeros(Z); offset = np.zeros(Z); confidence = np.zeros(Z)
    history = [[] for _ in range(Z)]
    systemic, last_t = 0.0, None
    t_first, t_last = sessions[0]["t"], sessions[-1]["t"]
    for j, s in enumerate(sessions):
        now = s["t"]
        h = 0.0 if last_t is None else max(0.0, now - last_t)
        pre = score.copy()
        if last_t is not None and h > 0:                               # applyDecayInPlace
            rate = np.clip(R_LEGACY + np.clip(offset, -OFFSET_BOUND, OFFSET_BOUND), RATE_MIN, RATE_MAX)
            score = score * rate ** h
            score[score < 0.5] = 0.0
            systemic = systemic * SYSTEMIC_DECAY ** h
            systemic = 0.0 if systemic < 0.5 else systemic
        stim, cost = session_raw_stimulus(s, systemic, bw, experience)
        adj = EFFORT_ADJ.get(s.get("exertion"), 0)
        # spike cap multiplier (replay sets first/last timestamps from the whole history)
        mult = SPIKE_CAP_MULTIPLIER
        if t_last > t_first and j > 0:
            weeks = max(1.0, (t_last - t_first) / (24 * 7))
            if j / weeks >= 5:                                         # totalSessions before this one
                mult = SPIKE_CAP_HIGH_FREQ
        for zi, z in enumerate(ZONES):
            capped = stim[z]
            if len(history[zi]) >= 3:
                capped = min(capped, max(15, np.mean(history[zi]) * mult))
            if capped <= 0 and adj == 0:
                continue
            before = score[zi]
            score[zi] = max(0.0, min(MAX_SCORE, score[zi] + capped + adj))
            inc[j, zi] = capped + adj
            stim_c[j, zi] = max(0.0, capped)
            if capped > 0:
                confidence[zi] = min(CONFIDENCE_MAX, confidence[zi] + CONFIDENCE_GAIN_PER_SESSION)
                prev = history[zi]
                history[zi] = (prev + [capped])[-11:]
                if len(prev) >= 5:                                     # Task 2B learner
                    eh = max(0.5, h)
                    if pre[zi] > 5 and eh > 0:
                        observed = (pre[zi] - before) / pre[zi] / eh
                        diff = (1 - R_LEGACY[zi]) - observed
                        offset[zi] = np.clip(offset[zi] + diff * OFFSET_LR, -OFFSET_BOUND, OFFSET_BOUND)
        systemic = max(0.0, min(100.0, systemic + cost + adj * 0.5))
        offsets[j] = offset; conf[j] = confidence
        last_t = now
    return inc, stim_c, offsets, conf


def heuristic_rate(offset):
    """Hourly retention the legacy app would use for a 'normal' (not sore/injured) zone."""
    return np.clip(R_LEGACY + np.clip(offset, -OFFSET_BOUND, OFFSET_BOUND), RATE_MIN, RATE_MAX)

# Numerical check of the circularity argument: the first nudge for typical gaps
for h in (24, 48, 72, 168):
    d_obs = (1 - DECAY_BASE ** h) / h
    print(f"gap {h:>3} h: (1-r0) - observed = {(1 - DECAY_BASE) - d_obs:+.5f} -> first offset step {0.1 * ((1 - DECAY_BASE) - d_obs):+.5f}")

# %% [markdown]
r"""
## 4. Formal model

**Latent score.** For user $u$ and zone $z$ with sessions at times $t_1 < t_2 < \dots$ and (rate-independent) score increments $\Delta_{uzj}$ computed by the engine (stimulus after the spike cap, plus the session effort adjustment), the latent score follows the engine's own recursion with a user-specific decay constant $k_{uz}$:

$$s_{uz}(t_j^+) = \operatorname{clip}\!\big(\,\lfloor s_{uz}(t_{j-1}^+)\,e^{-k_{uz}(t_j - t_{j-1})}\rfloor_{0.5} + \Delta_{uzj},\; 0,\; 100\big), \qquad s_{uz}(t) = \lfloor s_{uz}(t_j^+)\,e^{-k_{uz}(t - t_j)}\rfloor_{0.5},$$

where $\lfloor x \rfloor_{0.5}$ sets values below 0.5 to zero, as the app does, and $e^{-k} = r$ is the hourly retention.

**Hierarchy.** Decay constants are log-normal around zone-level population means, with a user effect shared across that user's zones:

$$\log k_{uz} = \alpha_z + b_u, \qquad b_u = \tau\,\eta_u,\quad \eta_u \sim \mathcal N(0, 1),$$
$$\alpha_z \sim \mathcal N(\log k^{\text{legacy}}_z,\ 0.5^2), \qquad \tau \sim \text{Half-Normal}(0.5).$$

The prior on $\alpha_z$ is centred on the app's per-zone constants (half-lives from 23.5 h for core to 37.1 h for legs), with a prior standard deviation of 0.5 on the log scale, so roughly a factor of 2.7 either way at 95%. The non-centred form avoids funnel geometry when a user has little data.

**Observation model (self-report).** At a check-in at time $t$, the user rates each zone on the app's existing five-level body-check scale (fresh, good, decent, tired, sore). The rating is an ordered-logistic readout of the latent score:

$$\Pr(y \le c \mid s) = \operatorname{logit}^{-1}\!\Big(\frac{\kappa_c - s_{uz}(t)}{\sigma}\Big), \qquad \kappa = (20,\ 43.5,\ 63.5,\ 81),\qquad \sigma \sim \text{Half-Normal}(15).$$

The cutpoints $\kappa$ are the midpoints between the app's body-check scores (8, 32, 55, 72, 90), so a report means the same thing in the model as in the app. $\sigma$ (in score points) is the reporting noise.

**Shrinkage.** For a user with no reports the posterior for $b_u$ equals the population distribution $\mathcal N(0, \tau^2)$, which is the population-level prior. As reports accumulate, the likelihood dominates and the posterior concentrates on that user's own rate. This is the intended replacement for `personalDecayOffset` and `confidence`: the posterior standard deviation of $b_u$ is a principled confidence measure.
"""

# %% [markdown]
r"""
## 5. Synthetic data generator

**Everything in this section and in sections 6 to 9 is synthetic.**

Each simulated user:

* gets a true user effect $b_u \sim \mathcal N(0, \tau_{\text{true}}^2)$ with $\tau_{\text{true}} = 0.30$ (so about two thirds of users have half-lives within roughly ±35% of the population value) and true zone means equal to the app's constants. Setting the population truth equal to the app's constants is deliberately **favourable to the baselines**: the fixed-constant baseline is then correct on average;
* follows one of the app's split templates (full body, push/pull/legs, upper/lower, bro split) at 3 to 5 sessions per week, with gamma-distributed day gaps and evening start times;
* performs exercises drawn from the app's real exercise library at `6b0610e` (209 exercises; cardio, combat, timed holds and carries excluded), with 3 to 4 sets, reps near the exercise default, RPE between 6 and 9, and loads around the app's intensity baselines;
* rates each session's exertion as easy, good or wiped (20%, 65%, 15%);
* opens a body check on about 35% of days in their active period (one random time between 07:00 and 22:00) and rates all six zones. The latent score is computed with their **true** rate, and the report adds logistic noise with $\sigma_{\text{true}} = 8$ score points.

Score increments come from the ported engine (`replay_app`), so the stimulus, spike cap, systemic-fatigue penalty and effort adjustment are the app's own. The generator's true data-generating process lies inside the model family (section 12 discusses misspecification).

The fitting population has 60 users whose total session counts range from 1 to 80, so that shrinkage can be studied as a function of the amount of data. A separate set of 40 new users with 80 sessions each is held back for the cold-start study.
"""

# %%
TAU_TRUE, SIGMA_TRUE, P_CHECKIN = 0.30, 8.0, 0.35
SPLITS = {"full_body": [ZONES],
          "push_pull_legs": [["chest", "shoulders", "arms"], ["back", "arms"], ["legs", "core"]],
          "upper_lower": [["chest", "back", "shoulders", "arms"], ["legs", "core"]],
          "bro_split": [["chest"], ["back"], ["shoulders"], ["arms"], ["legs", "core"]]}


def gen_session(rng, zones_today, bw):
    n_per = 2 if len(zones_today) <= 2 else 1
    exercises = []
    for g in zones_today:
        for ex in rng.choice(LIB_BY_GROUP[g], size=min(n_per, len(LIB_BY_GROUP[g])), replace=False):
            n_sets = int(rng.integers(3, 5))
            rpe = int(rng.choice([6, 7, 8, 9], p=[0.15, 0.40, 0.30, 0.15]))
            reps0 = ex.get("defaultReps") or 10
            if ex.get("equipment") == "bodyweight":
                weight, mode = None, "bodyweight"
            else:
                base = {"heavy": 80, "moderate": 40, "light": 20}.get(ex.get("intensity"), 40)
                per_side = ex.get("equipment") == "dumbbell" or ex.get("bilateral") is False
                weight = round(base * rng.uniform(0.5, 1.4) / (2 if per_side else 1) / 2.5) * 2.5 or 2.5
                mode = "standard"
            sets = [{"reps": int(np.clip(reps0 + rng.integers(-2, 3), 3, 20)), "weight": weight, "rpe": rpe,
                     "loadMode": mode} for _ in range(n_sets)]
            exercises.append({"ex": ex, "sets": sets, "loadMode": mode})
    return exercises


def gen_user(rng, n_sessions, b_true):
    split = rng.choice(list(SPLITS))
    freq = int(rng.integers(3, 6))
    bw = float(rng.uniform(55, 95))
    template = SPLITS[split]
    sessions, day = [], 0
    for j in range(n_sessions):
        if j > 0:
            day += max(1, int(round(rng.gamma(4.0, (7 / freq) / 4.0))))
        sessions.append({"t": day * 24 + rng.uniform(16, 21),
                         "exertion": rng.choice(["easy", "good", "wiped"], p=[0.2, 0.65, 0.15]),
                         "exercises": gen_session(rng, template[j % len(template)], bw)})
    inc, stim_c, offsets, conf = replay_app(sessions, bw=bw)
    T = np.array([s["t"] for s in sessions])
    # body checks between first session day and 3 days after the last one
    days = np.arange(0, day + 4)
    chk_days = days[rng.random(days.size) < P_CHECKIN]
    t_chk = np.sort(chk_days * 24 + rng.uniform(7, 22, size=chk_days.size))
    t_chk = t_chk[np.abs(t_chk[:, None] - T[None, :]).min(axis=1) > 0.25]   # not during a workout
    k_true = K_LEGACY * np.exp(b_true)
    return {"split": split, "freq": freq, "bw": bw, "T": T, "inc": inc, "stim": stim_c, "offsets": offsets, "conf": conf,
            "t_chk": t_chk, "b_true": b_true, "k_true": k_true, "n_sessions": n_sessions}


def latent_at(k, T, inc, t_query):
    """Engine recursion for one user. k: (D, Z) decay constants; returns (D, len(t_query), Z) scores."""
    k = np.atleast_2d(k)
    D = k.shape[0]
    out = np.zeros((D, len(t_query), Z))
    s = np.zeros((D, Z)); last = None
    qi = 0
    order = np.argsort(t_query)
    tq = np.asarray(t_query)[order]
    for j in range(len(T) + 1):
        t_next = T[j] if j < len(T) else np.inf
        while qi < len(tq) and tq[qi] < t_next:
            if last is None:
                out[:, order[qi], :] = 0.0
            else:
                v = s * np.exp(-k * (tq[qi] - last)); v[v < 0.5] = 0.0
                out[:, order[qi], :] = v
            qi += 1
        if j == len(T):
            break
        if last is not None:
            s = s * np.exp(-k * (T[j] - last)); s[s < 0.5] = 0.0
        s = np.clip(s + inc[j], 0, MAX_SCORE)
        last = T[j]
    return out


def ordinal_probs(s, sigma):
    """P(y = c | s) for the five body-check levels."""
    cdf = expit((CUTPOINTS[None, :] - s[..., None]) / sigma)
    cdf = np.concatenate([np.zeros(cdf.shape[:-1] + (1,)), cdf, np.ones(cdf.shape[:-1] + (1,))], axis=-1)
    return np.clip(np.diff(cdf, axis=-1), 1e-12, 1)


def simulate_reports(rng, user):
    s = latent_at(user["k_true"][None, :], user["T"], user["inc"], user["t_chk"])[0]   # (n_chk, Z)
    ystar = s + stats.logistic.rvs(scale=SIGMA_TRUE, size=s.shape, random_state=rng)
    user["s_true_chk"] = s
    user["y"] = np.searchsorted(CUTPOINTS, ystar)                                    # 0..4
    return user


t0 = time.time()
rng = np.random.default_rng(SEED)
N_LEVELS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80]
U = 60
users = []
for u in range(U):
    users.append(simulate_reports(rng, gen_user(rng, N_LEVELS[u % len(N_LEVELS)], rng.normal(0, TAU_TRUE))))
new_users = [simulate_reports(rng, gen_user(rng, 80, rng.normal(0, TAU_TRUE))) for _ in range(40)]
print(f"generated {U} fitting users and {len(new_users)} cold-start users in {time.time() - t0:.1f}s")

# Train / test split in time: the last 25% of each user's check-ins are held out
for us in users:
    n = len(us["t_chk"])
    n_test = int(np.floor(0.25 * n)) if n >= 4 else 0
    us["is_test"] = np.r_[np.zeros(n - n_test, bool), np.ones(n_test, bool)]

summary = pd.DataFrame({"sessions": [u["n_sessions"] for u in users],
                        "check_ins": [len(u["t_chk"]) for u in users],
                        "reports": [u["y"].size for u in users]})
y_all = np.concatenate([u["y"].ravel() for u in users])
print(summary.describe().round(1).T[["mean", "min", "50%", "max"]])
print("Report distribution (synthetic):", dict(zip(CATS, np.bincount(y_all, minlength=5))))
RESULTS["synthetic"] = {"n_users_fit": U, "n_users_coldstart": len(new_users), "tau_true": TAU_TRUE,
                        "sigma_true": SIGMA_TRUE, "p_checkin": P_CHECKIN,
                        "n_reports_total": int(y_all.size),
                        "n_reports_train": int(sum(u["y"][~u["is_test"]].size for u in users)),
                        "n_reports_test": int(sum(u["y"][u["is_test"]].size for u in users)),
                        "sessions_min": int(summary.sessions.min()), "sessions_max": int(summary.sessions.max())}

# %% [markdown]
r"""
Example of one simulated user: the latent score for each zone under the user's **true** rate, the rate the legacy heuristic ends up using, and the self-reports (shown at the score each category stands for).
"""

# %%
ex_u = max(range(U), key=lambda i: (users[i]["n_sessions"] == 32, abs(users[i]["b_true"])))
us = users[ex_u]
tt = np.linspace(0, us["T"][-1] + 72, 1500)
zi = ZONES.index("legs") if us["stim"][:, ZONES.index("legs")].any() else 0
s_true = latent_at(us["k_true"][None], us["T"], us["inc"], tt)[0][:, zi]
k_h = -np.log(heuristic_rate(us["offsets"][-1]))
s_heur = latent_at(k_h[None], us["T"], us["inc"], tt)[0][:, zi]
fig, ax = plt.subplots(figsize=(9, 3.2))
ax.plot(tt / 24, s_true, color=C_TRUE, lw=1.4, label=f"true rate (half-life {np.log(2) / us['k_true'][zi]:.0f} h)")
ax.plot(tt / 24, s_heur, color=C_HEUR, lw=1.1, ls="--",
        label=f"legacy heuristic rate (half-life {np.log(2) / k_h[zi]:.0f} h)")
ax.scatter(us["t_chk"] / 24, _v[us["y"][:, zi]], s=14, color=C_MODEL, zorder=3, label="self-report (category score)")
ax.set(xlabel="day", ylabel=f"{ZONES[zi]} score", title=f"Synthetic user {ex_u}: one zone over {us['n_sessions']} sessions")
ax.legend(fontsize=8.5, loc="upper right", frameon=False)
plt.tight_layout(); plt.show()

# %% [markdown]
r"""
## 6. Fitting the hierarchical model

The recursion is written with `pytensor.scan`, so the clipping at 0 and 100 and the 0.5 floor behave exactly as in the app. Sampling uses NUTS through numpyro on the CPU with **2 chains, 1000 tuning steps and 1000 draws each**, within the limits of a 2-core machine. Only the training reports (the first 75% of each user's check-ins) are used.
"""

# %%
J = max(u["n_sessions"] for u in users)
DT = np.zeros((J, U)); INC = np.zeros((J, U, Z)); MASK = np.zeros((J, U), bool)
for ui, us in enumerate(users):
    n = us["n_sessions"]
    DT[1:n, ui] = np.diff(us["T"]); INC[:n, ui] = us["inc"]; MASK[:n, ui] = True


def obs_arrays(user_list, which):
    jo, uo, zo, dto, yo = [], [], [], [], []
    for ui, us in enumerate(user_list):
        sel = {"train": ~us["is_test"], "test": us["is_test"], "all": np.ones(len(us["t_chk"]), bool)}[which]
        for ci in np.where(sel)[0]:
            t = us["t_chk"][ci]
            j = np.searchsorted(us["T"], t) - 1      # last session before t
            for zi in range(Z):
                jo.append(j if j >= 0 else J); uo.append(ui); zo.append(zi)
                dto.append(t - us["T"][j] if j >= 0 else 0.0); yo.append(us["y"][ci, zi])
    return tuple(np.array(a) for a in (jo, uo, zo, dto, yo))


jo, uo, zo, dto, yo = obs_arrays(users, "train")
print("training reports:", yo.size)

with pm.Model(coords={"zone": ZONES, "user": np.arange(U)}) as model:
    alpha = pm.Normal("alpha", mu=np.log(K_LEGACY), sigma=0.5, dims="zone")
    tau = pm.HalfNormal("tau", sigma=0.5)
    eta = pm.Normal("eta", 0, 1, dims="user")
    b = pm.Deterministic("b", tau * eta, dims="user")
    k = pm.Deterministic("k", pt.exp(alpha[None, :] + b[:, None]), dims=("user", "zone"))
    sigma = pm.HalfNormal("sigma", sigma=15)

    def step(dt_j, inc_j, m_j, s_prev, k_):
        dec = s_prev * pt.exp(-k_ * dt_j[:, None])
        dec = pt.switch(pt.lt(dec, 0.5), 0.0, dec)
        new = pt.clip(dec + inc_j, 0.0, 100.0)
        return pt.switch(m_j[:, None], new, s_prev)

    scan_out = pytensor.scan(step, sequences=[pt.as_tensor(DT), pt.as_tensor(INC), pt.as_tensor(MASK)],
                             outputs_info=[pt.zeros((U, Z))], non_sequences=[k])
    s_after = scan_out[0] if isinstance(scan_out, (tuple, list)) else scan_out
    s_all = pt.concatenate([s_after, pt.zeros((1, U, Z))], axis=0)
    s_obs = s_all[jo, uo, zo] * pt.exp(-k[uo, zo] * dto)
    s_obs = pt.switch(pt.lt(s_obs, 0.5), 0.0, s_obs)
    pm.OrderedLogistic("y", eta=s_obs / sigma, cutpoints=pt.as_tensor(CUTPOINTS) / sigma, observed=yo,
                       compute_p=False)

t0 = time.time()
with model:
    _q = os.environ.get("QUICK") == "1"
    idata = pm.sample(draws=100 if _q else 1000, tune=100 if _q else 1000, chains=2, cores=1, nuts_sampler="numpyro", random_seed=SEED,
                      target_accept=0.9, progressbar=False)
fit_seconds = time.time() - t0
print(f"sampling wall time: {fit_seconds / 60:.1f} min")
RESULTS["sampling"] = {"chains": 2, "tune": 1000, "draws": 1000, "sampler": "NUTS (numpyro)",
                       "target_accept": 0.9, "wall_minutes": round(fit_seconds / 60, 1)}

# %% [markdown]
r"""
## 7. Diagnostics

### 7.1 Convergence
"""

# %%
summ = az.summary(idata, var_names=["alpha", "tau", "sigma", "b"], round_to=4)
div = int(idata.sample_stats["diverging"].sum())
rhat_max = float(summ["r_hat"].max())
ess_bulk_min = float(summ["ess_bulk"].min()); ess_tail_min = float(summ["ess_tail"].min())
print(f"divergences: {div} | max R-hat: {rhat_max:.4f} | min bulk ESS: {ess_bulk_min:.0f} | min tail ESS: {ess_tail_min:.0f}")
display(summ.loc[[f"alpha[{z}]" for z in ZONES] + ["tau", "sigma"]])
RESULTS["diagnostics"] = {"divergences": div, "rhat_max": round(rhat_max, 3), "ess_bulk_min": int(ess_bulk_min),
                          "ess_tail_min": int(ess_tail_min), "n_params_checked": int(len(summ))}
post = idata.posterior
tau_d = post["tau"].values.ravel(); sigma_d = post["sigma"].values.ravel()
RESULTS["hyper"] = {"tau_mean": round(float(tau_d.mean()), 3),
                    "tau_90": [round(float(x), 3) for x in np.quantile(tau_d, [0.05, 0.95])],
                    "sigma_mean": round(float(sigma_d.mean()), 2),
                    "sigma_90": [round(float(x), 2) for x in np.quantile(sigma_d, [0.05, 0.95])]}
alpha_hl = np.log(2) / np.exp(post["alpha"].values.reshape(-1, Z))
RESULTS["hyper"]["zone_half_life_post_mean_h"] = {z: round(float(alpha_hl[:, i].mean()), 1) for i, z in enumerate(ZONES)}
RESULTS["hyper"]["zone_half_life_true_h"] = {z: round(float(np.log(2) / K_LEGACY[i]), 1) for i, z in enumerate(ZONES)}
print(RESULTS["hyper"])

az.plot_trace(idata, var_names=["tau", "sigma", "alpha"], compact=True, figsize=(9, 5.5))
plt.tight_layout(); plt.show()

# %% [markdown]
r"""
### 7.2 Posterior predictive checks

Using 400 posterior draws, replicated reports are drawn for every training check-in and compared with the observed ones (a) as overall category frequencies and (b) as the mean reported level by hours since that zone's last session, which is where the decay rate matters.
"""

# %%
draw_idx = np.random.default_rng(1).choice(tau_d.size, min(400, tau_d.size), replace=False)
k_draws = post["k"].values.reshape(-1, U, Z)[draw_idx]           # (D, U, Z)
sig_draws = sigma_d[draw_idx]


def latent_obs_all(k_draws, user_list, which):
    """Latent score at each report for every draw, aligned with obs_arrays(user_list, which)."""
    blocks = []
    for ui, us in enumerate(user_list):
        sel = {"train": ~us["is_test"], "test": us["is_test"], "all": np.ones(len(us["t_chk"]), bool)}[which]
        if not sel.any():
            continue
        s = latent_at(k_draws[:, ui, :], us["T"], us["inc"], us["t_chk"][sel])      # (D, n, Z)
        blocks.append(s.reshape(s.shape[0], -1))
    return np.concatenate(blocks, axis=1)


S_tr = latent_obs_all(k_draws, users, "train")                    # (D, N)
P_tr = ordinal_probs(S_tr, sig_draws[:, None, None])                     # (D, N, 5)
rng_ppc = np.random.default_rng(2)
u_rand = rng_ppc.random(P_tr.shape[:2])
y_rep = (u_rand[..., None] > np.cumsum(P_tr, axis=-1)).sum(-1)   # (D, N)

obs_freq = np.bincount(yo, minlength=5) / yo.size
rep_freq = np.stack([np.bincount(r, minlength=5) / r.size for r in y_rep])
hrs = np.where(jo < J, dto, np.nan)
bins = [0, 12, 24, 36, 48, 72, 96, 144, 1e9]
labels = ["0-12", "12-24", "24-36", "36-48", "48-72", "72-96", "96-144", ">144"]
bi = np.digitize(hrs, bins) - 1
STIM = np.zeros((J, U, Z))
for ui, us in enumerate(users):
    STIM[:us["n_sessions"], ui] = us["stim"]
ok = ~np.isnan(hrs) & (STIM[np.minimum(jo, J - 1), uo, zo] > 0)  # zone actually trained in that last session
obs_mean = np.array([yo[ok & (bi == b_)].mean() for b_ in range(len(labels))])
rep_mean = np.array([[r[ok & (bi == b_)].mean() for b_ in range(len(labels))] for r in y_rep])

fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
x = np.arange(5)
axs[0].bar(x, obs_freq, color="#D1D5DB", label="observed")
lo, hi = np.quantile(rep_freq, [0.05, 0.95], axis=0)
axs[0].errorbar(x, rep_freq.mean(0), yerr=[rep_freq.mean(0) - lo, hi - rep_freq.mean(0)], fmt="o",
                color=C_MODEL, label="replicated, 90% interval")
axs[0].set(xticks=x, xticklabels=CATS, ylabel="share of reports", title="Report categories")
axs[0].legend(frameon=False, fontsize=8.5)
xb = np.arange(len(labels))
lo, hi = np.quantile(rep_mean, [0.05, 0.95], axis=0)
axs[1].fill_between(xb, lo, hi, color=C_MODEL, alpha=0.25, label="replicated, 90% interval")
axs[1].plot(xb, obs_mean, "o-", color=C_TRUE, label="observed")
axs[1].set(xticks=xb, xticklabels=labels, xlabel="hours since that zone was trained",
           ylabel="mean level (0 = fresh ... 4 = sore)", title="Recovery curve in the reports")
axs[1].legend(frameon=False, fontsize=8.5)
plt.suptitle("Posterior predictive checks (synthetic training data)", y=1.02)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig5_ppc.png", bbox_inches="tight"); plt.show()
inside = ((obs_mean >= lo) & (obs_mean <= hi))
print(f"observed curve inside the 90% replicated band in {inside.sum()} of {len(labels)} time bins")
RESULTS["ppc"] = {"bins_inside_90": int(inside.sum()), "n_bins": len(labels),
                  "max_abs_freq_gap": round(float(np.abs(obs_freq - rep_freq.mean(0)).max()), 4)}

# %% [markdown]
r"""
## 8. Validation (synthetic)

Four estimators of each user's per-zone decay constant $k_{uz}$ are compared against the known truth:

* **Hierarchical**: posterior mean of $\log k_{uz}$ from the fit above.
* **Legacy heuristic**: the app's rate after replaying every session through the ported `personalDecayOffset` learner.
* **Constant**: the app's fixed constants with no personalisation (offset 0). Because the synthetic population mean equals these constants, this baseline is right on average.
* **No pooling**: per-user maximum likelihood of $b_u$ from the same training reports, with zone means fixed at the app's constants and $\sigma$ fixed at the posterior mean (a generous setting for this baseline).

Error is measured as $|\log \hat k - \log k|$, which equals the absolute log-ratio of estimated to true half-life. It is reported both as that log value and as the median absolute half-life error in hours.
"""

# %%
B_GRID = np.linspace(-2.0, 2.0, 401)
sigma_hat = float(sigma_d.mean()); tau_hat = float(tau_d.mean())
alpha_hat = post["alpha"].values.reshape(-1, Z).mean(0)


def grid_loglik(us, alpha_vec, sigma_, sel):
    """log-likelihood of a user's selected reports over B_GRID."""
    if not sel.any():
        return np.zeros(B_GRID.size)
    kg = np.exp(alpha_vec[None, :] + B_GRID[:, None])                         # (G, Z)
    s = latent_at(kg, us["T"], us["inc"], us["t_chk"][sel])                     # (G, n, Z)
    p = ordinal_probs(s, sigma_)                                                # (G, n, Z, 5)
    y = us["y"][sel]
    return np.log(np.take_along_axis(p, y[None, :, :, None], axis=-1)[..., 0]).sum(axis=(1, 2))


rows = []
logk_post = np.log(post["k"].values.reshape(-1, U, Z))
for ui, us in enumerate(users):
    ll = grid_loglik(us, np.log(K_LEGACY), sigma_hat, ~us["is_test"])
    b_np = B_GRID[np.argmax(ll)] if (~us["is_test"]).any() and np.ptp(ll) > 0 else 0.0
    for zi, z in enumerate(ZONES):
        lk = logk_post[:, ui, zi]
        rows.append({"user": ui, "zone": z, "sessions": us["n_sessions"],
                     "reports": int((~us["is_test"]).sum()) * Z,
                     "zone_sessions": int((us["stim"][:, zi] > 0).sum()),
                     "true": np.log(us["k_true"][zi]),
                     "hier": lk.mean(), "hier_sd": lk.std(),
                     **{f"q{q}": np.quantile(lk, q / 1000) for q in (25, 50, 100, 250, 750, 900, 950, 975)},
                     "heur": np.log(-np.log(heuristic_rate(us["offsets"][-1])[zi])),
                     "const": np.log(K_LEGACY[zi]),
                     "nopool": np.log(K_LEGACY[zi]) + b_np})
V = pd.DataFrame(rows)
for m in ("hier", "heur", "const", "nopool"):
    V[f"err_{m}"] = (V[m] - V["true"]).abs()
    V[f"hlerr_{m}"] = (np.log(2) / np.exp(V[m]) - np.log(2) / np.exp(V["true"])).abs()
overall = {m: {"mean_abs_log_err": round(float(V[f"err_{m}"].mean()), 3),
               "median_abs_half_life_err_h": round(float(V[f"hlerr_{m}"].median()), 1)}
           for m in ("hier", "heur", "const", "nopool")}
RESULTS["validation_overall"] = overall
pd.DataFrame(overall).T

# %% [markdown]
r"""
### 8.1 True versus estimated rates
"""

# %%
hl = lambda lk: np.log(2) / np.exp(lk)
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
lim = [hl(V["true"]).min() * 0.85, hl(V["true"]).max() * 1.15]
for ax, m, title, col in ((axs[0], "hier", "Hierarchical Bayes\n(posterior mean, 80% interval)", C_MODEL),
                          (axs[1], "heur", "Legacy heuristic\n(personalDecayOffset)", C_HEUR)):
    if m == "hier":
        ax.vlines(hl(V["true"]), hl(V["q900"]), hl(V["q100"]), color=col, alpha=0.18, lw=1)
    sc = ax.scatter(hl(V["true"]), hl(V[m]), c=np.log2(V["sessions"]), cmap="viridis", s=12, alpha=0.85)
    ax.plot(lim, lim, color="k", lw=0.8, ls=":")
    ax.set(xlim=lim, ylim=lim, xscale="log", yscale="log", xlabel="true half-life (h)", title=title)
    ticks = [15, 20, 30, 40, 60, 80]
    ax.set_xticks(ticks); ax.set_yticks(ticks); ax.set_xticklabels(ticks); ax.set_yticklabels(ticks)
    ax.minorticks_off()
axs[0].set_ylabel("estimated half-life (h)")
cb = fig.colorbar(sc, ax=axs, shrink=0.85, pad=0.02)
cb.set_ticks(np.log2([1, 4, 16, 64])); cb.set_ticklabels(["1", "4", "16", "64"]); cb.set_label("sessions logged")
fig.suptitle("Synthetic users: true versus estimated recovery half-life, every user-zone", y=1.08)
plt.savefig(f"{FIG_DIR}/fig1_true_vs_estimated.png", bbox_inches="tight"); plt.show()
r_h = stats.spearmanr(V["true"], V["hier"]).statistic
r_heur = stats.spearmanr(V["true"], V["heur"]).statistic
print(f"Spearman correlation with the truth: hierarchical {r_h:.3f}, heuristic {r_heur:.3f}")
print("Heuristic offsets at the end of the replay:", Counter(np.round(np.concatenate([u['offsets'][-1] for u in users]), 4)).most_common(4))
final_off = np.concatenate([u["offsets"][-1] for u in users])
heur_at_bound = float(np.mean(np.isclose(final_off, OFFSET_BOUND)))
learned = final_off != 0
print(f"heuristic learner active in {learned.mean():.1%} of user-zones; of those, {np.mean(final_off[learned] > 0):.1%} ended positive "
      f"and {np.mean(np.isclose(final_off[learned], OFFSET_BOUND)):.1%} at the +0.008 bound")
RESULTS["true_vs_est"] = {"spearman_hier": round(float(r_h), 3), "spearman_heur": round(float(r_heur), 3),
                          "heur_share_offset_at_plus_bound": round(heur_at_bound, 3),
                          "heur_share_learner_active": round(float(learned.mean()), 3),
                          "heur_share_positive_when_active": round(float(np.mean(final_off[learned] > 0)), 3),
                          "heur_share_at_bound_when_active": round(float(np.mean(np.isclose(final_off[learned], OFFSET_BOUND))), 3)}

# %% [markdown]
r"""
### 8.2 Shrinkage versus the amount of data

Shrinkage is measured in two ways. First, the posterior standard deviation of $b_u$ relative to the population scale $\tau$: 1 means "nothing learned about this user", 0 means "fully determined". Second, the pooling factor $\lambda_u = 1 - \frac{\hat b_u^{\text{hier}}}{\hat b_u^{\text{no-pool}}}$, the share of the user's own estimate that is pulled back toward the population mean.
"""

# %%
per_user = V.groupby("user").agg(sessions=("sessions", "first"), reports=("reports", "first"),
                                 err_hier=("err_hier", "mean"), err_heur=("err_heur", "mean"),
                                 err_const=("err_const", "mean"), err_nopool=("err_nopool", "mean")).reset_index()
b_post = post["b"].values.reshape(-1, U)
per_user["b_sd_ratio"] = b_post.std(0) / tau_hat
per_user["b_hier"] = b_post.mean(0)
per_user["b_true"] = [u["b_true"] for u in users]
per_user["b_nopool"] = [V[(V.user == i)]["nopool"].iloc[0] - np.log(K_LEGACY[0]) for i in range(U)]
mask_pf = per_user["b_nopool"].abs() > 0.05
per_user.loc[mask_pf, "pooling"] = 1 - per_user.loc[mask_pf, "b_hier"] / per_user.loc[mask_pf, "b_nopool"]

fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
axs[0].scatter(per_user["sessions"], per_user["b_sd_ratio"], color=C_MODEL, s=18)
g = per_user.groupby("sessions")["b_sd_ratio"].median()
axs[0].plot(g.index, g.values, color=C_MODEL, lw=1.2)
axs[0].axhline(1, color="k", lw=0.8, ls=":")
axs[0].set(xscale="log", xlabel="sessions logged (log scale)", ylabel=r"posterior sd of $b_u$ / $\hat\tau$",
           title="Uncertainty about the user shrinks with data", ylim=(0, 1.15))
pf = per_user.dropna(subset=["pooling"])
axs[1].scatter(pf["sessions"], pf["pooling"].clip(-0.2, 1.2), color=C_NOPOOL, s=18)
g2 = pf.groupby("sessions")["pooling"].median()
axs[1].plot(g2.index, g2.clip(-0.2, 1.2).values, color=C_NOPOOL, lw=1.2)
axs[1].set(xscale="log", xlabel="sessions logged (log scale)", ylabel="pooling factor (1 = fully pooled)",
           title="Pull toward the population weakens with data", ylim=(-0.25, 1.25))
plt.suptitle("Shrinkage (synthetic)", y=1.02)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig2_shrinkage.png", bbox_inches="tight"); plt.show()
sd_by_n = per_user.groupby("sessions")["b_sd_ratio"].median()
RESULTS["shrinkage"] = {"sd_ratio_median_by_sessions": {int(k_): round(float(v), 3) for k_, v in sd_by_n.items()},
                        "pooling_median_by_sessions": {int(k_): round(float(v), 3) for k_, v in g2.items()}}
print(RESULTS["shrinkage"])

# %% [markdown]
r"""
### 8.3 Credible-interval coverage

For each user-zone, does the central credible interval for $\log k_{uz}$ contain the true value? Coverage is computed at 50%, 80%, 90% and 95%, overall and split by amount of data. User-zones within a user share $b_u$, so they are not independent; the binomial intervals shown (Wilson, treating the **60 users** as the effective sample size, which is conservative) indicate sampling noise.
"""

# %%
levels = {50: ("q250", "q750"), 80: ("q100", "q900"), 90: ("q50", "q950"), 95: ("q25", "q975")}
V["q50"] = [np.quantile(logk_post[:, r.user, ZONES.index(r.zone)], 0.05) for r in V.itertuples()]
V["q950"] = [np.quantile(logk_post[:, r.user, ZONES.index(r.zone)], 0.95) for r in V.itertuples()]
V["bucket"] = pd.cut(V["sessions"], [0, 4, 16, 80], labels=["1-4 sessions", "6-16 sessions", "24-80 sessions"])


def wilson(p, n, z=1.96):
    d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


cov_rows = []
for lvl, (a, b_) in levels.items():
    hit = (V["true"] >= V[a]) & (V["true"] <= V[b_])
    lo_, hi_ = wilson(hit.mean(), U)
    cov_rows.append({"nominal": lvl, "bucket": "all", "coverage": hit.mean(), "lo": lo_, "hi": hi_})
    for bk, grp in V.groupby("bucket", observed=True):
        h_ = ((grp["true"] >= grp[a]) & (grp["true"] <= grp[b_])).mean()
        cov_rows.append({"nominal": lvl, "bucket": bk, "coverage": h_, "lo": np.nan, "hi": np.nan})
COV = pd.DataFrame(cov_rows)
fig, ax = plt.subplots(figsize=(5.4, 4))
ax.plot([45, 100], [45, 100], color="k", lw=0.8, ls=":")
allc = COV[COV.bucket == "all"]
ax.errorbar(allc.nominal, allc.coverage * 100, yerr=[(allc.coverage - allc.lo) * 100, (allc.hi - allc.coverage) * 100],
            fmt="o-", color=C_MODEL, label="all user-zones", capsize=3)
for bk, mk in zip(["1-4 sessions", "6-16 sessions", "24-80 sessions"], ["s", "^", "D"]):
    c = COV[COV.bucket == bk]
    ax.plot(c.nominal, c.coverage * 100, mk, ms=5, alpha=0.7, label=bk)
ax.set(xlabel="nominal coverage (%)", ylabel="empirical coverage (%)", title="Credible-interval coverage (synthetic)",
       xlim=(45, 100), ylim=(35, 102))
ax.legend(frameon=False, fontsize=8.5)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig3_coverage.png", bbox_inches="tight"); plt.show()
display(COV.pivot(index="bucket", columns="nominal", values="coverage").round(3))
RESULTS["coverage"] = {int(r.nominal): round(float(r.coverage), 3) for r in COV[COV.bucket == "all"].itertuples()}
RESULTS["coverage_by_bucket"] = {str(bk): {int(r.nominal): round(float(r.coverage), 3) for r in grp.itertuples()}
                                 for bk, grp in COV[COV.bucket != "all"].groupby("bucket")}

# %% [markdown]
r"""
### 8.4 Error against the baselines, by amount of data
"""

# %%
V["sbucket"] = pd.cut(V["sessions"], [0, 2, 4, 8, 16, 32, 80],
                      labels=["1-2", "3-4", "6-8", "12-16", "24-32", "48-80"])
E = V.groupby("sbucket", observed=True)[[f"err_{m}" for m in ("hier", "heur", "const", "nopool")]].mean()
n_users_b = V.groupby("sbucket", observed=True)["user"].nunique()
# bootstrap over users for the difference hierarchical - constant
boot = []
rngb = np.random.default_rng(3)
for bk, grp in V.groupby("sbucket", observed=True):
    uids = grp.user.unique()
    d = grp.groupby("user")[["err_hier", "err_const", "err_heur"]].mean()
    bs = [d.loc[rngb.choice(uids, uids.size)].mean() for _ in range(2000)]
    bs = pd.DataFrame(bs)
    boot.append({"sbucket": bk, "users": uids.size,
                 "hier_minus_const": d.err_hier.mean() - d.err_const.mean(),
                 "lo": np.quantile(bs.err_hier - bs.err_const, 0.05), "hi": np.quantile(bs.err_hier - bs.err_const, 0.95),
                 "hier_minus_heur": d.err_hier.mean() - d.err_heur.mean(),
                 "lo_h": np.quantile(bs.err_hier - bs.err_heur, 0.05), "hi_h": np.quantile(bs.err_hier - bs.err_heur, 0.95)})
BOOT = pd.DataFrame(boot).set_index("sbucket")

fig, ax = plt.subplots(figsize=(8, 3.8))
xb = np.arange(len(E))
for off, m, lab, col in ((-0.3, "hier", "Hierarchical Bayes", C_MODEL), (-0.1, "heur", "Legacy heuristic", C_HEUR),
                         (0.1, "const", "Constant (no personalisation)", C_CONST), (0.3, "nopool", "No pooling (per-user MLE)", C_NOPOOL)):
    ax.bar(xb + off, E[f"err_{m}"], width=0.2, color=col, label=lab)
ax.set(xticks=xb, xticklabels=[f"{i}\n({n} users)" for i, n in zip(E.index, n_users_b)],
       xlabel="sessions logged per user", ylabel=r"mean $|\log\hat k - \log k|$",
       title="Rate-estimation error by amount of data (synthetic, lower is better)")
ax.legend(frameon=False, fontsize=8.5, ncol=2)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig4_error_vs_baseline.png", bbox_inches="tight"); plt.show()
display(pd.concat([E.round(3), BOOT.round(3)], axis=1))
RESULTS["error_by_sessions"] = {str(k_): {m: round(float(E.loc[k_, f"err_{m}"]), 3) for m in ("hier", "heur", "const", "nopool")}
                                for k_ in E.index}
RESULTS["error_diff_vs_const_90ci"] = {str(k_): [round(float(r.hier_minus_const), 3), round(float(r.lo), 3), round(float(r.hi), 3)]
                                      for k_, r in BOOT.iterrows()}
RESULTS["error_diff_vs_heur_90ci"] = {str(k_): [round(float(r.hier_minus_heur), 3), round(float(r.lo_h), 3), round(float(r.hi_h), 3)]
                                     for k_, r in BOOT.iterrows()}

# %% [markdown]
r"""
### 8.5 Held-out prediction of self-reports

The final 25% of every user's check-ins were never used for fitting. For each method, the held-out reports are scored by the log predictive density (average per report; higher is better) and by the accuracy of the most probable category. The baselines are given the hierarchical model's posterior-mean $\sigma$, because they have no noise model of their own; this favours them.
"""

# %%
test_users = [i for i, u in enumerate(users) if u["is_test"].any()]
_, _, _, _, y_te = obs_arrays(users, "test")
S_te = latent_obs_all(k_draws, users, "test")
P_te = ordinal_probs(S_te, sig_draws[:, None, None]).mean(0)                     # posterior predictive (N, 5)
res_te = {"hier": P_te}
for m in ("heur", "const", "nopool"):
    kk = np.zeros((1, U, Z))
    for ui in range(U):
        kk[0, ui] = np.exp(V[V.user == ui].sort_values("zone", key=lambda s: s.map(ZONES.index))[m].values)
    res_te[m] = ordinal_probs(latent_obs_all(kk, users, "test"), sigma_hat)[0]
held = {}
for m, P in res_te.items():
    lp = np.log(P[np.arange(y_te.size), y_te])
    held[m] = {"lpd_per_report": round(float(lp.mean()), 4), "accuracy": round(float((P.argmax(1) == y_te).mean()), 4)}
# Non-'fresh' reports only: where recovery speed matters
nf = y_te > 0
for m, P in res_te.items():
    held[m]["lpd_non_fresh"] = round(float(np.log(P[np.arange(y_te.size), y_te])[nf].mean()), 4)
held_df = pd.DataFrame(held).T
display(held_df)
RESULTS["heldout"] = {"n_reports": int(y_te.size), "n_non_fresh": int(nf.sum()), **held}

# %% [markdown]
r"""
## 9. Cold start: sequential updating for new users (synthetic)

In the app, the population fit would be done offline and shipped with the release. Each phone then only has to update **one number per user**, $b_u$, which can be done exactly on a grid of 401 points. This section tests that deployable procedure on 40 new synthetic users who were not part of the fit, using only the reports available after each user's first $n$ sessions.

Two versions are compared. The **full** version ships 40 posterior draws of $(\alpha, \tau, \sigma)$ and keeps one grid per draw, weighting draws by how well they explain the user's reports, so uncertainty about the population is carried through. The **plug-in** version fixes the hyperparameters at their posterior means, which is simpler but ignores that uncertainty. Both are cheap enough for a phone.
"""

# %%
N_STEPS = [0, 1, 2, 4, 8, 16, 32, 64, 80]
M_POP = 40                                                    # population posterior draws shipped to the device
pop_idx = np.random.default_rng(5).choice(tau_d.size, M_POP, replace=False)
alpha_pop = post["alpha"].values.reshape(-1, Z)[pop_idx]; tau_pop = tau_d[pop_idx]; sigma_pop = sigma_d[pop_idx]


def grid_report_ll(us, alpha_vec, sigma_):
    """(G, n_checkins) log-likelihood of each check-in (all six zones) over B_GRID."""
    kg = np.exp(alpha_vec[None, :] + B_GRID[:, None])
    s_ = latent_at(kg, us["T"], us["inc"], us["t_chk"])
    p_ = ordinal_probs(s_, sigma_)
    return np.log(np.take_along_axis(p_, us["y"][None, :, :, None], axis=-1)[..., 0]).sum(axis=2)


def weighted_quantile(vals, w, qs):
    o = np.argsort(vals); c = np.cumsum(w[o]); c /= c[-1]
    return [vals[o][np.searchsorted(c, q)] for q in qs]


cs = []
t0 = time.time()
for us in new_users:
    LL_pop = np.stack([grid_report_ll(us, alpha_pop[m], sigma_pop[m]) for m in range(M_POP)])   # (M, G, n)
    LL_plug = grid_report_ll(us, alpha_hat, sigma_hat)
    LL_np = grid_report_ll(us, np.log(K_LEGACY), sigma_hat)
    for n in N_STEPS:
        t_cut = us["T"][n] if n < len(us["T"]) else np.inf
        sel = us["t_chk"] < t_cut
        # (a) full posterior: mixture over population draws, weighted by each draw's marginal likelihood
        lp = stats.norm.logpdf(B_GRID[None, :], 0, tau_pop[:, None]) + LL_pop[:, :, sel].sum(-1)    # (M, G)
        w = np.exp(lp - lp.max()); w /= w.sum()
        # (b) plug-in: hyperparameters fixed at posterior means
        lq = stats.norm.logpdf(B_GRID, 0, tau_hat) + LL_plug[:, sel].sum(-1)
        wq = np.exp(lq - lq.max()); wq /= wq.sum(); cq = np.cumsum(wq)
        bq_mean = float((wq * B_GRID).sum())
        bq_lo, bq_hi = B_GRID[np.searchsorted(cq, 0.05)], B_GRID[np.searchsorted(cq, 0.95)]
        ll_np = LL_np[:, sel].sum(-1)
        b_np = B_GRID[np.argmax(ll_np)] if sel.any() and np.ptp(ll_np) > 0 else 0.0
        off = us["offsets"][n - 1] if n > 0 else np.zeros(Z)
        for zi in range(Z):
            tr = np.log(us["k_true"][zi])
            vals = (alpha_pop[:, zi][:, None] + B_GRID[None, :]).ravel()
            lo_, hi_ = weighted_quantile(vals, w.ravel(), [0.05, 0.95])
            cs.append({"n": n, "reports": int(sel.sum()) * Z,
                       "err_hier": abs(float((w.ravel() * vals).sum()) - tr),
                       "cover90": lo_ <= tr <= hi_, "width90": hi_ - lo_,
                       "err_plugin": abs(alpha_hat[zi] + bq_mean - tr),
                       "cover90_plugin": alpha_hat[zi] + bq_lo <= tr <= alpha_hat[zi] + bq_hi,
                       "err_heur": abs(np.log(-np.log(heuristic_rate(off)[zi])) - tr),
                       "err_const": abs(np.log(K_LEGACY[zi]) - tr),
                       "err_nopool": abs(np.log(K_LEGACY[zi]) + b_np - tr)})
print(f"cold-start evaluation: {time.time() - t0:.0f}s")
CS = pd.DataFrame(cs).groupby("n").agg(reports=("reports", "mean"), err_hier=("err_hier", "mean"),
                                       err_plugin=("err_plugin", "mean"), err_heur=("err_heur", "mean"),
                                       err_const=("err_const", "mean"), err_nopool=("err_nopool", "mean"),
                                       cover90=("cover90", "mean"), cover90_plugin=("cover90_plugin", "mean"),
                                       width90=("width90", "mean"))
display(CS.round(3))

fig, axs = plt.subplots(1, 2, figsize=(10, 3.7))
xn = np.arange(len(N_STEPS))
for m, lab, col, ls in (("hier", "Hierarchical Bayes (on-device update)", C_MODEL, "-"), ("heur", "Legacy heuristic", C_HEUR, "--"),
                        ("const", "Constant", C_CONST, ":"), ("nopool", "No pooling (MLE)", C_NOPOOL, "-.")):
    axs[0].plot(xn, CS[f"err_{m}"], ls, marker="o", ms=4, color=col, label=lab)
axs[0].set(xticks=xn, xticklabels=N_STEPS, xlabel="sessions logged so far", ylabel=r"mean $|\log\hat k - \log k|$",
           title="Error as a new user logs sessions")
axs[0].legend(frameon=False, fontsize=8)
axs[1].plot(xn, CS["cover90"] * 100, "o-", color=C_MODEL, label="coverage of 90% interval")
axs[1].axhline(90, color="k", lw=0.8, ls=":")
ax2 = axs[1].twinx()
ax2.bar(xn, CS["width90"], color=C_MODEL, alpha=0.18, label="interval width")
axs[1].plot(xn, CS["cover90_plugin"] * 100, "s--", color=C_CONST, ms=4, label="plug-in hyperparameters")
ax2.set_ylabel(r"90% interval width for $\log k$")
axs[1].set(xticks=xn, xticklabels=N_STEPS, xlabel="sessions logged so far", ylabel="coverage (%)",
           ylim=(0, 105), title="Calibration and width during cold start")
axs[1].set_zorder(ax2.get_zorder() + 1); axs[1].patch.set_visible(False)
axs[1].legend(frameon=False, fontsize=8, loc="lower left")
plt.suptitle("Cold start on 40 new synthetic users", y=1.02)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig6_cold_start.png", bbox_inches="tight"); plt.show()
RESULTS["cold_start"] = {int(n): {c: round(float(CS.loc[n, c]), 3) for c in CS.columns} for n in CS.index}

# %% [markdown]
r"""
## 10. Case study: one real user (N = 1, illustrative only)

This section uses my own exported Valen log. It is **one person**, so nothing here generalises, and it is shown only to illustrate what the model does with real training data. Only aggregates are printed. The raw log is read from a local path and is not distributed with this notebook.

The export contains **no recovery outcome**: no repeated body checks or soreness ratings. The onboarding body check is empty, and the only per-session rating is post-workout exertion, which describes effort, not recovery. The honest consequence is that the hierarchical model **cannot learn anything about this user's own recovery rate from this file**. The posterior for $b_u$ equals the population distribution, which is exactly the cold-start state. The case study therefore shows:

1. the training load the engine derives from the real log (aggregates);
2. what the legacy heuristic did with that log (its offset is driven by the training schedule alone);
3. the cold-start prediction for this user, with uncertainty, compared with the fixed constant and the heuristic.
"""

# %%
EXPORT = os.environ.get("VALEN_EXPORT", "")
real = None
if EXPORT and os.path.exists(EXPORT):
    raw = json.load(open(EXPORT))
    hist = raw["workoutHistory"]
    prof = raw.get("profile", {})

    def ts(s):
        if s.get("loggedAt"):
            return s["loggedAt"] / 3.6e6
        # sessions without a logged time: assume 18:00 UTC on the logged date (assumption, see section 11)
        return datetime.strptime(s["date"], "%Y-%m-%d").replace(hour=18, tzinfo=timezone.utc).timestamp() / 3600

    hist = sorted(hist, key=ts)
    t_base = ts(hist[0])
    sessions, n_sets, n_cardio, n_quick = [], 0, 0, 0
    for s in hist:
        rec = {"t": ts(s) - t_base, "exertion": s.get("perceivedExertion")}
        if s.get("quickLog"):
            rec["quickLog"] = s["quickLog"]; n_quick += 1; n_sets += s["quickLog"].get("primarySets", 0)
        else:
            exs = []
            for e in s.get("exercises") or []:
                snap = e.get("exerciseSnapshot") or {}
                if snap.get("type") in ("cardio", "combat"):
                    n_cardio += 1; continue
                exs.append({"ex": snap, "sets": e.get("sets") or [], "loadMode": e.get("loadMode")})
                n_sets += len([x for x in e.get("sets") or [] if x.get("completed") is not False])
            rec["exercises"] = exs
        sessions.append(rec)
    T_r = np.array([s["t"] for s in sessions])
    inc_r, stim_r, off_r, conf_r = replay_app(sessions, bw=prof.get("bodyWeightKg") or DEFAULT_BODYWEIGHT_KG,
                                      experience=prof.get("experience", "intermediate"))
    span_days = (T_r[-1] - T_r[0]) / 24
    trained = stim_r > 0
    gaps = {z: np.diff(T_r[trained[:, i]]) for i, z in enumerate(ZONES)}
    exertion = Counter(s.get("perceivedExertion") for s in hist)
    real = {"sessions": len(hist), "span_days": round(float(span_days), 0),
            "sessions_per_week": round(len(hist) / (span_days / 7), 2),
            "working_sets_total": int(n_sets), "quick_log_sessions": n_quick, "cardio_entries_excluded": n_cardio,
            "sessions_without_time_of_day": int(sum(1 for s in hist if not s.get("loggedAt"))),
            "median_gap_between_sessions_h_by_zone": {z: round(float(np.median(g)), 0) if g.size else None for z, g in gaps.items()},
            "sessions_training_zone": {z: int(trained[:, i].sum()) for i, z in enumerate(ZONES)},
            "exertion_labels": dict(exertion),
            "self_reports_available": 0,
            "exported_personalDecayOffset": {z: raw["bodyState"]["zones"][z].get("personalDecayOffset") for z in ZONES},
            "replayed_heuristic_offset_final": {z: round(float(o), 4) for z, o in zip(ZONES, off_r[-1])},
            "replayed_heuristic_half_life_h": {z: round(float(half_life(r)), 1) for z, r in zip(ZONES, heuristic_rate(off_r[-1]))}}
    for k_, v in real.items():
        print(f"{k_}: {v}")
else:
    print("VALEN_EXPORT not set: the real-data case study is skipped in this run.")

# %%
if real is not None:
    # Cold-start prediction: hours for a typical session dose to fall below the 'fresh' cutpoint (score 20)
    zi = ZONES.index("legs")
    post_scores = latent_at(K_LEGACY[None], T_r, inc_r, T_r + 1e-6)[0][:, zi]
    dose = float(np.median(post_scores[stim_r[:, zi] > 0]))   # median legs score just after a legs session
    b_samp = np.random.default_rng(4).normal(0, tau_d[draw_idx][:, None], (draw_idx.size, 50)).ravel()
    a_samp = np.repeat(post["alpha"].values.reshape(-1, Z)[draw_idx, zi], 50)
    k_samp = np.exp(a_samp + b_samp)
    thr = CUTPOINTS[0]
    t_fresh = np.log(dose / thr) / k_samp
    t_const = np.log(dose / thr) / K_LEGACY[zi]
    t_heur = np.log(dose / thr) / -np.log(heuristic_rate(off_r[-1])[zi])
    real["legs_median_post_session_score"] = round(dose, 1)
    real["hours_to_fresh_cold_start_median"] = round(float(np.median(t_fresh)), 0)
    real["hours_to_fresh_cold_start_90"] = [round(float(x), 0) for x in np.quantile(t_fresh, [0.05, 0.95])]
    real["hours_to_fresh_constant"] = round(float(t_const), 0)
    real["hours_to_fresh_heuristic"] = round(float(t_heur), 0)

    tt = np.linspace(0, 120, 300)
    curves = dose * np.exp(-k_samp[:, None] * tt[None, :])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    lo_, med_, hi_ = np.quantile(curves, [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(tt, lo_, hi_, color=C_MODEL, alpha=0.2, label="hierarchical, cold start (90% band)")
    ax.plot(tt, med_, color=C_MODEL, lw=1.6, label="hierarchical, median")
    ax.plot(tt, dose * R_LEGACY[zi] ** tt, color=C_CONST, ls=":", lw=1.6, label=f"app constant ({R_LEGACY[zi]}/h)")
    ax.plot(tt, dose * heuristic_rate(off_r[-1])[zi] ** tt, color=C_HEUR, ls="--", lw=1.4,
            label="legacy heuristic after replaying the log")
    ax.axhline(thr, color="k", lw=0.7, ls="-.")
    ax.text(118, thr + 1.5, "'fresh' boundary (20)", ha="right", fontsize=8.5)
    ax.set(xlabel="hours after a typical legs session (median post-session score)", ylabel="legs score",
           title="Real user (N = 1): predicted legs recovery, no self-reports available")
    ax.legend(frameon=False, fontsize=8.5)
    plt.tight_layout(); plt.savefig(f"{FIG_DIR}/fig7_case_study.png", bbox_inches="tight"); plt.show()
    print({k_: real[k_] for k_ in real if k_.startswith(("legs", "hours"))})
    RESULTS["case_study"] = real

# %% [markdown]
r"""
## 11. Assumptions and things that could not be found

* **The described heuristic is not the current app.** It was removed by fatigue model version 2 (commit `8ad692e`, section 2). The baseline is reconstructed from commit `6b0610e`, the last version that contained it. My real log was recorded while the app ran engine versions between `5ebd83e` and `6b0610e`; here it is replayed with the `6b0610e` formulas, as the app itself replays history with its current engine.
* **No recovery outcome exists in the app's data.** The app has never collected repeated recovery self-reports. The onboarding body check is collected once and was empty in the real export. The observation model (periodic five-level body checks, about 35% of days, noise $\sigma = 8$) is therefore an **assumption** about a feature that would have to be built. The five levels and their scores are the app's own.
* **True population parameters are assumptions.** $\tau_{\text{true}} = 0.30$ and the zone means equal to the app's constants were chosen by me, not estimated. No published estimate of between-person variation in this score's decay exists.
* **One user effect for all zones.** The generator and model assume a user's zones are all faster or slower by the same factor. A user-by-zone interaction is not modelled.
* **Out of scope from the engine:** cardio and combat (separate decay rate 0.968), soreness and injury flags (0.990 and 0.9998), injury ramp-up, and the `RECOVERY_MULT` experience constants (defined in the legacy code but not used in decay). All simulated users are "intermediate".
* **Real-log details:** sessions without a recorded time of day (40 of 68) are placed at 18:00 UTC on their date. The exertion label "tough" exists in the log but has no entry in the legacy effort map, so the code treats it as 0, and so does this port. The export contains 68 sessions, not the roughly 71 I remembered; the most recent export on disk is dated 25 August 2026.
* **Spike-cap timing:** the legacy replay sets the first and last session timestamps from the whole history before replaying, and that is reproduced here. The live app (non-replay) path may have used timestamps known at the time instead; this was not verified on a device.
"""

# %% [markdown]
r"""
## 12. Limitations

* **Synthetic validation is optimistic.** The data were generated from the model family being fitted (well-specified). Real reports would carry user-specific response styles (one person's "tired" is another's "decent"), day-to-day noise that is not logistic, and recovery that is not a single exponential. The current app itself has moved to a three-component kernel.
* **Rate and reporting bias are partly confounded.** A user who always reports one level higher looks like a slow recoverer. A per-user reporting offset would be needed with real data, and it would need reports taken at a range of times after training to be separated from the rate.
* **The real case study is N = 1 and contains no outcome**, so it cannot validate anything; it only shows the cold-start state.
* **Plug-in cold start** ignores hyperparameter uncertainty.
* **Compute limits:** 2 chains of 1000 draws is enough for the diagnostics shown here, but it is not a large sample for tail quantities such as 95% intervals.
* **The comparison with the legacy heuristic is lopsided by construction.** The heuristic never consumed an outcome, so it cannot be expected to track individual rates. The more informative comparison is against the **constant** baseline, which is what the current app effectively does. The hierarchical model is only better than that when a user has enough reports, and it is not meaningfully better for users with very few sessions.
* Nothing here has been run in production, and no claim is made that it would work there.
"""

# %% [markdown]
r"""
## 13. How this maps back into the app

1. **Collect an outcome first.** Personalisation needs a signal. The cheapest is an optional, one-tap per-zone body check using the existing five-level scale, prompted at varied times after training, for example the next morning. An alternative with no extra burden is performance at a comparable load (rep drop-off at the same weight and RPE), which needs its own observation model.
2. **Fit the population offline.** Periodically fit the hierarchical model on consenting, pseudonymised users and ship $\hat\alpha_z$, $\hat\tau$ and $\hat\sigma$ as constants with the app release.
3. **Update each user on the device.** Keep a 401-point grid posterior for $b_u$ (section 9). Each body check is one likelihood multiplication over the grid: no sampling, no network, and microseconds per update. The posterior mean gives the personal rate, $k_{uz} = \exp(\hat\alpha_z + \mathbb E[b_u])$.
4. **Replace `confidence` with posterior width.** Show personalised forecasts only once the 90% interval for $b_u$ is narrower than some threshold. Until then, fall back to the population curve. This is the principled version of "+0.12 per session".
5. **Port to the current kernel.** In fatigue model version 2 the same idea applies to the three half-lives (6, 36 and 12 h): a user effect $b_u$ would scale all three component rates, or only the residual component, and the score function is unchanged. That port has not been done or validated here.
"""

# %%
RESULTS["generated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
RESULTS["versions"] = {"pymc": pm.__version__, "arviz": az.__version__, "numpyro": numpyro.__version__,
                       "jax": jax.__version__, "numpy": np.__version__, "python": platform.python_version()}
RESULTS["seed"] = SEED
with open("results.json", "w") as f:
    json.dump(RESULTS, f, indent=1, default=float)
print(json.dumps(RESULTS, indent=1, default=float)[:4000])
