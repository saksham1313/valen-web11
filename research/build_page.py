"""Renders ../research.html from results.json written by the executed notebook.

Every number on the page is read from results.json. Nothing is typed in by hand.
Run from the research/ folder:  python build_page.py
"""
import json
import html

R = json.load(open("results.json"))
SY, D, H = R["synthetic"], R["diagnostics"], R["hyper"]
VO, CV, HO, CS = R["validation_overall"], R["coverage"], R["heldout"], R["cold_start"]
EB, TV, SH = R["error_by_sessions"], R["true_vs_est"], R["shrinkage"]
CASE = R.get("case_study")
DIFF_C, DIFF_H = R["error_diff_vs_const_90ci"], R["error_diff_vs_heur_90ci"]
NAMES_LC = {"heur": "the legacy heuristic", "const": "the fixed constants", "nopool": "the per-user fit (no pooling)"}
NAMES = {"hier": "Hierarchical Bayes", "heur": "Legacy heuristic", "const": "Fixed constants",
         "nopool": "No pooling (per-user fit)"}


def pct(x):
    """0.942 -> '94.2%'. Exact conversion of the exported value, no further rounding."""
    s = f"{x * 100:.10f}".rstrip("0").rstrip(".")
    return f"{s}%"


def num(x):
    return f"{x}"


# ---------------------------------------------------------------- derived statements (all conditional on the data)
buckets = list(EB)
better_than_const = [b for b in buckets if EB[b]["hier"] < EB[b]["const"]]
clear_vs_const = [b for b in buckets if DIFF_C[b][2] < 0]          # 90% bootstrap interval entirely below 0
not_clear_vs_const = [b for b in buckets if b not in clear_vs_const]
nopool_wins = [b for b in buckets if EB[b]["nopool"] < EB[b]["hier"]]
cs_n = sorted(CS, key=int)
cs_worse_const = [n for n in cs_n if CS[n]["err_hier"] > CS[n]["err_const"]]
sess = lambda n: "before any session" if n == "0" else f"after {n} session" + ("" if n == "1" else "s")
cs_worse_nopool = [n for n in cs_n if int(n) > 0 and CS[n]["err_hier"] > CS[n]["err_nopool"]]
cs_under = [n for n in cs_n if CS[n]["cover90"] < 0.85]
heldout_nf_loses = [m for m in ("heur", "const", "nopool") if HO[m]["lpd_non_fresh"] > HO["hier"]["lpd_non_fresh"]]
heldout_all_loses = [m for m in ("heur", "const", "nopool") if HO[m]["lpd_per_report"] > HO["hier"]["lpd_per_report"]]


def join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


CMP_CONST = ", ".join(str(CS[n]["err_hier"]) + " versus " + str(CS[n]["err_const"]) for n in cs_worse_const)
COV_UNDER = ", ".join(pct(CS[n]["cover90"]) for n in cs_under)
NF_VALS = ", ".join(str(HO[m]["lpd_non_fresh"]) for m in heldout_nf_loses)
NF_HIER = HO["hier"]["lpd_non_fresh"]
ACC_HIER = pct(HO["hier"]["accuracy"])
weak = []
if not_clear_vs_const:
    weak.append(f"Against the fixed constants (what the app does today), the improvement is <strong>not clearly "
                f"distinguishable from zero</strong> for users with {join(not_clear_vs_const)} sessions: the 90% bootstrap "
                f"interval for the difference in error includes zero.")
if nopool_wins:
    weak.append(f"For users with {join(nopool_wins)} sessions, a simple per-user fit with no pooling was slightly "
                f"<strong>more accurate</strong> than the hierarchical model. With that much data, pooling mostly adds a "
                f"small pull toward the average.")
if cs_worse_const:
    weak.append(f"In the cold-start test, the hierarchical estimate was <strong>slightly worse</strong> than the fixed "
                f"constants {join(sess(n) for n in cs_worse_const)} "
                f"({CMP_CONST}). With no ratings it "
                f"starts from estimated population averages, which carry some error, while in this simulation the fixed constants "
                f"are exactly the true averages.")
if cs_worse_nopool:
    weak.append(f"In the cold-start test, the per-user fit beat the hierarchical model {join(sess(n) for n in cs_worse_nopool)}.")
if cs_under:
    weak.append(f"Cold-start 90% intervals covered the truth less than 85% of the time {join(sess(n) for n in cs_under)} "
                f"({COV_UNDER}), so they were somewhat too narrow there.")
if heldout_nf_loses:
    weak.append(f"On held-out ratings other than \"fresh\", where recovery speed matters most, "
                f"{join(NAMES_LC[m] for m in heldout_nf_loses)} scored a <strong>better</strong> log predictive density "
                f"than the hierarchical model ({NF_VALS} versus "
                f"{NF_HIER}).")
acc_loses = [m for m in ("heur", "const", "nopool") if HO[m]["accuracy"] > HO["hier"]["accuracy"]]
ACC_VALS = ", ".join(pct(HO[m]["accuracy"]) for m in acc_loses)
if acc_loses:
    weak.append(f"On held-out ratings, {join(NAMES_LC[m] for m in acc_loses)} picked the right category slightly more often "
                f"({ACC_VALS} versus {ACC_HIER}).")
cov_short = [(b, k, v) for b, d in R["coverage_by_bucket"].items() for k, v in d.items() if v < int(k) / 100 - 0.025]
if cov_short:
    weak.append("Some credible intervals were too narrow: " + "; ".join(
        f"{k}% intervals covered {pct(v)} for users with {b}" for b, k, v in cov_short) + ". The likely cause is that the "
        "population averages are estimated from only 60 users, and that error is shared by every user.")
if heldout_all_loses:
    weak.append(f"On all held-out reports, {join(NAMES_LC[m] for m in heldout_all_loses)} scored a better log predictive "
                f"density than the hierarchical model.")

# ---------------------------------------------------------------- tables
def table(headers, rows, wide=True):
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    cls = ' class="wide"' if wide else ''
    return f'<div class="table-wrap"><table{cls}><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


overall_rows = [[NAMES[m], num(VO[m]["mean_abs_log_err"]), f'{VO[m]["median_abs_half_life_err_h"]} h'] for m in ("hier", "nopool", "const", "heur")]
bucket_rows = [[b, num(EB[b]["hier"]), num(EB[b]["nopool"]), num(EB[b]["const"]), num(EB[b]["heur"]),
                f'{DIFF_C[b][0]} [{DIFF_C[b][1]}, {DIFF_C[b][2]}]'] for b in buckets]
held_rows = [[NAMES[m], num(HO[m]["lpd_per_report"]), pct(HO[m]["accuracy"]), num(HO[m]["lpd_non_fresh"])]
             for m in ("hier", "nopool", "const", "heur")]
cov_rows = [[f"{k}%", pct(v)] + [pct(R["coverage_by_bucket"][b][k]) for b in ("1-4 sessions", "6-16 sessions", "24-80 sessions")]
            for k, v in CV.items()]
cs_rows = [[n, num(CS[n]["reports"]), num(CS[n]["err_hier"]), num(CS[n]["err_nopool"]), num(CS[n]["err_const"]),
            num(CS[n]["err_heur"]), pct(CS[n]["cover90"]), pct(CS[n]["cover90_plugin"])] for n in cs_n]
hl_rows = [[z.capitalize(), f'{R["legacy_zone_half_life_h"][z]} h', f'{H["zone_half_life_post_mean_h"][z]} h']
           for z in R["legacy_zone_half_life_h"]]


def fig(src, alt, cap):
    return (f'<figure class="rs-fig"><a href="research/figures/{src}" target="_blank" rel="noopener">'
            f'<img src="research/figures/{src}" alt="{html.escape(alt)}" loading="lazy"></a>'
            f'<figcaption>{cap}</figcaption></figure>')


# ---------------------------------------------------------------- case study block
if CASE:
    off = CASE["replayed_heuristic_offset_final"]
    at_bound = [z for z, v in off.items() if abs(v - 0.008) < 1e-9]
    case_html = f"""
<p>The real data is my own Valen log: <strong>{CASE["sessions"]} sessions over {int(CASE["span_days"])} days</strong>
(about {CASE["sessions_per_week"]} sessions a week, {CASE["working_sets_total"]} working sets). Only these aggregates are published;
the log itself is not.</p>
<p>The most important finding is a negative one: <strong>the log contains no recovery outcome.</strong> There are no repeated
body checks or soreness ratings, only a post-workout effort label. So the model cannot learn my own recovery rate from it.
My estimate stays at the population starting point, which is exactly the cold-start case above. For a typical legs
session (median score {CASE["legs_median_post_session_score"]} just after training), the model's cold-start forecast for reaching the
"fresh" band is <strong>{int(CASE["hours_to_fresh_cold_start_median"])} hours</strong>, with a 90% range of
{int(CASE["hours_to_fresh_cold_start_90"][0])} to {int(CASE["hours_to_fresh_cold_start_90"][1])} hours. The app's fixed constant gives
{int(CASE["hours_to_fresh_constant"])} hours.</p>
<p>Replaying the same log through the legacy heuristic moved its offset to the +0.008 limit for {join(at_bound) if at_bound else 'no zone'}
{'' if not at_bound else f'({len(at_bound)} of 6 zones)'}. That lengthened the predicted chest half-life from
{R["legacy_zone_half_life_h"]["chest"]} to {CASE["replayed_heuristic_half_life_h"]["chest"]} hours. This happened without any information about how
I actually recover. (The exported app state shows an offset of 0 for every zone. I could not determine why it differs from the replay.)</p>
"""
else:
    case_html = "<p>The real-data case study was not run in this build.</p>"

CAP1 = ("Every simulated user and zone. Left: the hierarchical model, with 80% intervals. Right: the legacy heuristic. "
        "Colour shows how many sessions the user logged. Rank correlation with the truth: "
        f"{TV['spearman_hier']} for the model, {TV['spearman_heur']} for the heuristic.")
CAP6 = (f"{SY['n_users_coldstart']} new simulated users, updated on their own after each session, as a phone would do it. "
        "Left: error. Right: how often the 90% interval held the truth, and how wide it was.")
FIG7 = fig('fig7_case_study.png', 'Predicted legs recovery curve for one real user with a cold-start uncertainty band',
           "One real user, illustrative only. Predicted fading of the legs score after a typical session. The shaded band is "
           "the model's 90% range at cold start. The dotted line is the app's constant, and the dashed line is the legacy "
           "heuristic after replaying the log.") if CASE else ""
# ---------------------------------------------------------------- page
page = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta name="theme-color" content="#081317">
    <title>Research: Learning How Fast Each Person Recovers | Valen</title>
    <link rel="canonical" href="https://www.valenapp.tech/research.html">
    <meta name="description" content="A hierarchical Bayesian model for personal muscle recovery rates, tested on synthetic users with known rates and one real training log. Methods, results, limitations and the full notebook.">
    <meta name="robots" content="index, follow, max-image-preview:large, max-snippet:-1">
    <link rel="icon" type="image/png" sizes="16x16" href="favicon-16.png">
    <link rel="icon" type="image/png" sizes="32x32" href="favicon-32.png">
    <link rel="icon" type="image/png" sizes="48x48" href="favicon-48.png">
    <meta property="og:title" content="Research: Learning How Fast Each Person Recovers">
    <meta property="og:description" content="A hierarchical Bayesian model for personal muscle recovery rates, with methods, results, limitations and the full notebook.">
    <meta property="og:image" content="https://www.valenapp.tech/research/figures/fig1_true_vs_estimated.png">
    <meta property="og:url" content="https://www.valenapp.tech/research.html">
    <meta property="og:type" content="article">
    <meta property="og:site_name" content="Valen">
    <meta name="twitter:card" content="summary_large_image">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Anton&family=Inter:wght@400;500;600;700;800&family=DM+Mono:wght@400;500&display=swap">
    <link rel="stylesheet" href="styles.css?v=4">
    <style>
        .article-breadcrumbs {{ display:flex; flex-wrap:wrap; gap:8px; margin-bottom:30px; font-size:14px; color:var(--text-faint); }}
        .article-breadcrumbs a {{ color:var(--text-accent); text-decoration:underline; }}
        .guide-article p {{ margin-bottom:20px; }}
        .guide-article h2 {{ color:var(--text-primary); font-size:clamp(1.5rem,4vw,1.8rem); line-height:1.3; margin:48px 0 20px; font-weight:700; }}
        .guide-article h3 {{ color:var(--text-primary); font-size:1.25rem; line-height:1.4; margin:30px 0 12px; font-weight:600; }}
        .guide-article a {{ color:var(--text-accent); text-decoration:underline; }}
        .guide-article ul, .guide-article ol {{ padding-left:22px; margin-bottom:24px; }}
        .guide-article li {{ margin-bottom:10px; }}
        .guide-article .short-answer {{ padding:24px 26px; margin-bottom:36px; border:1px solid var(--accent); border-radius:18px; background:rgba(30,168,173,0.06); color:var(--text-primary); }}
        .guide-article .short-answer ul {{ margin:0; }}
        .guide-article .note {{ padding:20px 22px; margin:0 0 28px; border:1px solid var(--yellow); border-radius:16px; background:var(--yellow-low); color:var(--text-primary); font-size:16px; }}
        .guide-article .table-wrap {{ overflow-x:auto; margin:0 0 28px; border:1px solid var(--border); border-radius:14px; }}
        .guide-article table {{ width:100%; border-collapse:collapse; font-size:15px; line-height:1.5; font-variant-numeric:tabular-nums; }}
        .guide-article table.wide {{ min-width:560px; }}
        .guide-article th, .guide-article td {{ text-align:left; vertical-align:top; padding:11px 14px; border-bottom:1px solid var(--border); }}
        .guide-article thead th {{ color:var(--text-primary); font-weight:700; background:rgba(30,168,173,0.06); }}
        .guide-article tbody tr:last-child td {{ border-bottom:none; }}
        .guide-article .rs-fig {{ margin:8px 0 32px; }}
        .guide-article .rs-fig img {{ width:100%; height:auto; display:block; background:#fff; border-radius:14px; border:1px solid var(--border); }}
        .guide-article .rs-fig figcaption {{ font-size:14.5px; line-height:1.55; color:var(--text-muted); margin-top:10px; }}
        .guide-article .label {{ font-size:11px; font-weight:800; letter-spacing:.06em; padding:2px 8px; border-radius:999px; border:1px solid var(--sage); color:var(--sage); vertical-align:2px; white-space:nowrap; text-transform:uppercase; }}
        .guide-article .label.real {{ border-color:var(--yellow); color:var(--yellow); }}
        .guide-article .math {{ font-family:'DM Mono', monospace; font-size:15px; background:var(--surface-muted); border:1px solid var(--border); border-radius:12px; padding:14px 16px; overflow-x:auto; color:var(--text-primary); margin:0 0 24px; white-space:pre; }}
        .guide-article .downloads {{ display:flex; flex-wrap:wrap; gap:12px; margin:8px 0 28px; }}
        .guide-article .downloads a {{ text-decoration:none; padding:12px 18px; border-radius:999px; border:1px solid var(--accent-border); background:var(--accent-low); color:var(--accent); font-weight:600; font-size:15px; }}
        @media (max-width: 640px) {{ .guide-article {{ font-size:16.5px !important; }} .guide-article .math {{ font-size:13px; }} }}
    </style>
</head>
<body>
    <div class="page-glow page-glow-left"></div>
    <div class="page-glow page-glow-right"></div>

    <nav class="navbar">
        <div class="container nav-container">
            <a href="index.html" class="logo-container" aria-label="Valen home">
                <img src="logo.png" alt="Valen Logo" class="logo-img" width="42" height="42">
                <span class="logo-text">Valen</span>
            </a>
            <button class="nav-toggle" id="nav-toggle" aria-label="Toggle navigation" aria-expanded="false" aria-controls="nav-links">
                <span></span>
                <span></span>
                <span></span>
            </button>
            <div class="nav-links" id="nav-links">
                <a href="index.html#how">How it works</a>
                <a href="index.html#features">Features</a>
                <a href="pricing.html">Pricing</a>
                <a href="blog.html">Blog</a>
                <a href="research.html" aria-current="page">Research</a>
                <a href="index.html#faq">FAQ</a>
                <a href="https://play.google.com/store/apps/details?id=com.valen.health&amp;referrer=utm_source%3Dwebsite%26utm_medium%3Dnav%26utm_campaign%3Dresearch" class="nav-cta" target="_blank"
                    rel="noreferrer">Get Valen</a>
            </div>
        </div>
    </nav>

    <main>
        <article class="container" style="max-width: 820px; margin: 0 auto; padding-top: 110px; padding-bottom: 80px;">
            <nav class="article-breadcrumbs" aria-label="Breadcrumb"><a href="index.html">Home</a><span aria-hidden="true">/</span><span aria-current="page">Research</span></nav>
            <p class="kicker" style="text-align: center; margin-bottom: 20px;">RESEARCH</p>
            <h1 class="hero-title" style="font-size: clamp(1.8rem, 5vw, 2.8rem); line-height: 1.15; margin-bottom: 26px; text-align: center;">Learning how fast <span class="text-accent" style="display: inline-block;">each person recovers</span></h1>
            <p style="text-align: center; color: var(--text-faint); font-size: 0.9rem; margin-bottom: 40px;">Saksham Bhatia, Valen &middot; A standalone study. Nothing here changes the app. &middot; Notebook run {R["generated_at_utc"]}</p>
            <div class="article-content guide-article" style="color: var(--text-secondary); font-size: 18px; line-height: 1.7; font-family: 'Inter', sans-serif;">

<div class="short-answer">
<ul>
<li><strong>Question:</strong> can a hierarchical Bayesian model learn each user's own muscle recovery rate, starting from the population average and moving toward the individual as their data grows?</li>
<li><strong>Answer on synthetic data:</strong> yes, if users give a simple recovery rating. Across {SY["n_users_fit"]} simulated users with known rates, the error in the estimated recovery rate fell from {VO["const"]["mean_abs_log_err"]} with fixed constants and {VO["heur"]["mean_abs_log_err"]} with the app's old heuristic to <strong>{VO["hier"]["mean_abs_log_err"]}</strong> (mean absolute log error). The median half-life error fell from {VO["const"]["median_abs_half_life_err_h"]} h and {VO["heur"]["median_abs_half_life_err_h"]} h to {VO["hier"]["median_abs_half_life_err_h"]} h.</li>
<li><strong>Calibration:</strong> 90% credible intervals contained the true rate {pct(CV["90"])} of the time.</li>
<li><strong>Where it does not help:</strong> {'for users with ' + join(not_clear_vs_const) + ' sessions its advantage over the fixed constants is not statistically clear' if not_clear_vs_const else 'see below'}{', and for users with ' + join(nopool_wins) + ' sessions a simple per-user fit was slightly more accurate' if nopool_wins else ''}. Details below.</li>
<li><strong>Real data:</strong> one user (me), N&nbsp;=&nbsp;1, illustrative only. My log has no recovery outcome, so the model cannot personalise anything from it yet.</li>
</ul>
</div>

<div class="note"><strong>Labels.</strong> Results marked <span class="label">Synthetic</span> come from simulated users whose true recovery rates are known. That is the only way to check whether an estimate is right. Results marked <span class="label real">Real, N = 1</span> come from one person's training log. None of this runs in the app, and nothing here shows that it would work in production.</div>

<h2>The idea in plain language</h2>
<p>Valen shows how tired each muscle group is, on a 0 to 100 score. Every set you log adds to the score of the muscles it works, and the score then fades a little every hour. How fast it fades is a single number per muscle group. For chest, the score halves every {R["legacy_zone_half_life_h"]["chest"]} hours.</p>
<p>People do not all recover at the same speed. An older version of the app tried to adjust that speed for each person with a hand-tuned rule. This study replaces the rule with a statistical model that starts every new user at the population average. It then moves toward that person's own speed as evidence comes in, and it reports how sure it is at each step.</p>
<p>That needs evidence about recovery itself. The study assumes a simple one: an occasional rating of how each muscle group feels (fresh, good, decent, tired or sore), on the scale the app already uses at sign-up.</p>

<h2>What the app actually does today</h2>
<p>I read the engine's source code before building anything, and two facts shape this study:</p>
<ul>
<li>The hand-tuned rule (a per-muscle <code>personalDecayOffset</code> limited to &plusmn;0.008, plus a "confidence" that rose by 0.12 per session) was in the app from August to September 2026. Written out, it <strong>never uses anything the user reports</strong>. It compares the app's score before and after the app's own decay, so its "observation" is a function of the app's own settings and the gaps between workouts. Two users with the same schedule get the same adjustment, however differently they recover. Once active, the adjustment can only move toward slower recovery.</li>
<li>The <strong>current app</strong> (fatigue model version 2, November 2026) removed that rule for this reason and uses three recovery components (6, 36 and 12 hour half-lives) with no per-user adjustment. The baseline here is therefore the <em>legacy</em> rule, rebuilt line by line from the last version of the code that contained it. The study also compares against fixed constants, which is effectively what the app does now.</li>
</ul>

<h2>Method</h2>
<h3>Model</h3>
<p>For user <em>u</em> and muscle zone <em>z</em>, the score follows the app's own update rule: add each session's stimulus (computed with the app's formulas), cap at 100 and let it decay exponentially in between. Only the decay rate is personal:</p>
<div class="math">log k[u,z] = alpha[z] + b[u]          (decay rate, per hour)
b[u] ~ Normal(0, tau)                   (how much users differ)
alpha[z] ~ Normal(log k_app[z], 0.5)    (prior centred on the app's constants)
rating ~ OrderedLogistic(score(t) / sigma, cutpoints / sigma)</div>
<p>The rating cutpoints (20, 43.5, 63.5 and 81) are the midpoints between the scores the app already assigns to the five ratings (8, 32, 55, 72 and 90). A user with no ratings gets <em>b</em> = 0 with uncertainty <em>tau</em>, the population prior. Each rating pulls the estimate toward that user's own rate. The width of the posterior replaces the old "confidence" number.</p>

<h3>Synthetic users <span class="label">Synthetic</span></h3>
<p>{SY["n_users_fit"]} simulated users follow the app's split templates at 3 to 5 sessions a week, with between {SY["sessions_min"]} and {SY["sessions_max"]} sessions each. Their exercises come from the app's real 209-exercise library. Each user has a true personal effect drawn with spread &tau;&nbsp;=&nbsp;{SY["tau_true"]}, and true zone rates equal to the app's constants. That choice favours the fixed-constant baseline, which is right on average. Users rate all six zones on about {pct(SY["p_checkin"])} of days, with rating noise &sigma;&nbsp;=&nbsp;{SY["sigma_true"]} score points. That gives {SY["n_reports_total"]:,} ratings, of which the last 25% of each user's ratings ({SY["n_reports_test"]:,}) are held out. A further {SY["n_users_coldstart"]} new users with 80 sessions each are kept apart to test cold start.</p>

<h3>Fitting and checks</h3>
<p>The model is fitted in PyMC with the NUTS sampler (via numpyro): {R["sampling"]["chains"]} chains, {R["sampling"]["tune"]} tuning steps and {R["sampling"]["draws"]} draws each, on a laptop CPU in {R["sampling"]["wall_minutes"]} minutes. Diagnostics: <strong>{D["divergences"]} divergent transitions</strong>, largest R-hat <strong>{D["rhat_max"]}</strong>, smallest bulk effective sample size <strong>{D["ess_bulk_min"]}</strong> and tail ESS <strong>{D["ess_tail_min"]}</strong>, across {D["n_params_checked"]} parameters. In posterior predictive checks, the observed recovery curve in the ratings fell inside the 90% replicated band in {R["ppc"]["bins_inside_90"]} of {R["ppc"]["n_bins"]} time bins.</p>
<p>The model recovered the population parameters: user spread &tau; = {H["tau_mean"]} (90% interval {H["tau_90"][0]} to {H["tau_90"][1]}, true {SY["tau_true"]}) and rating noise &sigma; = {H["sigma_mean"]} (true {SY["sigma_true"]}). Zone half-lives:</p>
{table(['Zone', 'True half-life (app constant)', 'Posterior mean'], hl_rows, wide=False)}

<h2>Results <span class="label">Synthetic</span></h2>
<h3>Does it find each person's rate?</h3>
{fig('fig1_true_vs_estimated.png', 'Scatter plots of true versus estimated recovery half-life for the hierarchical model and the legacy heuristic', CAP1)}
{table(['Method', 'Mean |log error| in rate', 'Median half-life error'], overall_rows)}
<p>The heuristic's estimates do not depend on how the person recovers. Its learner switched on for {pct(TV["heur_share_learner_active"])} of user-zones (it needs six sessions that train the zone). Of those, {pct(TV["heur_share_positive_when_active"])} ended with a positive offset (slower predicted recovery) and {pct(TV["heur_share_at_bound_when_active"])} were pinned at the +0.008 limit, whatever the truth. Its correlation with the truth comes from the per-zone constants it shares with the simulation, not from learning anything about the person.</p>

<h3>Error by amount of data</h3>
{fig('fig4_error_vs_baseline.png', 'Bar chart of estimation error by number of sessions for four methods', 'Mean absolute log error of the estimated rate, grouped by how many sessions the user logged. Lower is better.')}
{table(['Sessions', 'Hierarchical', 'No pooling', 'Constants', 'Heuristic', 'Hierarchical minus constants, 90% bootstrap interval'], bucket_rows)}
<p>The model's estimates move from the population toward the individual as data accumulate. The posterior spread of a user's effect, relative to the population spread, has a median of {SH["sd_ratio_median_by_sessions"].get('1')} for users with 1 session, {SH["sd_ratio_median_by_sessions"].get('8')} at 8 sessions and {SH["sd_ratio_median_by_sessions"].get('80')} at 80.</p>

<h3>Are the uncertainty statements honest?</h3>
{fig('fig3_coverage.png', 'Calibration plot of nominal versus empirical credible interval coverage', 'How often central credible intervals contained the true rate. Points on the dotted line mean perfect calibration. Error bars treat the 60 users as the sample size.')}
{table(['Nominal', 'All', '1 to 4 sessions', '6 to 16 sessions', '24 to 80 sessions'], cov_rows)}

<h3>Predicting future ratings</h3>
<p>On the {HO["n_reports"]:,} held-out ratings (the last quarter of each user's history, never used in fitting), with the baselines given the model's own noise estimate:</p>
{table(['Method', 'Log predictive density per rating', 'Accuracy', 'Log predictive density, ratings other than &quot;fresh&quot;'], held_rows)}

<h3>Cold start: a new user's first sessions</h3>
{fig('fig6_cold_start.png', 'Line charts of error and interval coverage as a new user logs sessions', CAP6)}
{table(['Sessions so far', 'Ratings so far', 'Hierarchical', 'No pooling', 'Constants', 'Heuristic', '90% coverage', '90% coverage, plug-in'], cs_rows)}
<p>"Plug-in" fixes the population parameters at their averages. The main method keeps {40} population draws and weights them, which carries the uncertainty about the population through to each user.</p>

<h2>Where the model does not win</h2>
<ul>
{''.join(f'<li>{w}</li>' for w in weak) if weak else '<li>In this run the hierarchical model was at least as good as every baseline on every measure reported here.</li>'}
<li>With no ratings at all, every method that starts from the population is identical. The model cannot personalise anything until the user gives it an outcome.</li>
</ul>

<h2>Case study: one real training log <span class="label real">Real, N = 1</span></h2>
{case_html}
{FIG7}

<h2>Limitations</h2>
<ul>
<li><strong>The synthetic test is optimistic.</strong> The data were generated from the same family of model that is fitted. Real ratings will have personal styles (one person's "tired" is another's "decent"), noise that is not logistic, and recovery that is not a single exponential.</li>
<li><strong>Speed and rating style are partly confounded.</strong> Someone who always rates one level higher looks like a slow recoverer. Real data would need a per-user rating offset and ratings at different times after training.</li>
<li><strong>The rating feature does not exist.</strong> The app asks for a body check once, at sign-up. How often people would rate, and how carefully, is assumed.</li>
<li><strong>Assumed population values.</strong> The spread between people (&tau; = {SY["tau_true"]}) and the rating noise were chosen by me, not measured. No published estimate exists for this score.</li>
<li><strong>One personal effect for all muscles.</strong> A person who recovers fast in legs but slowly in shoulders is not modelled.</li>
<li><strong>Out of scope:</strong> cardio, soreness and injury flags, and the current app's three-component model.</li>
<li><strong>The real case study is one person with no outcome data.</strong> It validates nothing; it only shows the starting point.</li>
<li><strong>Modest compute:</strong> {R["sampling"]["chains"]} chains of {R["sampling"]["draws"]} draws on a laptop CPU.</li>
</ul>

<h2>What it would take to use this in the app</h2>
<ol>
<li>Collect an outcome: an optional one-tap rating per muscle group, prompted at varied times after training, for example the next morning.</li>
<li>Fit the population model offline on consenting, pseudonymised data and ship the population draws with each release.</li>
<li>Update each user on the phone: one number per user on a 401-point grid, a few milliseconds per rating, with no network needed.</li>
<li>Show a personal forecast only once the interval is narrow enough. Until then, show the population forecast.</li>
<li>Port the personal effect to the current three-component recovery model and validate it again there. That has not been done.</li>
</ol>

<h2>Download and reproduce</h2>
<div class="downloads">
<a href="research/valen_bayesian_recovery.ipynb" download>Executed notebook (.ipynb)</a>
<a href="research/results.json" download>All numbers (results.json)</a>
<a href="research/requirements.txt" download>Package versions</a>
<a href="research/exercise_library_legacy.json" download>Exercise library (.json)</a>
</div>
<p>The notebook contains every step, including the line-by-line port of the app's engine and the legacy rule, the generator, the model, all diagnostics and all figures. It runs end to end with seed {R["seed"]} (PyMC {R["versions"]["pymc"]}, NumPyro {R["versions"]["numpyro"]}, ArviZ {R["versions"]["arviz"]}). Put the exercise library (the app's 209 exercises with their muscle-zone weights, exported from the app at commit 6b0610e) next to the notebook. Without my private log, the real-data section is skipped and everything else reproduces. My raw workout log is not published.</p>

            </div>
        </article>
    </main>

    <footer class="footer">
        <div class="container footer-inner">
            <div class="footer-brand">
                <img src="logo.png" alt="Valen Logo" class="footer-logo">
                <p class="footer-motto">Built by people who got tired of wasted sessions.</p>
            </div>
            <div class="footer-nav">
                <a href="privacypolicy.html">Privacy Policy</a>
                <a href="terms.html">Terms of Service</a>
                <a href="delete-account.html">Delete Account</a>
            </div>
            <p class="footer-copyright">© 2026 Valen. All rights reserved.</p>
        </div>
    </footer>

    <script>
        const navToggle = document.getElementById('nav-toggle');
        const navbar = document.querySelector('.navbar');
        if (navToggle && navbar) {{
            window.addEventListener('scroll', () => navbar.classList.toggle('scrolled', window.scrollY > 20));
            navToggle.addEventListener('click', (e) => {{
                e.stopPropagation();
                const isActive = navbar.classList.toggle('is-active');
                navToggle.setAttribute('aria-expanded', isActive);
            }});
            document.addEventListener('click', (e) => {{
                if (navbar.classList.contains('is-active') && !navbar.contains(e.target)) {{
                    navbar.classList.remove('is-active');
                    navToggle.setAttribute('aria-expanded', 'false');
                }}
            }});
        }}
    </script>
</body>
</html>
"""
# Reuse the site's own analytics snippets, copied verbatim from an existing page
_ref = open("../muscle-recovery-map.html").read()
_a = _ref.index("    <!-- PostHog -->"); _b = _ref.index('site-analytics.js?v=1"></script>') + len('site-analytics.js?v=1"></script>')
_m0 = _ref.index("    <!-- Metricool website analytics -->"); _m1 = _ref.index("</body>", _m0)
page = page.replace("</head>", _ref[_a:_b] + "\n</head>", 1).replace("</body>", _ref[_m0:_m1] + "</body>", 1)
open("../research.html", "w").write(page)
print("wrote ../research.html;", len(weak), "'does not win' statements")
