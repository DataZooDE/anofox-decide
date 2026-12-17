#!/usr/bin/env python3
"""Run the labelled ticket evaluation through anofox_decide and report metrics.

For every model one DuckDB session scores all tickets with ONE query over decide_answers
(two questions per ticket, one provider request per distinct ticket for hosted models; the requests
run concurrently, see --concurrency):
  refund   binary  "A refund is requested."
  routing  choice  billing | orders | account | other
Results are written to <out>/results_<model>.csv; metrics to <out>/report.md/json.

Models (all optional, pick with --models):
  d1.2, d1.2-ultra, d1, jev,
  clef-2, clef, clef-flash, clef-omni, hosted APIs (LIQUID_API_KEY / TYPESAFE_API_KEY / CLOUDFLARE_API_TOKEN + CLOUDFLARE_ACCOUNT_ID /
  luna, gemini                 OPENAI_API_KEY / GEMINI_API_KEY;
                               ticket text leaves the machine)
  laya-ml, laya-td, julia      local ONNX graphs (env: LAYA_ML_DIR/LAYA_ML_ONNX, LAYA_TD_DIR/LAYA_TD_ONNX,
                               JULIA_WEIGHTS_DIR/JULIA_ONNX)
  laya-multilingual, laya-typed-decisions, julia-1, julia-1.5,
  julia-2                                                     the same models, and Julia-1.5, as catalog downloads (decide_download; ~2 GB, needs network
                               once). GPU backends serve only these: a model registered with its own .onnx graph
                               (laya-ml, laya-td, julia above) always runs on the CPU
  kev                          a running Kev server (--kev-url, default http://127.0.0.1:8009)
  strands                      a running `strands-decider serve` (--strands-url, default http://127.0.0.1:8000)

--concurrency N sets anofox_decide_max_concurrency (0 = automatic: 8 for hosted providers, 1 for local).
--device auto|cpu|cuda|rocm|mlx sets anofox_decide_device for the run and checks decide_models().device afterwards.
A model that was not served on the requested device (a GPU request that fell to the CPU, a CPU request served
elsewhere, a model that has no device because it is hosted) is REFUSED: its results are deleted, no report is
written and the exit status is 2, so a CPU number can never be filed as a GPU number. `auto` accepts whatever
served. With --device the serving device and the wall time are recorded in report.md and report.json. Without it
nothing changes.

Needs a built extension (default build/release). Telemetry is always disabled here.
"""
import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = json.dumps([
    {"id": "refund", "kind": "binary", "instruction": "A refund is requested."},
    {"id": "routing", "kind": "choice", "instruction": "Which team should handle this request?",
     "options": ["billing", "orders", "account", "other"]},
])
CLASSES = ["billing", "orders", "account", "other"]


def esc(s):
    return s.replace("'", "''")


DEVICES = ["auto", "cpu", "cuda", "rocm", "mlx"]


def device_refusal(requested, serving):
    """Why a model scored on `serving` (decide_models().device: "cpu", "cuda:0", ..., or ""/None) may not be
    reported for a run that asked for `requested`; None when it may. `requested` None or "auto" accepts any."""
    if requested in (None, "auto"):
        return None
    if not serving:
        return (f"requested device '{requested}' but decide_models().device is empty: the model is not a local "
                f"model that a device serves (hosted and server models have none)")
    kind = serving.split(":")[0]
    if requested == "cpu":
        return None if kind == "cpu" else f"requested 'cpu' but the model was served on '{serving}'"
    if kind == "cpu":
        return (f"requested '{requested}' but the model fell back to the CPU "
                f"(CALL decide_accelerate(); and check decide_backends())")
    if kind != requested:
        return f"requested '{requested}' but the model was served on '{serving}'"
    return None


def models(env, kev_url, strands_url):
    """name -> (display, registration SQL, model id, needs-key env var or None)."""
    def need(*names):
        missing = [n for n in names if not env.get(n)]
        return missing

    return {
        "d1": ("Liquid D1 (deprecated id d1)", "SELECT decide_register_model('d1', 'liquid');", "d1", ["LIQUID_API_KEY"]),
        "d1.2": ("Liquid D1.2", "SELECT decide_register_model('d1.2', 'liquid');", "d1.2", ["LIQUID_API_KEY"]),
        "d1.2-ultra": ("Liquid D1.2 Ultra", "SELECT decide_register_model('d1.2-ultra', 'liquid');", "d1.2-ultra",
                       ["LIQUID_API_KEY"]),
        "d1.3": ("Liquid D1.3", "SELECT decide_register_model('d1.3', 'liquid');", "d1.3", ["LIQUID_API_KEY"]),
        "d1.3-ultra": ("Liquid D1.3 Ultra", "SELECT decide_register_model('d1.3-ultra', 'liquid');", "d1.3-ultra",
                       ["LIQUID_API_KEY"]),
        "luna": ("OpenAI gpt-6-luna", "SELECT decide_register_model('gpt-6-luna', 'openai');", "gpt-6-luna",
                 ["OPENAI_API_KEY"]),
        "gemini": ("Gemini gemini-decision-1", "SELECT decide_register_model('gemini-decision-1', 'gemini');",
                   "gemini-decision-1", ["GEMINI_API_KEY"]),
        "gemini-2": ("Gemini gemini-decision-2", "SELECT decide_register_model('gemini-decision-2', 'gemini');",
                     "gemini-decision-2", ["GEMINI_API_KEY"]),
        "clef-2": ("Cloudflare Clef 2", "SELECT decide_register_model('clef-2', 'cloudflare');", "clef-2",
                   ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"]),
        "clef": ("Cloudflare Clef", "SELECT decide_register_model('clef', 'cloudflare');", "clef",
                 ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"]),
        "clef-flash": ("Cloudflare Clef-flash", "SELECT decide_register_model('clef-flash', 'cloudflare');", "clef-flash",
                       ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"]),
        "clef-omni": ("Cloudflare Clef-omni", "SELECT decide_register_model('clef-omni', 'cloudflare');", "clef-omni",
                      ["CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID"]),
        "jev": ("TypeSafe Jev", "SELECT decide_register_model('jev-latest', 'typesafe');", "jev-latest",
                ["TYPESAFE_API_KEY"]),
        "or-pplx": ("OpenRouter Perplexity Decider v1.3 (free)",
                    "SELECT decide_register_model('or-pplx', 'openrouter', MAP {'model': 'perplexity/pplx-decider-v1.3:free'});",
                    "or-pplx", ["OPENROUTER_API_KEY"]),
        "or-guardian": ("OpenRouter Perplexity Guardian 1 Decider",
                        "SELECT decide_register_model('or-guardian', 'openrouter', MAP {'model': 'perplexity/guardian-1-decider'});",
                        "or-guardian", ["OPENROUTER_API_KEY"]),
        "nemotron": ("NVIDIA Nemotron 3.5 Decision 8B (OpenRouter)",
                     "SELECT decide_register_model('nemotron', 'openrouter', MAP {'model': 'nvidia/nemotron-3.5-decision-8b'});",
                     "nemotron", ["OPENROUTER_API_KEY"]),
        "or-gemini-2": ("Google gemini-decision-2 (OpenRouter)",
                        "SELECT decide_register_model('or-gemini-2', 'openrouter', MAP {'model': 'google/gemini-decision-2'});",
                        "or-gemini-2", ["OPENROUTER_API_KEY"]),
        "laya-ml": ("Laya multilingual",
                    f"SELECT decide_register_model('laya-ml','local','{esc(env.get('LAYA_ML_ONNX',''))}',"
                    f"'{esc(env.get('LAYA_ML_DIR',''))}/tokenizer/tokenizer.json','laya');", "laya-ml",
                    ["LAYA_ML_ONNX", "LAYA_ML_DIR"]),
        "laya-td": ("Laya typed-decisions",
                    f"SELECT decide_register_model('laya-td','local','{esc(env.get('LAYA_TD_ONNX',''))}',"
                    f"'{esc(env.get('LAYA_TD_DIR',''))}/tokenizer/tokenizer.json','laya');", "laya-td",
                    ["LAYA_TD_ONNX", "LAYA_TD_DIR"]),
        "julia": ("Julia-1",
                  f"SELECT decide_register_model('julia','local','{esc(env.get('JULIA_ONNX',''))}',"
                  f"'{esc(env.get('JULIA_WEIGHTS_DIR',''))}/tokenizer/tokenizer.json');", "julia",
                  ["JULIA_ONNX", "JULIA_WEIGHTS_DIR"]),
        "laya-multilingual": ("Laya multilingual (catalog)", "CALL decide_download('laya-multilingual');",
                              "laya-multilingual", []),
        "laya-typed-decisions": ("Laya typed-decisions (catalog)", "CALL decide_download('laya-typed-decisions');",
                                 "laya-typed-decisions", []),
        "julia-1.5": ("Julia-1.5 (catalog)", "CALL decide_download('julia-1.5');", "julia-1.5", []),
        "julia-2": ("Julia-2 (catalog)", "CALL decide_download('julia-2');", "julia-2", []),
        "julia-1": ("Julia-1 (catalog)", "CALL decide_download('julia-1');", "julia-1", []),
        "kev": ("Kev-0.8B (server)",
                "CREATE SECRET (TYPE anofox_decide, API_KEY 'local', SCOPE '127.0.0.1');"
                f"SELECT decide_register_model('kev-latest','systemone',MAP {{'endpoint':'{kev_url}'}});",
                "kev-latest", []),
        "strands": ("strands-decider 2B (server)",
                    f"SELECT decide_register_model('strands-decider','strands',MAP {{'endpoint':'{strands_url}'}});",
                    "strands-decider", []),
    }


# the engine that SERVED (a GPU plugin session says plugin:<backend>; a remote model has no local session: none); a released build
# without the diagnostic function is run with --no-engine-probe (its engine is then recorded as '?')
ENGINE_PROBE = ("SELECT '@@engine ' || (SELECT coalesce(string_agg(DISTINCT engine, ',' ORDER BY engine), 'none') "
                "FROM __anofox_decide_local_sessions());")


def run_model(name, spec, tickets, out, duckdb, ext, env, concurrency=None, batch_tokens=None, device=None, engine_probe=True):
    """Score one model. Returns (seconds, serving device) or None on a failure or skip. With `device` set, raises
    DeviceRefused when the model was not served on it (its results file is removed first)."""
    display, register, model_id, keys = spec
    missing = [k for k in keys if not env.get(k)]
    if missing:
        print(f"SKIP {name}: missing {', '.join(missing)}", file=sys.stderr)
        return None
    res = out / f"results_{name}.csv"
    setting = f"SET anofox_decide_max_concurrency = {int(concurrency)};\n" if concurrency is not None else ""
    if batch_tokens is not None:
        setting += f"SET anofox_decide_batch_tokens = {int(batch_tokens)};\n"
    serving_csv = out / f"serving_{name}.csv"
    serving_sql = ""
    if device is not None:
        setting += f"SET anofox_decide_device = '{device}';\n"
        serving_csv.unlink(missing_ok=True)
        res.unlink(missing_ok=True)  # never leave a previous run's numbers to be reported for this one
        serving_sql = (f"COPY (SELECT device FROM decide_models() WHERE model = '{esc(model_id)}') "
                       f"TO '{esc(str(serving_csv))}' (HEADER);")
    sql = f"""
LOAD '{esc(str(ext))}';
SET anofox_decide_allow_remote = true;
{setting}{register}
CREATE TABLE t AS SELECT * FROM read_csv('{esc(str(tickets))}', all_varchar=true);
COPY (
  SELECT id::INTEGER AS id, question_id AS qid, probability, choice
  FROM (SELECT id, unnest(decide_answers(text, '{esc(QUESTIONS)}', model := '{model_id}'), recursive := true) FROM t)
  ORDER BY 1, 2
) TO '{esc(str(res))}' (HEADER);
{serving_sql}
{ENGINE_PROBE if engine_probe else ""}
"""
    e = dict(env, DATAZOO_DISABLE_TELEMETRY="1")
    t0 = time.time()
    # A one-child wrapper: its RUSAGE_CHILDREN is exactly this DuckDB run's (peak RSS, CPU time).
    wrapper = ("import resource, subprocess, sys\n"
               "r = subprocess.run(sys.argv[1:])\n"
               "u = resource.getrusage(resource.RUSAGE_CHILDREN)\n"
               "print(f'@@usage {u.ru_maxrss} {u.ru_utime + u.ru_stime}', file=sys.stderr)\n"
               "sys.exit(r.returncode)\n")
    p = subprocess.run([sys.executable, "-I", "-c", wrapper, str(duckdb), "-unsigned", "-c", sql],
                       capture_output=True, text=True, env=e)
    dt = time.time() - t0
    usage = [l.split() for l in p.stderr.splitlines() if l.startswith("@@usage ")]
    # A released build without the engine diagnostic fails only at that last query, after scoring: the run counts (engine '?').
    probe_missing = engine_probe and "__anofox_decide_local_sessions does not exist" in p.stderr
    if (p.returncode != 0 and not probe_missing) or not res.exists():
        err = "\n".join(l for l in p.stderr.splitlines() if "Schema error" not in l and not l.startswith("@@usage") and l.strip())[:600]
        if device not in (None, "auto") and "anofox_decide_device" in err:
            # An explicit device that cannot serve the model is a hard error of the extension, never a CPU run.
            raise DeviceRefused(f"REFUSED {name}: the extension would not serve it on '{device}': {err}")
        print(f"FAIL {name}: {err}", file=sys.stderr)
        return None
    serving = ""
    if device is not None:
        rows = list(csv.DictReader(open(serving_csv))) if serving_csv.exists() else []
        serving = (rows[0]["device"] if rows else "") or ""
        why = device_refusal(device, serving)
        if why:
            res.unlink(missing_ok=True)
            raise DeviceRefused(f"REFUSED {name}: {why}")
    # ru_maxrss is KiB on Linux, bytes on macOS
    rss_gb = int(usage[-1][1]) / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2) if usage else None
    cpu_s = float(usage[-1][2]) if usage else None
    found = re.search(r"@@engine ([\w:,]+)", p.stdout)
    RESOURCES[name] = {"wall_s": dt, "cpu_s": cpu_s, "peak_rss_gb": rss_gb, "local_engine": found.group(1) if found else "?"}
    print(f"ok   {name}: {dt:.0f}s" + (f" on {serving or 'n/a'}" if device is not None else "") +
          f", engine {RESOURCES[name]['local_engine']}" + (f", peak RSS {rss_gb:.2f} GB, CPU {cpu_s:.0f}s" if usage else ""),
          file=sys.stderr)
    return dt, serving


# per model: wall and CPU seconds, peak RSS and the local engine of its last run (report.json "resources")
RESOURCES = {}


class DeviceRefused(Exception):
    pass


# --- metrics ---------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def ece(probs, labels, bins=10):
    n = len(probs)
    tot = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(probs) if (p > lo or b == 0) and p <= hi]
        if idx:
            conf = sum(probs[i] for i in idx) / len(idx)
            acc = sum(labels[i] for i in idx) / len(idx)
            tot += len(idx) / n * abs(conf - acc)
    return tot


def mcnemar_exact(a_correct, b_correct):
    """Two-sided exact McNemar p on paired correctness vectors."""
    b = sum(1 for x, y in zip(a_correct, b_correct) if x and not y)
    c = sum(1 for x, y in zip(a_correct, b_correct) if y and not x)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def analyse(tickets, out, names, displays):
    truth = {int(r["id"]): r for r in csv.DictReader(open(tickets, encoding="utf-8"))}
    ids = sorted(truth)
    report = {}
    for name in names:
        f = out / f"results_{name}.csv"
        if not f.exists():
            continue
        # A refusal (the model declined: NULL probability / choice) counts as a wrong answer, never as an
        # abstention that improves the score; refusals are reported separately.
        p, c, refused = {}, {}, {"refund": [], "routing": []}
        for r in csv.DictReader(open(f)):
            i = int(r["id"])
            if r["qid"] == "refund":
                if r["probability"] == "":
                    refused["refund"].append(i)
                    p[i] = 0.0 if truth[i]["refund"] == "true" else 1.0
                else:
                    p[i] = float(r["probability"])
            else:
                if r["choice"] == "":
                    refused["routing"].append(i)
                c[i] = r["choice"]
        if set(p) != set(ids) or set(c) != set(ids):
            print(f"WARN {name}: incomplete results ({len(p)}/{len(c)} of {len(ids)})", file=sys.stderr)
            continue
        y = [truth[i]["refund"] == "true" for i in ids]
        probs = [p[i] for i in ids]
        pred = [x >= 0.5 for x in probs]
        ok_ref = [a == b for a, b in zip(pred, y)]
        tp = sum(1 for a, b in zip(pred, y) if a and b)
        fp = sum(1 for a, b in zip(pred, y) if a and not b)
        pos, neg = sum(y), len(y) - sum(y)
        recall = tp / pos if pos else float("nan")
        spec = (neg - fp) / neg if neg else float("nan")
        route_true = [truth[i]["routing"] for i in ids]
        ok_route = [c[i] == truth[i]["routing"] for i in ids]
        recalls = {}
        for cl in CLASSES:
            idx = [j for j, t in enumerate(route_true) if t == cl]
            recalls[cl] = sum(ok_route[j] for j in idx) / len(idx) if idx else float("nan")
        report[name] = {
            "display": displays[name], "n": len(ids),
            "refund_acc": sum(ok_ref) / len(ids), "refund_ci": wilson(sum(ok_ref), len(ids)),
            "refund_bal_acc": (recall + spec) / 2, "refund_recall": recall, "refund_specificity": spec,
            "refund_auroc": auroc(probs, y),
            "refund_brier": sum((a - (1 if b else 0)) ** 2 for a, b in zip(probs, y)) / len(ids),
            "refund_ece": ece(probs, [1 if b else 0 for b in y]),
            "routing_acc": sum(ok_route) / len(ids), "routing_ci": wilson(sum(ok_route), len(ids)),
            "routing_macro": sum(recalls.values()) / len(recalls), "routing_recalls": recalls,
            "refusals": {k: sorted(v) for k, v in refused.items()},
            "_ok_ref": ok_ref, "_ok_route": ok_route,
        }
    return report, truth


def render(report, truth, times, serving=None):
    ids = sorted(truth)
    pos = sum(1 for i in ids if truth[i]["refund"] == "true")
    routing = {cl: sum(1 for i in ids if truth[i]["routing"] == cl) for cl in CLASSES}
    maj = max(routing.values()) / len(ids)
    L = [f"# Evaluation report ({len(ids)} Bitext tickets)", "",
         f"Refund: {pos} positive / {len(ids) - pos} negative (always-no baseline {100 * (len(ids) - pos) / len(ids):.0f}%). "
         f"Routing mix: " + ", ".join(f"{k} {v}" for k, v in routing.items()) +
         f" (always-{max(routing, key=routing.get)} baseline {100 * maj:.0f}%).", "",
         "## Refund (yes/no, threshold 0.5)", "",
         "| Model | Accuracy [95% CI] | Balanced acc | Recall | Specificity | AUROC | Brier | ECE |",
         "|---|---|---|---|---|---|---|---|"]
    order = sorted(report, key=lambda k: -report[k]["refund_bal_acc"])
    for k in order:
        r = report[k]
        L.append(f"| {r['display']} | {100 * r['refund_acc']:.1f}% [{100 * r['refund_ci'][0]:.0f}-{100 * r['refund_ci'][1]:.0f}] "
                 f"| {100 * r['refund_bal_acc']:.1f}% | {100 * r['refund_recall']:.0f}% | {100 * r['refund_specificity']:.0f}% "
                 f"| {r['refund_auroc']:.3f} | {r['refund_brier']:.3f} | {r['refund_ece']:.3f} |")
    L += ["", "## Routing (billing / orders / account / other)", "",
          "| Model | Accuracy [95% CI] | Macro recall | " + " | ".join(f"{c} recall" for c in CLASSES) + " |",
          "|---|---|---|" + "---|" * len(CLASSES)]
    for k in sorted(report, key=lambda k: -report[k]["routing_macro"]):
        r = report[k]
        L.append(f"| {r['display']} | {100 * r['routing_acc']:.1f}% [{100 * r['routing_ci'][0]:.0f}-{100 * r['routing_ci'][1]:.0f}] "
                 f"| {100 * r['routing_macro']:.1f}% | " + " | ".join(f"{100 * r['routing_recalls'][c]:.0f}%" for c in CLASSES) + " |")
    if len(report) > 1:
        best_ref = order[0]
        best_route = max(report, key=lambda k: report[k]["routing_macro"])
        L += ["", f"## Significance (exact McNemar, paired on the same tickets)", "",
              f"Refund vs {report[best_ref]['display']}, routing vs {report[best_route]['display']}; p < 0.05 means the "
              "difference is unlikely to be chance on this sample.", "",
              "| Model | Refund p | Routing p |", "|---|---|---|"]
        for k in order:
            if k == best_ref and k == best_route:
                continue
            pr = "best" if k == best_ref else f"{mcnemar_exact(report[best_ref]['_ok_ref'], report[k]['_ok_ref']):.3f}"
            pt = "best" if k == best_route else f"{mcnemar_exact(report[best_route]['_ok_route'], report[k]['_ok_route']):.3f}"
            L.append(f"| {report[k]['display']} | {pr} | {pt} |")
    refusing = [k for k in order if any(report[k]["refusals"].values())]
    if refusing:
        L += ["", "## Refusals", "",
              "A refused answer is scored as wrong (a refund refusal as the confident wrong answer).", "",
              "| Model | Refund refusals | Routing refusals | Ticket ids |", "|---|---|---|---|"]
        for k in refusing:
            rf = report[k]["refusals"]
            L.append(f"| {report[k]['display']} | {len(rf['refund'])} | {len(rf['routing'])} | "
                     f"{', '.join(str(i) for i in sorted(set(rf['refund'] + rf['routing'])))} |")
    if times and serving:
        L += ["", "## Wall time for the whole sample, and the device that served it", "",
              "Wall time includes session start and model load.", "", "| Model | Device | Seconds |", "|---|---|---|"]
        L += [f"| {report[k]['display']} | {serving.get(k) or 'n/a'} | {times[k]:.0f} |" for k in order if k in times]
    elif times:
        L += ["", "## Wall time for the whole sample", "", "| Model | Seconds |", "|---|---|"]
        L += [f"| {report[k]['display']} | {times[k]:.0f} |" for k in order if k in times]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickets", required=True, help="tickets.csv from make_sample.py")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--models", default="d1.2,jev,clef,clef-flash,laya-ml,laya-td,julia,kev,strands")
    ap.add_argument("--duckdb", default=str(ROOT / "build/release/duckdb"))
    ap.add_argument("--extension", default=str(ROOT / "build/release/extension/anofox_decide/anofox_decide.duckdb_extension"))
    ap.add_argument("--kev-url", default="http://127.0.0.1:8009")
    ap.add_argument("--strands-url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, default=None,
                    help="anofox_decide_max_concurrency for hosted models (0 = automatic, the extension default)")
    ap.add_argument("--batch-tokens", type=int, default=None,
                    help="anofox_decide_batch_tokens for local models (0 = off, the extension default)")
    ap.add_argument("--no-engine-probe", action="store_true",
                    help="do not ask __anofox_decide_local_sessions() which engine served (a released build that lacks it: a baseline)")
    ap.add_argument("--device", choices=DEVICES, default=None,
                    help="anofox_decide_device for local models; the run is refused unless decide_models().device "
                         "agrees (auto accepts any); records the serving device and wall time")
    ap.add_argument("--analyse-only", action="store_true", help="skip scoring; reuse results_*.csv in --out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    specs = models(env, a.kev_url, a.strands_url)
    names = [m for m in a.models.split(",") if m]
    unknown = [m for m in names if m not in specs]
    if unknown:
        sys.exit(f"unknown model(s): {unknown}; choose from {sorted(specs)}")
    if a.device is not None and a.analyse_only:
        sys.exit("--device needs scoring: it cannot be checked on reused results (drop --analyse-only)")
    times, serving = {}, {}
    refused = []
    if not a.analyse_only:
        for n in names:
            try:
                r = run_model(n, specs[n], a.tickets, out, a.duckdb, a.extension, env, a.concurrency,
                              a.batch_tokens, a.device, engine_probe=not a.no_engine_probe)
            except DeviceRefused as e:
                print(str(e), file=sys.stderr)
                refused.append(n)
                continue
            if r is not None:
                times[n], serving[n] = r
    if refused:
        print(f"no report written: {', '.join(refused)} not served on --device {a.device}", file=sys.stderr)
        sys.exit(2)
    report, truth = analyse(a.tickets, out, names, {k: v[0] for k, v in specs.items()})
    if not report:
        sys.exit("no model produced complete results")
    md = render(report, truth, times, serving if a.device is not None else None)
    (out / "report.md").write_text(md)
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in report.items()}
    if a.device is not None:
        for k, v in clean.items():
            v["requested_device"] = a.device
            v["serving_device"] = serving.get(k, "")
            v["wall_seconds"] = times.get(k)
    for k, t in RESOURCES.items():
        if k in clean:
            clean[k]["resources"] = t
    (out / "report.json").write_text(json.dumps(clean, indent=2))
    print(md)


if __name__ == "__main__":
    main()
