"""Turns results/*.json and results/metrics/*.csv into LaTeX macros and tables for report/main.tex.
Every number in the report comes through here. A key that is missing prints ?? in the PDF.
Usage:  python scripts/make_report_numbers.py [results_dir] [out_dir]"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results")
OUT = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "report/generated")
OUT.mkdir(parents=True, exist_ok=True)
M = RES / "metrics"
PRIMARY = ["S1_gram", "S2_probe", "C1_content", "C2_edges", "H1_uniformity", "H2_hf"]
macros = {}


def key(*parts):
    return ".".join(str(p).replace("_", "-") for p in parts)


def put(k, v, fmt="{:.3f}"):
    if isinstance(v, float) and v != v:        # NaN: no value for this key (for example content of real images)
        return
    macros[k] = fmt.format(v) if not isinstance(v, str) else v


cfg = json.load(open(RES / "config.json"))
stats = json.load(open(RES / "data_stats.json"))
for k, v in stats.items():
    put(key("data", k), v, "{:,}")
for k in ("n_test", "n_val", "gan_steps", "sd_steps", "sd_seed_subset"):
    put(key("cfg", k), cfg[k], "{:,}")
put("cfg.gan.save-every", cfg["gan_save_every"], "{:,}")
pc = json.load(open(RES / "gan_param_counts.json"))
put("gan.params.generator.millions", pc["generator"] / 1e6, "{:.1f}")
put("gan.params.discriminator.millions", pc["discriminator"] / 1e6, "{:.1f}")
put("cfg.guidance", cfg["sd_guidance"], "{:g}")
put("cfg.strengths", ", ".join(f"{s:g}" for s in cfg["strengths"]), "{}")
put("cfg.gan.lambda.cycle", cfg["gan_lambda_cycle"], "{:g}")
put("cfg.gan.lambda.identity", cfg["gan_lambda_identity"], "{:g}")
put("cfg.gan.blocks", cfg["gan_blocks"], "{:d}")
put("cfg.gan.snapshots", ", ".join(f"{s // 1000}k" for s in cfg["gan_snapshots"]), "{}")

# per-group means and standard errors
summ = pd.read_csv(M / "summary.csv")
for _, r in summ.iterrows():
    for met in PRIMARY:
        put(key(r["method"], r["variant"], r["style"], met, "mean"), r[f"{met}_mean"])
        put(key(r["method"], r["variant"], r["style"], met, "se"), r[f"{met}_se"], "{:.4f}")
    put(key(r["method"], r["variant"], r["style"], "n"), int(r["n"]), "{:d}")

# equal-content comparison
eq = json.load(open(M / "equal_content.json"))
for style, d in eq.items():
    put(key("eq", style, "n_used"), d["n_used"], "{:d}")
    put(key("eq", style, "n_excl"), d["n_excluded"], "{:d}")
    if d.get("median_matched_strength") is not None:
        put(key("eq", style, "median_strength"), d["median_matched_strength"], "{:.2f}")
    for met in ("S1", "S2", "H1", "H2"):
        if f"{met}_diff_sd_minus_gan" in d:
            e = d[f"{met}_diff_sd_minus_gan"]
            put(key("eq", style, met, "mean"), e["mean"], "{:+.3f}")
            put(key("eq", style, met, "lo"), e["ci95"][0], "{:+.3f}")
            put(key("eq", style, met, "hi"), e["ci95"][1], "{:+.3f}")

# costs
gc = json.load(open(M / "gan_cost.json"))
for style, d in gc.items():
    put(key("gan", "cost", style, "train_hours"), d["train_seconds"] / 3600, "{:.1f}")
    put(key("gan", "cost", style, "ms_per_image"), d["seconds_per_image"] * 1000, "{:.0f}")
    put(key("gan", "cost", style, "peak_gb"), d["peak_mem_gb"], "{:.2f}")
sc = json.load(open(M / "sdedit_cost.json"))
put("sd.cost.seconds", sc["mean_seconds_per_image"], "{:.1f}")
put("sd.cost.peak.gb", sc["peak_mem_gb"], "{:.1f}")
put("sd.cost.n", sc["n_images"], "{:,}")
by_s = pd.read_csv(M / "sdedit_cost_by_strength.csv")
for _, r in by_s.iterrows():
    put(key("sd", "cost", f"s{round(r['strength'] * 100):02d}", "seconds"), r["seconds_per_image"], "{:.1f}")

# probe validity and calibration
for style, acc in json.load(open(M / "probe_validity.json")).items():
    put(key("probe", style, "acc"), 100 * acc, "{:.1f}")
cal = json.load(open(M / "calibration.json"))
for style, groups in cal.items():
    for g, d in groups.items():
        for met, v in d.items():
            put(key("calib", style, g, met), v)
kid = json.load(open(M / "kid.json"))
for k, v in kid.items():
    put(key("kid", *k.split("|")), v, "{:.4f}")
sel = json.load(open(M / "prompt_selection.json"))
chosen = json.load(open(RES / "prompts_chosen.json"))
for style in chosen:
    put(key("prompt", style), chosen[style]["prompt"], "{}")

# seed spread
sp = pd.read_csv(M / "seed_spread.csv")
for style in sp["style"].unique():
    d = sp[sp["style"] == style]
    for col in ("S1_gram_sd_over_seeds", "S2_probe_sd_over_seeds", "C1_content_sd_over_seeds"):
        put(key("seed", style, col.split("_sd_")[0], "max"), d[col].max(), "{:.3f}")
        put(key("seed", style, col.split("_sd_")[0], "mean"), d[col].mean(), "{:.3f}")

# prompt and guidance controls (first 16 photos, all three variants on the same photos)
import re
ctl = pd.read_csv(M / "controls_prompt_guidance.csv")
for _, r in ctl.iterrows():
    what = re.sub(r"[^a-z0-9]+", "-", r["what"].lower()).strip("-")
    for met in PRIMARY:
        put(key("ctrl", r["style"], what, met), r[met])

(OUT / "numbers.json").write_text(json.dumps(macros, indent=1, sort_keys=True))   # also read by the slide builder
with open(OUT / "results_macros.tex", "w") as f:
    f.write("% Written by scripts/make_report_numbers.py. Do not edit by hand.\n")
    for k, v in sorted(macros.items()):
        f.write("\\expandafter\\gdef\\csname val:" + k + "\\endcsname{" + v.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_") + "}\n")


# ---------------------------------------------------------------- tables
def row(label, style, method, variant, bold=False):
    cells = []
    for met in PRIMARY:
        k = key(method, variant, style, met, "mean")
        cells.append(macros.get(k, "--"))
    return f"{label} & " + " & ".join(cells) + r" \\"


lines = [r"\begin{tabular}{l" + "r" * 6 + "}", r"\toprule",
         r" & S1\,$\downarrow$ & S2\,$\uparrow$ & C1\,$\uparrow$ & C2\,$\uparrow$ & H1\,$\downarrow$ & H2 \\", r"\midrule"]
names = {"vangogh": "Van Gogh", "ukiyoe": "Ukiyo-e"}
for i, style in enumerate(cfg["styles"]):
    lines.append(r"\multicolumn{7}{l}{\emph{" + names.get(style, style) + r"}} \\")
    lines.append(row("real paintings", style, "real_painting", "paintings"))
    lines.append(row("real photos", style, "real_photo", "photos"))
    lines.append(row("CycleGAN (final)", style, "gan", "final"))
    for s in [x for x in cfg["strengths"] if x in (0.3, 0.4, 0.6, 0.8)]:   # strengths 0.5 and 0.7 stay in summary.csv
        lines.append(row(f"SDEdit, strength {s:g}", style, "sdedit", f"s{round(s * 100):02d}_seed0_g{cfg['sd_guidance']:g}"))
    if i + 1 < len(cfg["styles"]):
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "table_main.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
         r"style & measure (SDEdit $-$ GAN) & mean & 95\% interval & photos used & median strength \\", r"\midrule"]
for style in cfg["styles"]:
    d = eq[style]
    for met, lab in (("S1", "S1 Gram distance"), ("S2", "S2 painting probe"), ("H1", "H1 uniformity"), ("H2", "H2 fine detail")):
        e = d.get(f"{met}_diff_sd_minus_gan")
        if e is None:
            continue
        lines.append(f"{names.get(style, style)} & {lab} & {e['mean']:+.3f} & [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}] & {d['n_used']}/{d['n_used'] + d['n_excluded']} & {d['median_matched_strength']:.2f} \\\\")
    if style != cfg["styles"][-1]:
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "table_equal_content.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{tabular}{lrrr}", r"\toprule", r" & training (h) & inference (s/image) & peak memory (GB) \\", r"\midrule"]
for style in cfg["styles"]:
    d = gc[style]
    lines.append(f"CycleGAN, {names.get(style, style)} & {d['train_seconds'] / 3600:.1f} & {d['seconds_per_image']:.3f} & {d['peak_mem_gb']:.2f} \\\\")
lines.append(f"SDEdit (strengths {cfg['strengths'][0]:g} to {cfg['strengths'][-1]:g}, {cfg['sd_steps']} steps) & none & {sc['mean_seconds_per_image']:.1f} & {sc['peak_mem_gb']:.1f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(OUT / "table_cost.tex").write_text("\n".join(lines) + "\n")
print("wrote", len(macros), "macros and 3 tables to", OUT)
