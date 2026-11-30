"""P5-07: € simulation of the action policy on the test set, and how it moves with the assumptions.

Uses the shipped model's test predictions (evals/preds_test.csv) and config/assumptions.toml.
Writes evals/simulation.json and docs/figures/policy_sensitivity.png.
"""
import dataclasses
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.data import EVALS, FIGURES  # noqa: E402
from app.policy import Assumptions, bands, compare  # noqa: E402

SHIPPED = "without_pv_lightgbm"
# One assumption changed at a time, the others at their defaults
SWEEPS = {
    "discount_uplift": [0.06, 0.08, 0.10, 0.12, 0.15],
    "nudge_uplift": [0.0, 0.01, 0.02, 0.04],
    "margin": [0.25, 0.30, 0.40, 0.50],
    "avg_order_value": [40.0, 80.0, 120.0],
    "nudge_cost": [0.0, 0.10, 0.25, 0.50],
}


def per_1000(r, n):
    return round(r * 1000 / n, 1)


def main():
    preds = pd.read_csv(EVALS / "preds_test.csv", index_col=0)
    p, y, n = preds[SHIPPED].to_numpy(), preds["y"].to_numpy(), len(preds)
    a = Assumptions.load()

    main_result = compare(p, y, a)
    out = {"assumptions": dataclasses.asdict(a), "sessions": n, "bands": bands(a), "default": main_result,
           "sensitivity": []}

    for name, values in SWEEPS.items():
        for v in values:
            r = compare(p, y, dataclasses.replace(a, **{name: v}))
            out["sensitivity"].append({
                "assumption": name, "value": v,
                "policy_vs_nobody_per_1000": per_1000(r["model policy"]["vs_nobody"], n),
                "everyone_vs_nobody_per_1000": per_1000(r["discount everyone"]["vs_nobody"], n),
                "policy_vs_everyone_per_1000": per_1000(
                    r["model policy"]["profit"] - r["discount everyone"]["profit"], n),
                "discount_share": r["model policy"]["shares"]["discount"],
                "nudge_share": r["model policy"]["shares"]["nudge"],
            })
    (EVALS / "simulation.json").write_text(json.dumps(out, indent=2))

    print("Bands:", ", ".join(f"{act} {lo:.3f}–{hi:.3f}" for act, lo, hi in out["bands"]))
    for k, r in main_result.items():
        print(f"{k:18} profit €{r['profit']:,.0f}  vs nobody €{r['vs_nobody']:+,.0f} "
              f"(€{per_1000(r['vs_nobody'], n):+} per 1,000 sessions)  orders {r['orders']:.1f}  {r['shares']}")
    print(pd.DataFrame(out["sensitivity"]).to_string(index=False))
    plot(out["sensitivity"])


def plot(rows):
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, len(SWEEPS), figsize=(16, 3.8), sharey=True)
    for ax, (name, g) in zip(axes, df.groupby("assumption", sort=False)):
        ax.plot(g["value"], g["policy_vs_nobody_per_1000"], "o-", label="model policy")
        ax.plot(g["value"], g["everyone_vs_nobody_per_1000"], "s--", label="discount everyone")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(name)
        ax.set_xlabel("value (default marked)")
        default = getattr(Assumptions.load(), name)
        ax.axvline(default, color="grey", ls=":")
    axes[0].set_ylabel("€ vs. discount nobody, per 1,000 sessions")
    axes[0].legend(fontsize=8)
    fig.suptitle("€ impact under different (illustrative) assumptions, one changed at a time")
    fig.tight_layout()
    fig.savefig(FIGURES / "policy_sensitivity.png", dpi=150)


if __name__ == "__main__":
    np.seterr(divide="ignore")
    main()
