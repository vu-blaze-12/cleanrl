import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().isin(["true", "1", "yes"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary_csv",
        default="analysis_outputs/ppo_mujoco_topsis_group_summary.csv",
        help="CSV produced by analysis/ppo_mujoco_analysis.py",
    )
    parser.add_argument(
        "--output_png",
        default="analysis_outputs/topsis_by_clip_coef.png",
        help="Path for the output plot image",
    )
    parser.add_argument(
        "--title",
        default="PPO MuJoCo TOPSIS by clip coefficient",
        help="Plot title",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.summary_csv)
    required = {"state_dependent_log_std", "gae_lambda", "clip_coef", "log_std_min", "score_topsis"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {args.summary_csv}: {missing}")

    df = df.dropna(subset=["score_topsis", "clip_coef"]).copy()
    df["state_dependent_log_std"] = parse_bool_series(df["state_dependent_log_std"])
    df["clip_coef"] = pd.to_numeric(df["clip_coef"])
    df["gae_lambda"] = pd.to_numeric(df["gae_lambda"])
    df["log_std_min"] = pd.to_numeric(df["log_std_min"])

    # For each clip coefficient, show the best TOPSIS score after tuning GAE.
    # This makes the trend readable while still separating the log-std choices.
    state_dep = df[df["state_dependent_log_std"]]
    state_ind = df[~df["state_dependent_log_std"]]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    for log_std_min, group in sorted(state_dep.groupby("log_std_min"), key=lambda item: item[0]):
        best_by_clip = group.groupby("clip_coef")["score_topsis"].max().sort_index()
        ax.plot(
            best_by_clip.index,
            best_by_clip.values,
            marker="o",
            linewidth=2,
            label=f"state-dependent, log_std_min={log_std_min:g}",
        )

    if not state_ind.empty:
        baseline = state_ind.groupby("clip_coef")["score_topsis"].max().sort_index()
        ax.plot(
            baseline.index,
            baseline.values,
            marker="s",
            linewidth=2.5,
            linestyle="--",
            color="black",
            label="state-independent baseline",
        )

    ax.set_title(args.title)
    ax.set_xlabel("clip_coef")
    ax.set_ylabel("TOPSIS score")
    ax.set_ylim(0.0, min(1.0, max(1.0, df["score_topsis"].max() + 0.05)))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.output_png) or ".", exist_ok=True)
    fig.savefig(args.output_png, dpi=200)
    print(f"Saved plot: {args.output_png}")


if __name__ == "__main__":
    main()
