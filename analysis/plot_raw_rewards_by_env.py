from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd
import tyro


@dataclass
class Args:
    per_env_csv: str
    """Path to ppo_mujoco_topsis_per_env.csv from analysis/ppo_mujoco_analysis.py."""
    output_png: str
    """Where to save the plot."""
    gae_mode: Literal["best", "mean", "all"] = "best"
    """How to handle multiple gae_lambda values for the same env/clip/log_std setting."""
    metric_col: str = "mean_running_reward"
    """Raw reward column to plot."""
    std_col: str = "std_running_reward"
    """Standard deviation column to show as error bars."""
    min_col: str = "min_running_reward"
    """Minimum reward column to show as the lower band."""
    max_col: str = "max_running_reward"
    """Maximum reward column to show as the upper band."""
    split_by_total_timesteps: bool = False
    """Save one plot per total_timesteps value."""
    total_timesteps: str = ""
    """Optional total_timesteps value to plot, e.g. 10000000. Empty means no filter."""
    max_grad_norm: str = ""
    """Optional max_grad_norm value to plot, e.g. 0.5 or 1000000000.0. Empty means no filter."""


def _as_bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _label(row: pd.Series) -> str:
    if bool(row["state_dependent_log_std_bool"]):
        label = f"state-dependent, log_std_min={row['log_std_min']:g}"
    else:
        label = "state-independent baseline"
    if "max_grad_norm" in row.index and pd.notna(row["max_grad_norm"]):
        label += f", max_grad_norm={row['max_grad_norm']:g}"
    if "total_timesteps" in row.index and pd.notna(row["total_timesteps"]):
        label += f", steps={_format_timesteps(row['total_timesteps'])}"
    return label


def _format_timesteps(value: float | int | str) -> str:
    steps = int(float(value))
    if steps % 1_000_000 == 0:
        return f"{steps // 1_000_000}M"
    if steps % 1_000 == 0:
        return f"{steps // 1_000}K"
    return str(steps)


def _filter_optional(df: pd.DataFrame, args: Args) -> pd.DataFrame:
    out = df.copy()
    if args.total_timesteps:
        if "total_timesteps" not in out.columns:
            raise ValueError("--total_timesteps requires a total_timesteps column in the CSV.")
        out = out[pd.to_numeric(out["total_timesteps"], errors="coerce") == float(args.total_timesteps)]
    if args.max_grad_norm:
        if "max_grad_norm" not in out.columns:
            raise ValueError("--max_grad_norm requires a max_grad_norm column in the CSV.")
        out = out[pd.to_numeric(out["max_grad_norm"], errors="coerce") == float(args.max_grad_norm)]
    return out


def _prepare(df: pd.DataFrame, args: Args) -> pd.DataFrame:
    required = {
        "env_id",
        "state_dependent_log_std",
        "gae_lambda",
        "clip_coef",
        "log_std_min",
        args.metric_col,
        args.std_col,
        args.min_col,
        args.max_col,
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            f"Missing required columns in {args.per_env_csv}: {missing}. "
            "Rerun analysis/ppo_mujoco_analysis.py to regenerate the CSV with min/max stats."
        )

    out = df.dropna(subset=["env_id", "clip_coef", "gae_lambda", args.metric_col]).copy()
    out["state_dependent_log_std_bool"] = _as_bool_series(out["state_dependent_log_std"])
    out["clip_coef"] = out["clip_coef"].astype(float)
    out["gae_lambda"] = out["gae_lambda"].astype(float)
    out["log_std_min"] = out["log_std_min"].astype(float)
    label_cols = []
    if "max_grad_norm" in out.columns:
        out["max_grad_norm"] = pd.to_numeric(out["max_grad_norm"], errors="coerce")
        if not args.max_grad_norm and out["max_grad_norm"].nunique(dropna=True) > 1:
            label_cols.append("max_grad_norm")
    if "total_timesteps" in out.columns:
        out["total_timesteps"] = pd.to_numeric(out["total_timesteps"], errors="coerce")
        if not args.total_timesteps and not args.split_by_total_timesteps and out["total_timesteps"].nunique(dropna=True) > 1:
            label_cols.append("total_timesteps")
    for col in [args.metric_col, args.std_col, args.min_col, args.max_col]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if "max_grad_norm" not in label_cols:
        out = out.drop(columns=["max_grad_norm"], errors="ignore")
    if "total_timesteps" not in label_cols:
        out = out.drop(columns=["total_timesteps"], errors="ignore")
    out["series"] = out.apply(_label, axis=1)

    group_cols = ["env_id", "series", "clip_coef"]
    if args.gae_mode == "all":
        out["series"] = out["series"] + ", gae_lambda=" + out["gae_lambda"].map(lambda x: f"{x:g}")
        return out
    if args.gae_mode == "mean":
        return (
            out.groupby(group_cols, as_index=False)
            .agg(
                {
                    args.metric_col: "mean",
                    args.std_col: "mean",
                    args.min_col: "min",
                    args.max_col: "max",
                }
            )
        )
    return out.sort_values(args.metric_col, ascending=False).drop_duplicates(group_cols)


def _plot_one(plot_df: pd.DataFrame, args: Args, output_png: str, title_extra: str = "") -> None:
    envs = sorted(plot_df["env_id"].unique())
    if not envs:
        raise ValueError("No rows left to plot after filtering.")
    ncols = 3
    nrows = (len(envs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(17, 4.8 * nrows), squeeze=False)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    labels = list(plot_df["series"].drop_duplicates())
    color_map = {label: colors[i % len(colors)] for i, label in enumerate(labels)}

    for ax, env in zip(axes.ravel(), envs):
        env_df = plot_df[plot_df["env_id"] == env]
        for label in labels:
            line_df = env_df[env_df["series"] == label].sort_values("clip_coef")
            if line_df.empty:
                continue
            x = line_df["clip_coef"].to_numpy()
            y = line_df[args.metric_col].to_numpy()
            yerr = line_df[args.std_col].fillna(0.0).to_numpy()
            ymin = line_df[args.min_col].to_numpy()
            ymax = line_df[args.max_col].to_numpy()
            ax.fill_between(x, ymin, ymax, color=color_map[label], alpha=0.10, linewidth=0)
            ax.errorbar(
                x,
                y,
                yerr=yerr,
                marker="o",
                linewidth=2,
                capsize=3,
                label=label,
                color=color_map[label],
            )
        ax.set_title(env)
        ax.set_xlabel("clip_coef")
        ax.set_ylabel("mean raw running reward")
        ax.grid(True, alpha=0.3)

    for ax in axes.ravel()[len(envs) :]:
        ax.axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True)
    title_suffix = {
        "best": "best gae_lambda per setting",
        "mean": "averaged over gae_lambda",
        "all": "separate gae_lambda lines",
    }[args.gae_mode]
    if title_extra:
        title_suffix = f"{title_suffix}; {title_extra}"
    fig.suptitle(
        f"PPO MuJoCo Raw Rewards by Environment ({title_suffix}; error bars=std, band=min/max)",
        fontsize=18,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])

    output = Path(output_png)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved plot: {output}")


def _output_with_suffix(path: str, suffix: str) -> str:
    output = Path(path)
    return str(output.with_name(f"{output.stem}_{suffix}{output.suffix}"))


def main() -> None:
    args = tyro.cli(Args)
    df = _filter_optional(pd.read_csv(args.per_env_csv), args)

    if args.split_by_total_timesteps:
        if "total_timesteps" not in df.columns:
            raise ValueError("--split_by_total_timesteps requires a total_timesteps column in the CSV.")
        for steps in sorted(pd.to_numeric(df["total_timesteps"], errors="coerce").dropna().unique()):
            step_df = df[pd.to_numeric(df["total_timesteps"], errors="coerce") == steps].copy()
            plot_df = _prepare(step_df, args)
            suffix = f"steps_{_format_timesteps(steps)}"
            _plot_one(plot_df, args, _output_with_suffix(args.output_png, suffix), title_extra=f"steps={_format_timesteps(steps)}")
        return

    plot_df = _prepare(df, args)
    title_bits = []
    if args.total_timesteps:
        title_bits.append(f"steps={_format_timesteps(args.total_timesteps)}")
    if args.max_grad_norm:
        title_bits.append(f"max_grad_norm={float(args.max_grad_norm):g}")
    _plot_one(plot_df, args, args.output_png, title_extra=", ".join(title_bits))


if __name__ == "__main__":
    main()
