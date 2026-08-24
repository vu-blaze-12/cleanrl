from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import pandas as pd
import tyro
import wandb
from tqdm import tqdm

from ppo_mujoco_analysis import _resolve_entity, load_runs_df


@dataclass
class Args:
    summary_csv: str
    """Path to ppo_mujoco_topsis_group_summary.csv."""
    project: str
    """W&B project containing the runs."""
    output_png: str
    """Where to save the learning dynamics plot."""
    entity: str = ""
    """W&B entity/user. If empty, use the logged-in W&B viewer username."""
    group_cols: str = "state_dependent_log_std,gae_lambda,clip_coef,log_std_min,max_grad_norm,total_timesteps"
    """Comma-separated config columns defining the exact hyperparameter group."""
    envs: str = "Ant-v5,HalfCheetah-v5,Hopper-v5,Walker2d-v5,Humanoid-v5,HumanoidStandup-v5"
    """Comma-separated env ids to include."""
    metric: str = "charts/running_reward"
    """W&B history metric to plot."""
    step_source: Literal["tensorboard", "wandb"] = "tensorboard"
    """Use TensorBoard event steps for true global_step, or W&B internal history steps."""
    state_col: str = "state_dependent_log_std"
    """Column marking state-dependent vs state-independent groups."""
    best_by: Literal["score_topsis", "mean_running_reward"] = "score_topsis"
    """Column in summary_csv used to select best state-dependent and independent groups."""
    max_points_per_run: int = 400
    """Maximum history points pulled per run via W&B history sampling."""
    step_bins: int = 160
    """Number of step bins used to aggregate curves."""
    min_step_fraction: float = 0.0
    """Drop runs whose max observed step is below this fraction of total_timesteps."""
    cache_dir: str = "analysis_cache"
    """Directory for cached W&B run metadata."""
    tensorboard_cache_dir: str = "analysis_cache/tensorboard_events"
    """Directory for downloaded TensorBoard event files."""
    refresh_metadata: bool = False
    """Refresh cached W&B run metadata."""
    api_timeout: int = 60
    max_retries: int = 5


def _to_bool(value) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _values_match(left, right) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    try:
        left_num = float(left)
        right_num = float(right)
        if math.isfinite(left_num) and math.isfinite(right_num):
            return abs(left_num - right_num) <= 1e-9 * max(1.0, abs(left_num), abs(right_num))
    except (TypeError, ValueError):
        pass
    return str(left) == str(right)


def _select_best_groups(summary: pd.DataFrame, args: Args) -> pd.DataFrame:
    if args.state_col not in summary.columns:
        raise ValueError(f"{args.state_col!r} not found in {args.summary_csv}")
    if args.best_by not in summary.columns:
        raise ValueError(f"{args.best_by!r} not found in {args.summary_csv}")

    rows = []
    for state_value in [True, False]:
        subset = summary[summary[args.state_col].map(_to_bool) == state_value].copy()
        if subset.empty:
            print(f"[warn] no rows found for {args.state_col}={state_value}")
            continue
        rows.append(subset.sort_values(args.best_by, ascending=False).iloc[0])
    if not rows:
        raise ValueError("No best groups found.")
    return pd.DataFrame(rows)


def _filter_runs_for_group(runs_df: pd.DataFrame, group: pd.Series, group_cols: list[str], envs: list[str]) -> pd.DataFrame:
    missing = [col for col in group_cols if col not in runs_df.columns]
    if missing:
        raise ValueError(f"Missing group columns in W&B metadata: {missing}")

    mask = pd.Series(True, index=runs_df.index)
    for col in group_cols:
        mask &= runs_df[col].map(lambda value, target=group[col]: _values_match(value, target))
    if "env_id" in runs_df.columns:
        mask &= runs_df["env_id"].isin(envs)
    return runs_df[mask].copy()


def _wandb_history_for_run(api: wandb.Api, entity: str, project: str, run_id: str, metric: str, samples: int) -> pd.DataFrame:
    run = api.run(f"{entity}/{project}/{run_id}")
    last_error = None
    for attempt in range(5):
        try:
            hist = run.history(keys=[metric], samples=samples, pandas=True)
            break
        except Exception as error:
            last_error = error
            time.sleep(min(30, 2**attempt))
    else:
        print(f"[warn] failed history fetch for run {run_id}: {last_error}")
        return pd.DataFrame()

    if hist.empty or metric not in hist.columns:
        return pd.DataFrame()
    step_col = "_step" if "_step" in hist.columns else hist.index.name
    if step_col is None:
        hist = hist.reset_index().rename(columns={"index": "_step"})
        step_col = "_step"
    out = hist[[step_col, metric]].dropna().copy()
    out = out.rename(columns={step_col: "step", metric: "reward"})
    out["step"] = pd.to_numeric(out["step"], errors="coerce")
    out["reward"] = pd.to_numeric(out["reward"], errors="coerce")
    return out.dropna(subset=["step", "reward"])


def _tensorboard_history_for_run(
    api: wandb.Api,
    entity: str,
    project: str,
    run_id: str,
    metric: str,
    cache_dir: str,
) -> pd.DataFrame:
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError as error:
        raise ImportError(
            "TensorBoard is required for --step_source tensorboard. "
            "Install it with `python -m pip install tensorboard` or use `--step_source wandb`."
        ) from error

    run = api.run(f"{entity}/{project}/{run_id}")
    run_cache = Path(cache_dir) / run_id
    run_cache.mkdir(parents=True, exist_ok=True)

    event_paths = []
    for file in run.files():
        if "tfevents" not in file.name:
            continue
        target = run_cache / file.name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                downloaded = file.download(root=str(run_cache), replace=False)
                target = Path(downloaded.name)
            except Exception as error:
                print(f"[warn] failed to download TensorBoard file {file.name} for run {run_id}: {error}")
                continue
        event_paths.append(target)

    if not event_paths:
        print(f"[warn] no TensorBoard event files found for run {run_id}; falling back to W&B history step")
        return _wandb_history_for_run(api, entity, project, run_id, metric, samples=400)

    rows = []
    for event_path in event_paths:
        try:
            accumulator = event_accumulator.EventAccumulator(
                str(event_path),
                size_guidance={"scalars": 0},
            )
            accumulator.Reload()
        except Exception as error:
            print(f"[warn] failed to read TensorBoard file {event_path}: {error}")
            continue

        tags = accumulator.Tags().get("scalars", [])
        if metric not in tags:
            continue
        for event in accumulator.Scalars(metric):
            rows.append({"step": event.step, "reward": event.value})

    if not rows:
        print(f"[warn] metric {metric!r} not found in TensorBoard events for run {run_id}; falling back to W&B history step")
        return _wandb_history_for_run(api, entity, project, run_id, metric, samples=400)

    out = pd.DataFrame(rows)
    out["step"] = pd.to_numeric(out["step"], errors="coerce")
    out["reward"] = pd.to_numeric(out["reward"], errors="coerce")
    return out.dropna(subset=["step", "reward"]).sort_values("step").drop_duplicates(["step", "reward"])


def _history_for_run(api: wandb.Api, entity: str, project: str, run_id: str, args: Args) -> pd.DataFrame:
    if args.step_source == "tensorboard":
        return _tensorboard_history_for_run(
            api,
            entity,
            project,
            run_id,
            args.metric,
            args.tensorboard_cache_dir,
        )
    return _wandb_history_for_run(
        api,
        entity,
        project,
        run_id,
        args.metric,
        args.max_points_per_run,
    )


def _label(group: pd.Series) -> str:
    state_dep = _to_bool(group["state_dependent_log_std"])
    if state_dep:
        prefix = f"state-dependent, log_std_min={float(group['log_std_min']):g}"
    else:
        prefix = "state-independent"
    bits = [
        prefix,
        f"gae={float(group['gae_lambda']):g}",
        f"clip={float(group['clip_coef']):g}",
    ]
    if "max_grad_norm" in group.index:
        bits.append(f"grad={float(group['max_grad_norm']):g}")
    if "total_timesteps" in group.index:
        bits.append(f"steps={int(float(group['total_timesteps'])):,}")
    return ", ".join(bits)


def _collect_curves(api: wandb.Api, entity: str, project: str, runs_df: pd.DataFrame, groups: pd.DataFrame, args: Args) -> pd.DataFrame:
    group_cols = [col.strip() for col in args.group_cols.split(",") if col.strip()]
    envs = [env.strip() for env in args.envs.split(",") if env.strip()]

    frames = []
    coverage_rows = []
    for _, group in groups.iterrows():
        matching = _filter_runs_for_group(runs_df, group, group_cols, envs)
        label = _label(group)
        print(f"\n{label}")
        print(f"Matched runs: {len(matching)}")

        for _, run_row in tqdm(matching.iterrows(), total=len(matching), desc=f"histories: {label[:36]}"):
            hist = _history_for_run(
                api,
                entity,
                project,
                str(run_row["run.id"]),
                args,
            )
            if hist.empty:
                continue
            expected_steps = pd.to_numeric(pd.Series([run_row.get("total_timesteps", pd.NA)]), errors="coerce").iloc[0]
            max_observed_step = hist["step"].max()
            step_fraction = max_observed_step / expected_steps if pd.notna(expected_steps) and expected_steps > 0 else pd.NA
            coverage_rows.append(
                {
                    "label": label,
                    "env_id": run_row.get("env_id", "unknown"),
                    "run.id": run_row["run.id"],
                    "run.name": run_row.get("run.name", ""),
                    "expected_total_timesteps": expected_steps,
                    "max_observed_step": max_observed_step,
                    "step_fraction": step_fraction,
                }
            )
            if args.min_step_fraction > 0 and pd.notna(step_fraction) and step_fraction < args.min_step_fraction:
                continue
            hist["label"] = label
            hist["env_id"] = run_row.get("env_id", "unknown")
            hist["run.id"] = run_row["run.id"]
            frames.append(hist)

    if not frames:
        raise ValueError("No W&B history rows found for selected groups.")
    curves = pd.concat(frames, ignore_index=True)
    curves.attrs["coverage"] = pd.DataFrame(coverage_rows)
    return curves


def _bin_curves(curves: pd.DataFrame, args: Args) -> pd.DataFrame:
    max_step = curves["step"].max()
    if max_step <= 0:
        raise ValueError("History step values are not positive.")
    bins = pd.interval_range(start=0, end=max_step, periods=args.step_bins)
    curves = curves.copy()
    curves["step_bin"] = pd.cut(curves["step"], bins=bins, include_lowest=True)
    curves["bin_mid"] = curves["step_bin"].map(lambda interval: interval.mid if pd.notna(interval) else pd.NA)
    return (
        curves.dropna(subset=["bin_mid"])
        .groupby(["env_id", "label", "bin_mid"], as_index=False, observed=True)
        .agg(mean_reward=("reward", "mean"), std_reward=("reward", "std"), runs=("run.id", "nunique"))
    )


def _plot(binned: pd.DataFrame, output_png: str, step_source: str) -> None:
    envs = sorted(binned["env_id"].unique())
    ncols = 3
    nrows = (len(envs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(17, 4.8 * nrows), squeeze=False)

    labels = list(binned["label"].drop_duplicates())
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    color_map = {label: colors[i % len(colors)] for i, label in enumerate(labels)}

    for ax, env in zip(axes.ravel(), envs):
        env_df = binned[binned["env_id"] == env]
        for label in labels:
            line = env_df[env_df["label"] == label].sort_values("bin_mid")
            if line.empty:
                continue
            x = pd.to_numeric(line["bin_mid"]).to_numpy()
            y = line["mean_reward"].to_numpy()
            std = line["std_reward"].fillna(0.0).to_numpy()
            ax.plot(x, y, label=label, color=color_map[label], linewidth=2)
            ax.fill_between(x, y - std, y + std, color=color_map[label], alpha=0.15, linewidth=0)
        ax.set_title(env)
        ax.set_xlabel("global_step" if step_source == "tensorboard" else "W&B internal history step")
        ax.set_ylabel("running reward")
        ax.grid(True, alpha=0.3)

    for ax in axes.ravel()[len(envs) :]:
        ax.axis("off")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1, frameon=True)
    title_step = "TensorBoard global_step" if step_source == "tensorboard" else "W&B internal history step"
    fig.suptitle(f"Learning Dynamics for Best State-Dependent vs State-Independent Groups ({title_step})", fontsize=18)
    fig.tight_layout(rect=[0, 0.14, 1, 0.95])

    output = Path(output_png)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    print(f"Saved plot: {output}")


def main() -> None:
    args = tyro.cli(Args)
    api = wandb.Api(timeout=args.api_timeout)
    entity = _resolve_entity(api, args.entity)

    summary = pd.read_csv(args.summary_csv)
    groups = _select_best_groups(summary, args)
    print("Selected groups:")
    print(groups[[col for col in args.group_cols.split(",") if col in groups.columns] + [args.best_by]].to_string(index=False))

    runs_df = load_runs_df(
        api,
        entity,
        args.project,
        args.refresh_metadata,
        args.api_timeout,
        args.max_retries,
        args.cache_dir,
    )
    curves = _collect_curves(api, entity, args.project, runs_df, groups, args)
    binned = _bin_curves(curves, args)

    output = Path(args.output_png)
    coverage = curves.attrs.get("coverage")
    if isinstance(coverage, pd.DataFrame) and not coverage.empty:
        coverage_path = output.with_suffix(".step_coverage.csv")
        coverage.to_csv(coverage_path, index=False)
        print("\nStep coverage by label/env:")
        print(
            coverage.groupby(["label", "env_id"], dropna=False)
            .agg(
                runs=("run.id", "nunique"),
                mean_max_observed_step=("max_observed_step", "mean"),
                mean_step_fraction=("step_fraction", "mean"),
                min_step_fraction=("step_fraction", "min"),
            )
            .reset_index()
            .to_string(index=False)
        )
        print(f"Saved step coverage CSV: {coverage_path}")
    curves.to_csv(output.with_suffix(".raw_history.csv"), index=False)
    binned.to_csv(output.with_suffix(".binned_history.csv"), index=False)
    _plot(binned, args.output_png, args.step_source)


if __name__ == "__main__":
    main()
