import json
import os
import time
from dataclasses import dataclass
from typing import List, Literal

import numpy as np
import pandas as pd
import tyro
import wandb
from tqdm import tqdm


@dataclass
class Args:
    entity: str = ""
    """W&B entity/user. If empty, use the logged-in W&B viewer username."""
    project: str = "ppo_mujoco_0.8_scale_no_advnorm_no_gradclip"
    """W&B project containing the PPO sweep runs."""
    envs: str = "Ant-v5,HalfCheetah-v5,Hopper-v5,Walker2d-v5,Humanoid-v5,HumanoidStandup-v5"
    """Comma-separated env ids to include."""
    seeds: int = 20
    """Expected seeds per env for each hyperparameter group."""
    group_cols: str = "state_dependent_log_std,clip_coef,log_std_min"
    """Comma-separated config columns that define one hyperparameter group."""
    require_complete_groups: bool = False
    """Only rank groups with envs * seeds successful metric rows."""
    min_runs_per_group: int = 1
    """Minimum successful metric rows required when require_complete_groups is false."""
    refresh: bool = False
    """Refresh cached W&B metadata instead of reading the local parquet cache."""
    api_timeout: int = 60
    max_retries: int = 5
    quantile_low: float = 0.05
    quantile_high: float = 0.95
    evaluation_column: Literal[
        "charts/running_reward",
        "charts/average_reward",
        "eval/best_mean_return",
    ] = "charts/running_reward"
    baseline_project: str = ""
    """Optional W&B baseline project for average percent improvement reporting."""
    cache_dir: str = "analysis_cache"
    """Directory for cached W&B run metadata."""
    output_dir: str = "analysis_outputs"
    """Directory for CSV outputs with full TOPSIS results."""


def _normalize_scalar_for_parquet(value):
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"infinity", "+infinity", "inf", "+inf"}:
            return np.inf
        if normalized in {"-infinity", "-inf"}:
            return -np.inf
        if normalized in {"nan", "none", "null"}:
            return np.nan
    return value


def _sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    sanitized = df.copy()
    for col in sanitized.select_dtypes(include="object").columns:
        sanitized[col] = sanitized[col].map(_normalize_scalar_for_parquet)
    return sanitized.infer_objects(copy=False)


def _resolve_entity(api: wandb.Api, entity: str) -> str:
    if entity:
        return entity
    viewer = api.viewer
    username = getattr(viewer, "username", None)
    if username:
        return username
    raise ValueError("Could not infer W&B entity. Pass --entity explicitly.")


def _cache_path(cache_dir: str, entity: str, project: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    safe_entity = entity.replace("/", "_")
    safe_project = project.replace("/", "_")
    return os.path.join(cache_dir, f"{safe_entity}_{safe_project}.pkl")


def load_runs_df(
    api: wandb.Api,
    entity: str,
    project: str,
    refresh: bool,
    api_timeout: int,
    max_retries: int,
    cache_dir: str,
) -> pd.DataFrame:
    cache_path = _cache_path(cache_dir, entity, project)
    if refresh or not os.path.exists(cache_path):
        runs = api.runs(f"{entity}/{project}")

        rows = []
        for run in tqdm(runs, desc=f"fetching {entity}/{project}"):
            raw_config = None
            raw_summary = None
            for attempt in range(max_retries):
                try:
                    raw_config = run.config
                    raw_summary = run.summary._json_dict
                    break
                except Exception as e:
                    if attempt == max_retries - 1:
                        print(
                            f"[warn] skipping run {run.name}: failed to fetch config/summary "
                            f"after {max_retries} tries: {e}"
                        )
                        raw_config = {}
                        raw_summary = {}
                        break
                    sleep_s = min(60.0, 2.0**attempt)
                    print(
                        f"[warn] wandb API error for run {run.name} "
                        f"(attempt {attempt + 1}/{max_retries}): {e}; retrying in {sleep_s:.1f}s"
                    )
                    time.sleep(sleep_s)

            if isinstance(raw_config, str):
                try:
                    config = json.loads(raw_config)
                except json.JSONDecodeError:
                    print("failed to parse run", run.name, "config string; type:", type(raw_config))
                    continue
            else:
                config = raw_config

            flattened = {}
            for k, v in (config or {}).items():
                if k.startswith("_"):
                    continue
                if isinstance(v, dict) and "value" in v:
                    flattened[k] = v["value"]
                else:
                    flattened[k] = v

            if isinstance(raw_summary, str):
                try:
                    summary = json.loads(raw_summary)
                except json.JSONDecodeError:
                    print("failed to parse summary string for", run.name)
                    summary = {}
            else:
                summary = raw_summary if isinstance(raw_summary, dict) else {}

            rows.append({"run.name": run.name, "run.id": run.id, "run.state": run.state, **flattened, **summary})

        df = pd.DataFrame(rows)
        cache_df = _sanitize_for_parquet(df)
        cache_df.to_pickle(cache_path)
    else:
        df = pd.read_pickle(cache_path)
    return df


def compute_quantile_reward(df: pd.DataFrame, ql: float, qu: float, metric_col: str) -> pd.Series:
    grouped = df.groupby("env_id")[metric_col]
    lows = grouped.quantile(ql)
    highs = grouped.quantile(qu)

    def normalize(row):
        env = row["env_id"]
        raw = row[metric_col]
        low = lows.get(env, 0.0)
        high = highs.get(env, 0.0)
        if high == low:
            return 0.0
        if raw < low:
            return -1.0
        if raw >= high:
            return 1.0
        return (raw - low) / (high - low)

    return df.apply(normalize, axis=1)


def topsis_score(df: pd.DataFrame, envs: List[str], metric: str, group_key: str) -> pd.Series:
    per_env = df.groupby([group_key, "env_id"])[metric].mean().unstack("env_id")
    # Missing envs can happen when invalid hyperparameter/env combinations fail.
    # Treat them as neutral after quantile normalization instead of dropping the group.
    per_env = per_env.reindex(columns=envs).fillna(0.0)
    d = per_env.clip(-1.0, 1.0)
    d01 = (d + 1.0) / 2.0
    weights = np.ones(len(envs)) / len(envs)
    dplus = np.sqrt(((1.0 - d01) ** 2).mul(weights, axis=1).sum(axis=1))
    dminus = np.sqrt((d01**2).mul(weights, axis=1).sum(axis=1))
    return dminus / (dplus + dminus)


def avg_pct_improvement(
    df: pd.DataFrame,
    envs: List[str],
    metric_col: str,
    group_key: str,
    baseline_per_env: pd.Series,
) -> pd.Series:
    per_env_mean = df.groupby([group_key, "env_id"])[metric_col].mean().unstack("env_id")
    per_env_mean = per_env_mean.reindex(columns=envs)
    baseline = baseline_per_env.reindex(envs)
    pct = (per_env_mean - baseline) / baseline.abs() * 100
    return pct.mean(axis=1)


def print_top_stats(
    filtered: pd.DataFrame,
    scores: pd.Series,
    label: str,
    group_key: str,
    metric_col: str,
) -> None:
    hp_scores = scores.dropna()
    if hp_scores.empty:
        print(f"No {label} scores available.")
        return

    top_groups = hp_scores.sort_values(ascending=False).head(5).index
    top_runs = filtered[filtered[group_key].isin(top_groups)]
    total_mean = top_runs.groupby(group_key)[metric_col].mean().loc[top_groups]
    per_env = (
        top_runs.groupby([group_key, "env_id"])[metric_col]
        .agg(["mean", "std", "count"])
        .reindex(top_groups, level=group_key)
    )

    print(f"\n{label} joint parameter top runs:")
    print(hp_scores.loc[top_groups])
    print(f"\n{label} total stats:")
    print(total_mean)
    print(f"\n{label} stats per env:")
    print(per_env)
    print("-" * 35)


def save_analysis_outputs(
    filtered: pd.DataFrame,
    group_cols: List[str],
    group_key: str,
    metric_col: str,
    output_dir: str,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    group_summary = (
        filtered.groupby(group_key)
        .agg(
            successful_metric_rows=(metric_col, "size"),
            mean_running_reward=(metric_col, "mean"),
            std_running_reward=(metric_col, "std"),
            min_running_reward=(metric_col, "min"),
            max_running_reward=(metric_col, "max"),
            mean_quantile_reward=("quantile_reward2", "mean"),
            score_topsis=("score_topsis", "first"),
        )
        .reset_index()
    )
    group_params = filtered.groupby(group_key)[group_cols].first().reset_index()
    group_summary = group_params.merge(group_summary, on=group_key, how="left")
    group_summary = group_summary.sort_values("score_topsis", ascending=False)

    per_env = (
        filtered.groupby([group_key, *group_cols, "env_id"])[metric_col]
        .agg(["mean", "std", "min", "max", "count"])
        .reset_index()
        .rename(
            columns={
                "mean": "mean_running_reward",
                "std": "std_running_reward",
                "min": "min_running_reward",
                "max": "max_running_reward",
                "count": "successful_metric_rows",
            }
        )
    )
    per_env = per_env.merge(
        group_summary[[group_key, "score_topsis", "mean_quantile_reward"]],
        on=group_key,
        how="left",
    ).sort_values(["score_topsis", group_key, "env_id"], ascending=[False, True, True])

    summary_path = os.path.join(output_dir, "ppo_mujoco_topsis_group_summary.csv")
    per_env_path = os.path.join(output_dir, "ppo_mujoco_topsis_per_env.csv")
    group_summary.to_csv(summary_path, index=False)
    per_env.to_csv(per_env_path, index=False)
    print(f"\nSaved full group summary CSV: {summary_path}")
    print(f"Saved per-env stats CSV: {per_env_path}")


def main():
    args = tyro.cli(Args)
    envs = [env.strip() for env in args.envs.split(",") if env.strip()]
    if not envs:
        raise ValueError("Provide at least one env in --envs")

    api = wandb.Api(timeout=args.api_timeout)
    entity = _resolve_entity(api, args.entity)
    runs_df = load_runs_df(
        api,
        entity,
        args.project,
        args.refresh,
        args.api_timeout,
        args.max_retries,
        args.cache_dir,
    )

    metric_col = args.evaluation_column
    if metric_col not in runs_df.columns:
        raise ValueError(f"{metric_col!r} not found in W&B runs. Available columns include: {sorted(runs_df.columns)[:50]}")

    group_cols = [col.strip() for col in args.group_cols.split(",") if col.strip()]
    missing_group_cols = [col for col in group_cols if col not in runs_df.columns]
    if missing_group_cols:
        raise ValueError(f"Missing group columns in W&B config: {missing_group_cols}")

    group_key = "hp_group"
    runs_df[group_key] = runs_df[group_cols].astype(str).agg("|".join, axis=1)
    runs_df = runs_df.dropna(subset=[metric_col])
    runs_df["quantile_reward2"] = compute_quantile_reward(
        runs_df, ql=args.quantile_low, qu=args.quantile_high, metric_col=metric_col
    )

    filtered = runs_df[runs_df["env_id"].isin(envs)].copy()
    required_runs = len(envs) * args.seeds
    group_sizes = filtered.groupby(group_key).size().sort_values(ascending=False)
    print(f"Loaded {len(runs_df)} runs from {entity}/{args.project}")
    print(f"Using metric: {metric_col}")
    print(f"Grouping by: {group_cols}")
    if args.require_complete_groups:
        print(f"Required complete runs per group: {required_runs}")
    else:
        print(f"Minimum successful runs per group: {args.min_runs_per_group}")
    print("\nGroup run counts:")
    print(group_sizes)

    min_runs = required_runs if args.require_complete_groups else args.min_runs_per_group
    filtered = filtered.groupby(group_key).filter(lambda g: len(g) >= min_runs).reset_index(drop=True)
    if filtered.empty:
        raise ValueError("No hyperparameter groups with enough successful metric rows found yet.")

    scores = topsis_score(filtered, envs, "quantile_reward2", group_key=group_key)
    filtered = filtered.merge(
        scores.rename("score_topsis").reset_index().rename(columns={"index": group_key}),
        on=group_key,
        how="left",
    )
    save_analysis_outputs(filtered, group_cols, group_key, metric_col, args.output_dir)

    print_top_stats(
        filtered,
        filtered.groupby(group_key)["quantile_reward2"].mean(),
        "Quantile",
        group_key=group_key,
        metric_col=metric_col,
    )
    print_top_stats(
        filtered,
        filtered.groupby(group_key)["score_topsis"].first(),
        "TOPSIS",
        group_key=group_key,
        metric_col=metric_col,
    )

    if args.baseline_project:
        baseline_df = load_runs_df(
            api,
            entity,
            args.baseline_project,
            args.refresh,
            args.api_timeout,
            args.max_retries,
            args.cache_dir,
        )
        if metric_col not in baseline_df.columns:
            baseline_df[metric_col] = pd.NA
        baseline_df = baseline_df.dropna(subset=[metric_col])
        baseline_per_env = baseline_df[baseline_df["env_id"].isin(envs)].groupby("env_id")[metric_col].mean()
        pct_scores = avg_pct_improvement(filtered, envs, metric_col, group_key, baseline_per_env)
        print_top_stats(
            filtered,
            pct_scores,
            f"Avg % improvement over {args.baseline_project}",
            group_key=group_key,
            metric_col=metric_col,
        )


if __name__ == "__main__":
    main()
