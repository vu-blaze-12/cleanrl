import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import tyro


@dataclass
class Args:
    input_dir: str = "analysis_outputs/q_critic_log_std_analysis"
    """Directory containing ppo_mujoco_topsis_group_summary.csv and ppo_mujoco_topsis_per_env.csv."""
    output_xlsx: str = ""
    """Output .xlsx path. If empty, write q_critic_quantile_per_env_summary.xlsx in input_dir."""


HYPERPARAM_COLS = [
    "critic_type",
    "return_type",
    "q_reg_coef",
    "adv_base_pi",
    "q_mc_samples",
    "state_dependent_log_std",
    "log_std_min",
    "return_lambda",
    "clip_coef",
    "total_timesteps",
    "learning_rate",
    "anneal_lr",
    "norm_adv",
    "max_grad_norm",
    "clip_vloss",
]

SUMMARY_METRIC_COLS = [
    "mean_quantile_reward",
    "score_topsis",
    "mean_running_reward",
    "std_running_reward",
    "min_running_reward",
    "max_running_reward",
    "successful_metric_rows",
]

PER_ENV_METRIC_COLS = [
    "env_id",
    "mean_running_reward",
    "std_running_reward",
    "min_running_reward",
    "max_running_reward",
    "successful_metric_rows",
    "score_topsis",
    "mean_quantile_reward",
]


def existing_cols(df: pd.DataFrame, cols: list[str]) -> list[str]:
    return [col for col in cols if col in df.columns]


def autosize_columns(writer: pd.ExcelWriter, sheet_name: str, df: pd.DataFrame) -> None:
    worksheet = writer.sheets[sheet_name]
    for idx, col in enumerate(df.columns):
        values = df[col].astype(str).head(200)
        max_len = max([len(str(col)), *values.map(len).tolist()])
        worksheet.set_column(idx, idx, min(max(max_len + 2, 10), 34))
    worksheet.freeze_panes(1, 0)
    worksheet.autofilter(0, 0, max(len(df), 1), max(len(df.columns) - 1, 0))


def main() -> None:
    args = tyro.cli(Args)
    input_dir = Path(args.input_dir)
    output_xlsx = Path(args.output_xlsx) if args.output_xlsx else input_dir / "q_critic_quantile_per_env_summary.xlsx"
    os.makedirs(output_xlsx.parent, exist_ok=True)

    summary_path = input_dir / "ppo_mujoco_topsis_group_summary.csv"
    per_env_path = input_dir / "ppo_mujoco_topsis_per_env.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary CSV: {summary_path}")
    if not per_env_path.exists():
        raise FileNotFoundError(f"Missing per-env CSV: {per_env_path}")

    summary = pd.read_csv(summary_path)
    per_env = pd.read_csv(per_env_path)

    summary_cols = existing_cols(summary, HYPERPARAM_COLS + SUMMARY_METRIC_COLS)
    env_cols = existing_cols(per_env, HYPERPARAM_COLS + PER_ENV_METRIC_COLS)

    quantile_ranked = summary[summary_cols].sort_values(
        ["mean_quantile_reward", "score_topsis"],
        ascending=[False, False],
        na_position="last",
    )

    all_env_ranked = per_env[env_cols].sort_values(
        ["env_id", "mean_running_reward"],
        ascending=[True, False],
        na_position="last",
    )

    with pd.ExcelWriter(output_xlsx, engine="xlsxwriter") as writer:
        quantile_ranked.to_excel(writer, sheet_name="quantile_ranked", index=False)
        autosize_columns(writer, "quantile_ranked", quantile_ranked)

        all_env_ranked.to_excel(writer, sheet_name="all_envs", index=False)
        autosize_columns(writer, "all_envs", all_env_ranked)

        for env_id in sorted(per_env["env_id"].dropna().unique()):
            env_df = per_env[per_env["env_id"] == env_id][env_cols].sort_values(
                "mean_running_reward",
                ascending=False,
                na_position="last",
            )
            sheet_name = str(env_id).replace("-v5", "")[:31]
            env_df.to_excel(writer, sheet_name=sheet_name, index=False)
            autosize_columns(writer, sheet_name, env_df)

    print(f"Saved Excel workbook: {output_xlsx}")


if __name__ == "__main__":
    main()
