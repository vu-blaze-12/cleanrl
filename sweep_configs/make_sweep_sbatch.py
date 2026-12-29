#!/usr/bin/env python3
import ast
import getpass
import os
import yaml
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
import tyro
import time
import itertools
from typing import Optional
import secrets
import string
import random 


def _default_cluster_user() -> str:
    return os.environ.get("SLURM_JOB_USER") or os.environ.get("USER") or getpass.getuser()


def _default_scratch_base() -> str:
    configured = os.environ.get("CLEANRL_SWEEP_BASE")
    if configured:
        return configured

    return os.path.join(os.getcwd(), "sweep_local")


@dataclass
class Args:
    sweep_yaml: str = "sweep_configs/ppo_mujoco_best_sd_si_1m_10m.yaml"
    
    repo_dir: str = ""
    # where to write slurm stdout/err + any relative artifacts (videos/, etc).
    # `main()` will append `sweep_<id>/`.
    out_dir: str = os.path.join(_default_scratch_base(), "cleanrl_output")
    uv_cache: str = os.path.join("/tmp", _default_cluster_user(), "uv-cache")
    # conda activation
    conda_sh: str = "/n/sw/Mambaforge-23.11.0-0/etc/profile.d/conda.sh"
    conda_env: str = "cleanrl"
    
    #entity: str = ""
    #project: str = ""
    #sweep_id: str = ""   
    # The generated sbatch scripts activate conda before running commands.
    python_exe: str = "python"
    partition: str = "sapphire" # "seas_compute"
    account: str = ""
    """Optional Slurm account/fairshare to charge."""
    gres: str = ""
    """Optional Slurm generic resources, e.g. gpu:1."""
    gpus_per_node: str = ""
    """Optional Slurm GPUs per node value, e.g. 1."""
    mem: str = "1GB"
    """Slurm memory request for each sweep array task."""
    sync_mem: str = "2GB"
    """Slurm memory request for the W&B syncer job."""

    jobs_per_agent: int = 1
    hours: int = 0
    """Slurm walltime in hours. If 0, use the legacy default of 12 * jobs_per_agent."""
    max_parallel_jobs: int = 0
    """If > 0, limit the number of simultaneously running array tasks."""
    max_parallel_sync: int = 48 
    #max_parallel: int = 100
    
    sync_every_seconds: int = 900  # 15 minutes
    # where to store W&B offline runs; `main()` will append `sweep_<id>/`
    wandb_offline_dir: str = os.path.join(_default_scratch_base(), "wandb")
    # where to write tensorboard logs (SummaryWriter); `main()` will append `sweep_<id>/`
    tensorboard_dir: str = os.path.join(_default_scratch_base(), "tensorboard")
    # Optional Slurm email notifications (also supported as top-level keys in the sweep yaml):
    # - mail_user: your email address
    # - mail_type: e.g. "BEGIN,END,FAIL"
    # Note: by default we apply notifications ONLY to the syncer job to avoid spamming emails
    # for every array task.
    mail_user: str = ""
    mail_type: str = "BEGIN,END,FAIL"
    dry_run: bool = False
    no_syncer: bool = False
    """Submit only the run array (no central W&B syncer job and no dependency on it). Each run
    still syncs itself when it finishes; use `wandb sync` afterwards for any that failed."""
    n_trials: Optional[int] = None
    """If set, randomly sample this many configs from the grid instead of full grid search."""
    max_trials: int = 9999
    """If grid size exceeds this, randomly sample max_trials configs. Set to 0 to disable capping."""


def random_string(length=12):
    alphabet = string.ascii_letters + string.digits
    return ''.join(secrets.choice(alphabet) for _ in range(length))

#def violates_constraints(cfg: dict, constraints: list[dict]) -> bool:
#    for rule in constraints:
#        cond = rule.get("if", {})
#        req  = rule.get("then", {})
#
#        if all(cfg.get(k) == v for k, v in cond.items()):
#            if not all(cfg.get(k) == v for k, v in req.items()):
#                return True
#    return False
def violates_constraints(cfg, constraints):
    for f in constraints:
        if all(
            cfg.get(k) in v if isinstance(v, list) else cfg.get(k) == v
            for k, v in f.items()
        ):
            return True
    return False


def _resolve_program_path(repo_dir: str, python_program: str) -> str:
    program_path = python_program
    if not os.path.isabs(program_path):
        program_path = os.path.join(repo_dir, program_path)
    return program_path


def _program_args_fields(repo_dir: str, python_program: str) -> set[str]:
    """Return fields declared on the target script's Args dataclass."""
    program_path = _resolve_program_path(repo_dir, python_program)
    with open(program_path, "r") as f:
        src = f.read()

    tree = ast.parse(src, filename=program_path)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Args":
            fields = set()
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    fields.add(stmt.target.id)
            return fields
    return set()


def _program_supports_field(repo_dir: str, python_program: str, field_name: str) -> bool:
    try:
        return field_name in _program_args_fields(repo_dir, python_program)
    except OSError:
        return False


def validate_sweep_config(repo_dir: str, sweep_yaml: str, python_program: str) -> None:
    program_path = _resolve_program_path(repo_dir, python_program)
    if not os.path.exists(program_path):
        raise FileNotFoundError(
            f"Sweep program does not exist: {program_path}\n"
            "Add the training script or update the top-level `program:` in the sweep YAML."
        )

    with open(sweep_yaml, "r") as f:
        sweep = yaml.safe_load(f)

    args_fields = _program_args_fields(repo_dir, python_program)
    if not args_fields:
        raise ValueError(f"Could not find an Args dataclass in {program_path}")

    params = sweep.get("parameters", {})
    swept_keys = [name for name, spec in params.items() if spec.get("values") is not None]
    unsupported = sorted(name for name in swept_keys if name not in args_fields)
    if unsupported:
        joined = ", ".join(unsupported)
        raise ValueError(
            f"Sweep YAML contains parameters not accepted by {python_program}: {joined}\n"
            "Either add those Args fields to the training script or remove them from the YAML."
        )


def validate_slurm_available(dry_run: bool) -> None:
    if dry_run:
        return
    if shutil.which("sbatch") is None:
        raise RuntimeError(
            "`sbatch` was not found. Submit real sweeps from a Slurm login node, "
            "or pass `--dry_run` locally to only generate and validate commands."
        )

def _submit_sbatch(path: str, extra_args=None, script_args=None) -> str:
    """
    Submit an sbatch script and return the Slurm jobid.

    sbatch syntax: sbatch [options] <script> [script_args...]
    """
    cmd = ["sbatch"]
    if extra_args:
        cmd += extra_args
    cmd.append(path)  # script path MUST come before script args
    if script_args:
        cmd += script_args

    out = subprocess.check_output(cmd, text=True).strip()
    m = re.search(r"Submitted batch job (\d+)", out)
    if not m:
        raise RuntimeError(f"Could not parse sbatch output: {out}")
    return m.group(1)

def parse_yaml(sweep_yaml: str, key: str):
    with open(sweep_yaml, "r") as f:
        cfg = yaml.safe_load(f)

    if key in cfg:
        return cfg[key]

    params = cfg.get("parameters", {})
    if key not in params:
        raise KeyError(f"'{key}' not found as a top-level key or in parameters")

    values = params[key].get("values")
    if values is None:
        raise ValueError(f"Parameter '{key}' has no 'values:' field")

    # normalize scalar → single value
    if not isinstance(values, list):
        return values

    # return single value or list
    if len(values) == 1:
        return values[0]
    return values

def create_command_list(
    yaml_path: str,
    python_exe: str,
    python_program: str,
    wandb_group: str = None,
    repo_dir: str = "",
    default_log_dir: str | None = None,
    out_path: str = None,
    n_trials: Optional[int] = None,
    max_trials: int = 9999,
):
    # figure out output location
    yaml_no_ext = os.path.splitext(yaml_path)[0]
    if out_path is None:
        out_path = f"{yaml_no_ext}_commands.txt"

    with open(yaml_path, "r") as f:
        sweep = yaml.safe_load(f)

    params = sweep.get("parameters", {})

    keys = []
    values_lists = []

    # collect params that define a sweep
    for name, spec in params.items():
        vals = spec.get("values")
        if vals is not None:
            keys.append(name)
            values_lists.append(vals)

    commands = []
    constraints = sweep.get("constraints", [])

    # If the user uses poetry as the runner, ensure poetry can locate pyproject.toml
    # even when sbatch runs from a scratch working directory.
    python_exe_resolved = python_exe
    if python_exe.strip().startswith("poetry ") and "--directory" not in python_exe and "-C" not in python_exe:
        python_exe_resolved = python_exe.replace("poetry", f"poetry --directory {repo_dir}", 1)

    supports_wandb_group = _program_supports_field(repo_dir, python_program, "wandb_group")
    supports_config_path = _program_supports_field(repo_dir, python_program, "config_path")
    supports_log_dir = _program_supports_field(repo_dir, python_program, "log_dir")

    program_path = python_program
    if not os.path.isabs(program_path):
        program_path = os.path.join(repo_dir, program_path)

    def _format_arg(k, v) -> str | None:
        # tyro bool flags are --flag / --no-flag (not --flag True/False)
        if isinstance(v, bool):
            return f"--{k}" if v else f"--no-{k}"
        if v is None:
            return None
        # list/tuple args: pass as space-separated for tyro (e.g. --fixed-initial-state -0.5 0)
        if isinstance(v, (list, tuple)):
            return f"--{k} " + " ".join(shlex.quote(str(x)) for x in v)
        # quote scalar values so shell-special chars (e.g. | in ips_setting) are safe under eval
        return f"--{k} {shlex.quote(str(v))}"

    for combo in itertools.product(*values_lists):
        cfg = dict(zip(keys, combo))
        # build a full command string

        if violates_constraints(cfg, constraints):
            continue

        # If the target script supports `log_dir` and user didn't specify it in the YAML,
        # redirect tensorboard logs to scratch by default.
        if default_log_dir is not None and supports_log_dir and "log_dir" not in cfg:
            cfg["log_dir"] = default_log_dir

        parts = []
        for k, v in cfg.items():
            a = _format_arg(k, v)
            if a is not None:
                parts.append(a)
        args_str = " ".join(parts)
        cmd = f"{python_exe_resolved} {shlex.quote(program_path)} {args_str}"
        if wandb_group is not None and supports_wandb_group:
            cmd += f" --wandb_group {shlex.quote(wandb_group)}"
        if yaml_path and supports_config_path:
            cfg_path = yaml_path if os.path.isabs(yaml_path) else os.path.join(repo_dir, yaml_path)
            cmd += f" --config_path {shlex.quote(cfg_path)}"
        commands.append(cmd)

    # random search: n_trials (explicit) or max_trials cap; else full grid (shuffle for load balance)
    total = len(commands)
    sample_size = None
    if n_trials is not None and n_trials < total:
        sample_size = n_trials
    elif max_trials > 0 and total > max_trials:
        sample_size = max_trials
    if sample_size is not None:
        commands = random.sample(commands, sample_size)
        print(f"Random search: sampled {sample_size} configs from {total} total")
    else:
        random.shuffle(commands)

    ## figure out output location
    #yaml_no_ext = os.path.splitext(yaml_path)[0]
    #if out_path is None:
    #    out_path = f"{yaml_no_ext}_commands.txt"

    #with open(out_path, "w") as f:
    #    f.write("\n".join(commands))
    with open(out_path, "w") as f:
        for cmd in commands:
            f.write(cmd + "\n")

    print(f"Generated {len(commands)} commands → {out_path}")
    return out_path, len(commands)

def main():
    args = tyro.cli(Args)
    args.repo_dir = f"{os.getcwd()}"

    args.wandb_group = args.sweep_id = random_string()
    # Respect a user-provided --wandb_offline_dir. Always create a per-sweep subdir unless
    # the user already pointed directly at one.
    args.wandb_offline_dir = args.wandb_offline_dir.rstrip("/")
    if not os.path.basename(args.wandb_offline_dir).startswith("sweep_"):
        args.wandb_offline_dir = f"{args.wandb_offline_dir}/sweep_{args.sweep_id}"
    args.project = parse_yaml(args.sweep_yaml, "wandb_project_name")
    try:
        args.entity = parse_yaml(args.sweep_yaml, "wandb_entity")
    except KeyError:
        args.entity = ""
    args.program = parse_yaml(args.sweep_yaml, 'program')
    validate_sweep_config(args.repo_dir, args.sweep_yaml, args.program)
    validate_slurm_available(args.dry_run)

    # Optional email notification config from YAML (or overridden by CLI)
    try:
        if not args.mail_user:
            args.mail_user = parse_yaml(args.sweep_yaml, "mail_user")
    except KeyError:
        pass
    try:
        if args.mail_type == "BEGIN,END,FAIL":
            args.mail_type = parse_yaml(args.sweep_yaml, "mail_type")
    except KeyError:
        pass

    sync_mail_directives = ""
    if args.mail_user:
        sync_mail_directives = (
            f"#SBATCH --mail-type={args.mail_type}\n"
            f"#SBATCH --mail-user={args.mail_user}\n"
        )
    account_directive = f"#SBATCH --account={args.account}\n" if args.account else ""
    gres_directive = f"#SBATCH --gres={args.gres}\n" if args.gres else ""
    gpus_per_node_directive = f"#SBATCH --gpus-per-node={args.gpus_per_node}\n" if args.gpus_per_node else ""
    agent_target = f"{args.entity}/{args.project}/{args.sweep_id}"

    # Redirect all per-sweep artifacts to scratch by default.
    args.out_dir = args.out_dir.rstrip("/")
    if not os.path.basename(args.out_dir).startswith("sweep_"):
        args.out_dir = f"{args.out_dir}/sweep_{args.sweep_id}"

    args.tensorboard_dir = args.tensorboard_dir.rstrip("/")
    if not os.path.basename(args.tensorboard_dir).startswith("sweep_"):
        args.tensorboard_dir = f"{args.tensorboard_dir}/sweep_{args.sweep_id}"

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.tensorboard_dir, exist_ok=True)
    # Use a per-sweep command file in a dedicated folder (outside sweep_configs)
    # so queued/running sweeps are immutable even if the same YAML is edited and
    # submitted again.
    commands_dir = os.path.join(args.repo_dir, "sweep_commands")
    os.makedirs(commands_dir, exist_ok=True)
    sweep_yaml_stem = os.path.splitext(os.path.basename(args.sweep_yaml))[0]
    cmd_out_path = os.path.join(commands_dir, f"{sweep_yaml_stem}_commands_{args.sweep_id}.txt")
    cmd_text_path, total_jobs = create_command_list(
        args.sweep_yaml,
        args.python_exe,
        args.program,
        args.wandb_group,
        repo_dir=args.repo_dir,
        default_log_dir=args.tensorboard_dir,
        out_path=cmd_out_path,
        n_trials=args.n_trials,
        max_trials=args.max_trials,
    )
    cmd_text_path_abs = cmd_text_path if os.path.isabs(cmd_text_path) else os.path.join(args.repo_dir, cmd_text_path)
    print(f"Total jobs from {args.sweep_yaml}: {total_jobs}")
    if args.dry_run:
        return

    array_tasks = (total_jobs + args.jobs_per_agent - 1) // args.jobs_per_agent  # ceil
    array_spec = f"1-{array_tasks}"
    if args.max_parallel_jobs > 0:
        array_spec += f"%{args.max_parallel_jobs}"
    quoted_project = shlex.quote(args.project)
    safe_project_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.project).strip("_") or "wandb_project"
    job_sync_block = f"""  # try to sync once, with jitter before all runs in this job
  sleep $((RANDOM % 300))   # 0-5 min random delay
  
  job_sync_ok=0
  shopt -s nullglob
  for rdir in "$WANDB_DIR"/wandb/offline-run-*; do
    [ -d "$rdir" ] || continue
  
    # jitter before each run sync (small)
    sleep $((RANDOM % 30))   # 0–30 seconds to dephase per-run syncs
  
    echo "[job-sync] syncing $rdir ..." >&2
    if wandb sync --project {quoted_project} "$rdir" 2>&1; then
      touch "$rdir/.synced"
      job_sync_ok=1
    else
      echo "[job-sync] failed to sync $rdir, will leave for central syncer" >&2
    fi
  done
  shopt -u nullglob
  
  if [ "$job_sync_ok" -eq 0 ]; then
    echo "[job-sync] no successful per-job sync; central syncer will handle this JOB/TASK/cfg" >&2
  fi
"""
    sbatch_path = os.path.join(args.repo_dir, f"run_sweep_{safe_project_slug}_{args.sweep_id}.sbatch")
    walltime_hours = args.hours if args.hours > 0 else int(12 * args.jobs_per_agent)

    sbatch = """#!/bin/bash
#SBATCH -o /dev/null
#SBATCH -e {out_dir}/%A_%a.err
#SBATCH --requeue
#SBATCH --time={hours}:00:00
#SBATCH --partition={partition}
{account_directive}{gres_directive}{gpus_per_node_directive}#SBATCH --array={array_spec}
#SBATCH --mem={mem}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1

set -euo pipefail

# Define defaults
: "${{SLURM_JOB_ID:=nojob}}"
: "${{SLURM_ARRAY_JOB_ID:=${{SLURM_JOB_ID}}}}"
: "${{SLURM_ARRAY_TASK_ID:=0}}"
: "${{SLURM_RESTART_COUNT:=0}}"

JOB="${{SLURM_ARRAY_JOB_ID}}"
TASK="${{SLURM_ARRAY_TASK_ID}}"
RESTART="${{SLURM_RESTART_COUNT}}"

export PYTHONPATH="{repo_dir}:${{PYTHONPATH:-}}"
cd {repo_dir}

# Conda env activation
source {conda_sh}
conda activate {conda_env}

# Offline mode so runs never block on network
export WANDB_MODE=offline

CMD_FILE="{cmd_file_abs}"
JOBS_PER_TASK={jobs_per_task}
NUM_COMMANDS={total_jobs}

mkdir -p {out_dir}
mkdir -p {wandb_offline_dir}
mkdir -p {tensorboard_dir}

# SLURM_ARRAY_TASK_ID is 1-based; convert to 0-based
TASK_ZERO=$((TASK - 1))
START_IDX=$(( TASK_ZERO * JOBS_PER_TASK ))
END_IDX=$(( START_IDX + JOBS_PER_TASK - 1 ))

echo "JOB=$JOB TASK=$TASK handling commands [$START_IDX, $END_IDX] out of $NUM_COMMANDS"

for IDX in $(seq $START_IDX $END_IDX); do
  if [ "$IDX" -ge "$NUM_COMMANDS" ]; then
    echo "IDX $IDX >= NUM_COMMANDS $NUM_COMMANDS, stopping."
    break
  fi

  # line number in the file is 1-based
  LINE_NO=$((IDX + 1))
  CMD=$(sed -n "${{LINE_NO}}p" "$CMD_FILE")

  echo "Running IDX=$IDX LINE=$LINE_NO: $CMD"

  export WANDB_DIR={wandb_offline_dir}/${{JOB}}_${{TASK}}_cfg${{IDX}}
  export WANDB_RUN_SUFFIX=${{JOB}}_${{TASK}}_cfg${{IDX}}
  mkdir -p "$WANDB_DIR"

  # Each line already starts with "{python_exe} ..."
  eval "$CMD" 2>&1 | tee {out_dir}/${{JOB}}_${{TASK}}_cfg${{IDX}}.out
 
{job_sync_block}

done
""".format(
    out_dir=args.out_dir,
    repo_dir=args.repo_dir,
    wandb_offline_dir=args.wandb_offline_dir,
    tensorboard_dir=args.tensorboard_dir,
    conda_sh=args.conda_sh,
    conda_env=args.conda_env,
    python_exe=args.python_exe,
    sweep_id=args.sweep_id,
    array_spec=array_spec,
    jobs_per_task=args.jobs_per_agent,
    hours=walltime_hours,
    cmd_file_abs=cmd_text_path_abs,
    total_jobs=total_jobs,
    project=args.project,
    entity=args.entity,
    partition=args.partition,
    account_directive=account_directive,
    gres_directive=gres_directive,
    gpus_per_node_directive=gpus_per_node_directive,
    mem=args.mem,
    job_sync_block=job_sync_block
)

    with open(sbatch_path, "w") as f:
        f.write(sbatch)
    os.chmod(sbatch_path, 0o755)

    # --------- 
    cwd = os.getcwd()
    sync_path = os.path.join(args.repo_dir, f"sync_wandb_{safe_project_slug}_{args.sweep_id}.sbatch")
    sync_sbatch = """#!/bin/bash
#SBATCH -o {out_dir}/wandb_sync_%j.out
#SBATCH -e {out_dir}/wandb_sync_%j.err
#SBATCH --time=48:00:00
#SBATCH --partition={partition}
{account_directive}#SBATCH --mem={sync_mem}
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
{sync_mail_directives}

set -euo pipefail

# Conda env activation
source {conda_sh}
conda activate {conda_env}

ARRAY_JOBID="${{1:-}}"
if [[ -z "$ARRAY_JOBID" ]]; then
  echo "ERROR: ARRAY_JOBID not provided" >&2
  exit 1
fi

SYNC_DIR="{wandb_offline_dir}"
echo "[syncer] Watching array job $ARRAY_JOBID" >&2
echo "[syncer] Sync dir: wandb/${{SYNC_DIR#*wandb/}}" >&2
mkdir -p "$SYNC_DIR"

# Track which Slurm job steps we've already processed
declare -A SEEN_JOBS=()
counter=0

sync_finished () {{
  mapfile -t completed_jobs < <(
    sacct -j "$ARRAY_JOBID" \
      --format=JobID,State,ExitCode \
      --parsable2 --noheader 2>/dev/null |
    awk -F'|' '$1 !~ /\\./ && $2=="COMPLETED" && $3=="0:0"{{print $1}}'
  )

  # 2) For each newly completed job, sync its cfg runs
  {{
    for jid in "${{completed_jobs[@]}}"; do
      [[ -z "$jid" ]] && continue

      # Skip if we've already processed this job_id_task
      if [[ -n "${{SEEN_JOBS[$jid]:-}}" ]]; then
        continue
      fi
      SEEN_JOBS[$jid]=1
      counter=$((counter + 1))

      if (( counter % 100 == 0 )); then
        echo "[syncer] processed $counter completed jobs so far" >&2
      fi

      echo "[syncer] processing completed job $jid" >&2

      shopt -s nullglob
      for wandb_file in "$SYNC_DIR"/${{jid}}_cfg*/wandb/offline-run-*/run-*.wandb; do
        [[ -e "$wandb_file" ]] || continue
        offline_dir="$(dirname "$wandb_file")"

        [[ -e "$offline_dir/.synced" ]] && continue

        echo "[syncer] enqueue sync: $offline_dir" >&2
        echo "$offline_dir"
      done
      shopt -u nullglob
    done
  }} | xargs -r -n 1 -P {max_parallel_sync} bash -c '
    d="$1"
    sleep $((RANDOM % 10))   # jitter 0–9 sec
    wandb sync --project {quoted_project} "$d" 2>&1 &&
      touch "$d/.synced" || true
  ' _
}}

# Force sync *everything*, ignoring previously synced flags/renaming
#sync_final () {{
#  find "$SYNC_DIR" -type f -name 'run-*.wandb' -print0 | \
#    xargs -0 -n 1 -P 1 uv --cache-dir /tmp/uv-cache run wandb sync --ignore || true
#}}
sync_final () {{
  find "$SYNC_DIR" -type f -name 'run-*.wandb' -print0 | \
    xargs -0 -n 1 -P {max_parallel_sync} bash -c '
      d="$1"
      sleep $((RANDOM % 10))   # optional jitter
      wandb sync --ignore --project {quoted_project} "$d" 2>&1 || true
    ' _
}}

while [[ -n "$(squeue -j "$ARRAY_JOBID" -h 2>/dev/null)" ]]; do
  echo "[syncer] $(date) syncing partial and finished runs..." >&2
  sync_finished
  echo >&2
  echo >&2
  sleep 30 
done
sleep 30

echo "[syncer] $(date) final force sync of all runs..." >&2
# Call the new function for final, comprehensive synchronization
sync_finished
sync_final
echo "[syncer] done" >&2
""".format(cwd=cwd, 
           out_dir=args.out_dir,
           entity=args.entity,
           project=args.project,
           quoted_project=quoted_project,
           sweep_id=args.sweep_id,
           max_parallel_sync=args.max_parallel_sync,
           wandb_offline_dir=args.wandb_offline_dir,
           conda_sh=args.conda_sh,
           conda_env=args.conda_env,
           sync_mem=args.sync_mem,
           sync_mail_directives=sync_mail_directives,
           account_directive=account_directive,
           partition=args.partition
           )

    with open(sync_path, "w") as f:
        f.write(sync_sbatch)
    os.chmod(sync_path, 0o755)

    if args.no_syncer:
        array_jobid = _submit_sbatch(sbatch_path)
        print(f"Submitted array job: {array_jobid} (no syncer)")
        return

    array_jobid = _submit_sbatch(
        sbatch_path ,
        extra_args=['--hold']                        
    )
    print(f"Submitted array job: {array_jobid}")
    
    time.sleep(5)
    p = sync_jobid = _submit_sbatch(
        sync_path,
        script_args=[array_jobid],  # <-- goes AFTER sync_path
    )
    print(f"Submitted syncer job: {sync_jobid} (depends on {array_jobid})")

    subprocess.run(
        ["scontrol", "update", f"JobId={array_jobid}", f"Dependency=after:{sync_jobid}"],
        check=True,
    )
    print(f"Added a dependency that syncer={sync_jobid} has to run before JobId={array_jobid}")
   
    subprocess.run(
        ["scontrol", "release", f"{array_jobid}"],
        check=True,
    )
    print(f"Release JobId={array_jobid} Hold")

  

if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, KeyError, RuntimeError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
