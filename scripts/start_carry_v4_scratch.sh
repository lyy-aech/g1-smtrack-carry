#!/usr/bin/env bash
set -euo pipefail

project=$(cd "$(dirname "$0")/.." && pwd)
config="${CARRY_CONFIG:-$project/dataset/carry/v4_lipm_4step/carry.json}"
runs="${RUNS_DIR:-$project/logs/v4_lipm_4step}"
python="${PYTHON_BIN:-$project/.venv/bin/python}"
task=G1-SMTrack-Carry
num_envs=4096
iterations=8000
save_interval=1000
seed=0

if (( $# > 1 )) || [[ $# == 1 && $1 != --check && ! $1 =~ ^[0-9]+$ ]]; then
  printf 'Usage: %s [--check | GPU index]\n' "$0" >&2
  exit 2
fi
cd "$project"
test -x "$python"
test -s "$config"
git diff --check

mkdir -p "$runs/cache/warp" "$runs/cache/xdg" "$runs/cache/torchinductor" "$runs/cache/triton"
export PYTHONPATH="$project/src" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=disable
export WARP_CACHE_PATH="$runs/cache/warp" XDG_CACHE_HOME="$runs/cache/xdg"
export TORCHINDUCTOR_CACHE_DIR="$runs/cache/torchinductor" TRITON_CACHE_DIR="$runs/cache/triton"
motion=$(python3 -c 'import json, sys; from pathlib import Path; p=Path(sys.argv[1]); print((p.parent / json.loads(p.read_text())["motion_file"]).resolve(strict=True))' "$config")

if [[ $# == 1 && $1 == --check ]]; then
  "$python" -B - "$config" <<'PY'
import json
import math
import sys
from pathlib import Path
from mjlab_g1.scripts.train_track import parse_args
from mjlab_g1.scripts.carry_monitor import add_carry_monitor_sensors
from mjlab_g1.tasks.smtrack import make_env_cfg

config = sys.argv[1]
args = parse_args(["G1-SMTrack-Carry", "--learner", "supermimic", "--carry-config", config,
                   "--carry-monitor"])
assert args.init_checkpoint is None
cfg = make_env_cfg(args.task, carry_config=args.carry_config)
add_carry_monitor_sensors(cfg)
data = json.loads(Path(config).read_text())
cmd_cfg = cfg.commands["motion"]
assert cmd_cfg.sampling_mode == "adaptive"
assert math.isclose(cmd_cfg.adaptive_uniform_mix, 0.5)
assert tuple(cmd_cfg.hold_bounds) == tuple(data["box_follow_bounds"])
assert math.isclose(cfg.sim.mujoco.timestep * cfg.decimation, 0.020)
print(
    f"CHECK_OK: v4_lipm_4step from-scratch, 50 Hz, adaptive(mix=0.5), "
    f"box_follow_bounds={cmd_cfg.hold_bounds}, no init_checkpoint"
)
PY
  exit 0
fi

command -v trainreg >/dev/null
if [[ ! -t 0 ]]; then
  printf '%s\n' 'Open this launcher in an interactive tmux pane for the trainreg prompt.' >&2
  exit 2
fi

if [[ $# == 1 ]]; then
  gpu="$1"
else
  inventory=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits)
  gpu=$(printf '%s\n' "$inventory" | sort -t , -k2,2nr -k3,3n | awk -F, 'NR == 1 { print $1 }')
fi
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
test -n "$uuid"

output=$(mktemp -d "$runs/$(date +%Y%m%d_%H%M%S)_seed$seed.XXXXXX")
nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,driver_version,memory.free --format=csv > "$output/gpu.csv"
sha256sum "$config" "$motion" uv.lock > "$output/input_sha256.txt"
git status --short --branch > "$output/git_status.txt"
git diff HEAD --binary > "$output/tracked_changes.patch"
git ls-files --others --exclude-standard -z -- src scripts |
  tar -czf "$output/added_source.tar.gz" --null -T -
python3 - "$output" "$(git rev-parse HEAD)" "$num_envs" "$iterations" "$seed" "$save_interval" "$config" <<'PY'
import json
import sys
from pathlib import Path

out, commit, envs, iterations, seed, save, config = sys.argv[1:]
info = {
    "task": "G1-SMTrack-Carry",
    "learner": "supermimic",
    "purpose": "From-scratch training on v4_lipm_4step balanced carry reference with full-clip adaptive sampling",
    "repository_commit": commit,
    "num_envs": int(envs),
    "max_iterations": int(iterations),
    "seed": int(seed),
    "save_interval": int(save),
    "gpu_count": 1,
    "carry_monitor": True,
    "carry_config": config,
    "initial_checkpoint": None,
}
(Path(out) / "registration.json").write_text(json.dumps(info, indent=2) + "\n")
PY

command=("$python" -B -u "$project/src/mjlab_g1/scripts/train_track.py" "$task"
  --learner supermimic --carry-config "$config" --carry-monitor
  --device cuda:0 --seed "$seed" --num-envs "$num_envs" --max-iterations "$iterations"
  --save-interval "$save_interval" --log-root "$output/checkpoints" --run-name v4_lipm_4step_scratch)
{
  printf '%s\n' '#!/usr/bin/env bash' 'set -euo pipefail'
  printf 'cd %q\n' "$project"
  printf 'export CUDA_VISIBLE_DEVICES=%q PYTHONPATH=%q PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=disable\n' "$uuid" "$PYTHONPATH"
  printf 'export WARP_CACHE_PATH=%q XDG_CACHE_HOME=%q TORCHINDUCTOR_CACHE_DIR=%q TRITON_CACHE_DIR=%q\n' \
    "$WARP_CACHE_PATH" "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
  printf 'date -Is > %q\n' "$output/started_at"
  printf '%q ' "${command[@]}"
  printf '2>&1 | tee %q\n' "$output/train.log"
} > "$output/command.sh"

printf 'Run directory %s\nGPU %s (%s)\n' "$output" "$gpu" "$uuid"
status=0
trainreg --metadata "$output/registration.json" run -- bash "$output/command.sh" || status=$?
date -Is > "$output/finished_at"
printf '%s\n' "$status" > "$output/trainreg_exit_code"
exit "$status"
