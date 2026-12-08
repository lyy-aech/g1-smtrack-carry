#!/usr/bin/env bash
set -euo pipefail

project=$(cd "$(dirname "$0")/.." && pwd)
config="${CARRY_CONFIG:-$project/dataset/carry/short_forward/carry.json}"
runs="${RUNS_DIR:-$project/logs/short_forward}"
python="${PYTHON_BIN:-$project/.venv/bin/python}"
checkpoint="${INIT_CHECKPOINT:?Set INIT_CHECKPOINT to a SuperMimic G1-SMTrack-Lift checkpoint}"
task=G1-SMTrack-Carry
num_envs=1024
iterations=2000
save_interval=500
seed=0

if (( $# > 1 )) || [[ $# == 1 && $1 != --check && ! $1 =~ ^[0-9]+$ ]]; then
  printf 'Usage: %s [--check | GPU index]\n' "$0" >&2
  exit 2
fi
cd "$project"
test -x "$python"
test -s "$config"
test -s "$checkpoint"
git diff --check

export PYTHONPATH="$project/src" PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=disable
export WARP_CACHE_PATH="$runs/cache/warp" XDG_CACHE_HOME="$runs/cache/xdg"
export TORCHINDUCTOR_CACHE_DIR="$runs/cache/torchinductor" TRITON_CACHE_DIR="$runs/cache/triton"
motion=$(python3 -c 'import json, sys; from pathlib import Path; p=Path(sys.argv[1]); print((p.parent / json.loads(p.read_text())["motion_file"]).resolve(strict=True))' "$config")

if [[ $# == 1 && $1 == --check ]]; then
  "$python" -B - "$config" "$checkpoint" <<'PY'
import json
import math
import sys
from pathlib import Path
from mjlab_g1.scripts.train_track import parse_args
from mjlab_g1.scripts.carry_monitor import add_carry_monitor_sensors
from mjlab_g1.tasks.smtrack import make_env_cfg

config, checkpoint = sys.argv[1:]
args = parse_args(["G1-SMTrack-Carry", "--learner", "supermimic", "--carry-config", config,
                   "--carry-monitor", "--init-checkpoint", checkpoint])
cfg = make_env_cfg(args.task, carry_config=args.carry_config)
add_carry_monitor_sensors(cfg)
data = json.loads(Path(config).read_text())
_, place_start = data["phases"]["Carry"]
assert data["start_frames"]["grounded"] == [0]
assert all(k in data["start_frames"]["held"] for k in range(place_start - 14, place_start))
assert math.isclose(cfg.sim.mujoco.timestep * cfg.decimation, .020)
print("CHECK_OK: Carry config, 50 Hz, late held starts, contact monitor, checkpoint path")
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
sha256sum "$config" "$motion" "$checkpoint" uv.lock > "$output/input_sha256.txt"
git status --short --branch > "$output/git_status.txt"
git diff HEAD --binary > "$output/tracked_changes.patch"
git ls-files --others --exclude-standard -z -- src scripts |
  tar -czf "$output/added_source.tar.gz" --null -T -
python3 - "$output" "$(git rev-parse HEAD)" "$num_envs" "$iterations" "$seed" "$save_interval" "$checkpoint" "$config" <<'PY'
import json
import sys
from pathlib import Path

out, commit, envs, iterations, seed, save, checkpoint, config = sys.argv[1:]
info = {
    "task": "G1-SMTrack-Carry",
    "learner": "supermimic",
    "purpose": "Short forward box carry and placement from the community lift baseline",
    "repository_commit": commit,
    "num_envs": int(envs),
    "max_iterations": int(iterations),
    "seed": int(seed),
    "save_interval": int(save),
    "gpu_count": 1,
    "carry_monitor": True,
    "carry_config": config,
    "initial_checkpoint": checkpoint,
    "initial_checkpoint_components": ["actor", "world_model"],
}
(Path(out) / "registration.json").write_text(json.dumps(info, indent=2) + "\n")
PY

command=("$python" -B -u "$project/src/mjlab_g1/scripts/train_track.py" "$task"
  --learner supermimic --carry-config "$config" --carry-monitor --init-checkpoint "$checkpoint"
  --device cuda:0 --seed "$seed" --num-envs "$num_envs" --max-iterations "$iterations"
  --save-interval "$save_interval" --log-root "$output/checkpoints" --run-name short_forward_carry)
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
