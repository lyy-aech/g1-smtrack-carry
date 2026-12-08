# G1-SMTrack-Carry · 双臂搬箱

这个项目在 MuJoCo 中训练 Unitree G1 完成一次连续搬箱动作。机器人依次接近、抓取、抬起和搬运箱子，到达目标位置后放下并松手。训练同时跟踪机器人姿态和箱体运动，并记录双手与箱子的接触情况。

## 两种搬运任务

| 任务 | 参考动作 | 训练方式 |
| --- | --- | --- |
| 四步搬箱 | 50 Hz，930 帧 | 从头训练。配置包含四步搬运轨迹，以及箱体在重置时随参考动作移动的帧区间。[任务配置](dataset/carry/v4_lipm_4step/carry.json) |
| 短距离前向搬箱 | 50 Hz，896 帧 | 从兼容的 SuperMimic Lift 检查点初始化策略和世界模型，再学习向前搬运和放置。[任务配置](dataset/carry/short_forward/carry.json) |

每套配置都附有对应的 `motion.npz`。配置中的 `phases` 给出六个阶段的帧区间，`placement_goal` 指定箱子放下时的目标位置和朝向。[搬箱任务实现](src/mjlab_g1/tasks/smtrack/carry_cfg.py)

## 运行四步搬箱

在装有 `uv` 的 Linux 机器上克隆仓库，安装锁定版本的依赖，然后检查参考动作、50 Hz 控制周期和采样配置。

```bash
git clone https://github.com/lyy-aech/g1-smtrack-carry.git
cd g1-smtrack-carry
uv sync --frozen
bash scripts/start_carry_v4_scratch.sh --check
```

在配有 CUDA 的工作站上，以下命令启动 4096 个并行环境，训练 8000 次迭代，每 1000 次保存一次检查点。

```bash
PYTHONPATH=src MUJOCO_GL=disable .venv/bin/python src/mjlab_g1/scripts/train_track.py \
  G1-SMTrack-Carry --learner supermimic \
  --carry-config dataset/carry/v4_lipm_4step/carry.json --carry-monitor \
  --device cuda:0 --seed 0 --num-envs 4096 --max-iterations 8000 --save-interval 1000
```

短距离任务可通过 `INIT_CHECKPOINT=/path/to/lift.pt bash scripts/start_short_carry.sh --check` 检查配置。两个 Shell 启动脚本的正式训练模式使用实验室调度工具 `trainreg`，上面的 Python 命令可在独立工作站直接运行。

## 参考来源

我参考了 [shuayyy/humanoid-amp-ppo](https://github.com/shuayyy/humanoid-amp-ppo) 的 G1 动作跟踪与抬箱实现，在此基础上加入了六阶段搬箱任务、两套搬运参考轨迹，以及搬运过程的接触监测和评估。
