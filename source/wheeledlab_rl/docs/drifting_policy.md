# Experimenting with the updated MuSHR drift policy

This note is for someone who already knows (or is learning) the WheeledLab drift env and wants to **reuse or extend the recurrent / robustness work on branch `urvi`**. It describes what actually changed in code, **why**, and which knobs to turn next. It is not a full Isaac Lab tutorial; start with the repo root `README.md` and [the RL config README](README.md) if you need the run-config tree.

The original RSS drift MDP (track geometry, rewards, curriculum, terminations, 2WD MuSHR) is still the training problem. The work here is almost entirely **policy architecture, observations, friction randomization, and eval tooling**.

---

## What you should *not* expect to find

If you open `mushr_drift_env_cfg.py` looking for a new reward or a “drift phase” observation: **those were discussed in `CHANGES_ANALYSIS.md` but were not landed.** That file is a wishlist / critique of the original MDP, not a changelog of this branch.

On this branch:

- Resets still zero root velocity (`reset_root_state_along_track`).
- Rewards are still progress, speed-to-target, side-slip, turn energy, cross-track, termination penalty, plus curriculum on slip / counter-steer / term penalty.
- Recurrent training uses the **same** `DriftRewardsCfg`, `DriftEventsRandomCfg` (except friction ranges), `DriftCurriculumCfg`, and `DriftTerminationsCfg`.

So if the car still “won’t enter drift” or “holds speed too hard,” that is the original reward design, not something the recurrent wrapper silently fixed.

---

## Why these changes (the research story)

Drifting is **history-dependent**: slip angle, throttle, and steer interact over tens of steps, and the same pose/vel snapshot can belong to entering, holding, or exiting a slide. A feedforward MLP only sees the current observation (plus `last_action` if you include it). An LSTM (`ActorCriticRecurrent` in RSL-RL) can keep a hidden state across the 128-step PPO rollout, which is the intended inductive bias.

Training also injects **Gaussian noise** on policy observations (`enable_corruption = True` on the actor group). That is meant to look a bit more like onboard sensing. A critic that sees the same noisy vector can make value estimates noisier and credit assignment worse. The **asymmetric critic** (clean pose/vel, no `last_action`) is only used at train time to stabilize PPO; at deploy you still run the noisy policy observations.

Contact is the other half of the story. Wheel friction is randomized at **startup** per env. The range was shifted **up** (see below) so training sits in a slightly grippier band, then **playback / adaptation tests** drop or raise friction to see whether the policy still looks like a drift or falls over. That is “robustness to a held-out contact parameter,” not online adaptation.

---

## Change 1: Recurrent env + gym id + Hydra run

**Files**

- `source/wheeledlab_tasks/wheeledlab_tasks/drifting/mushr_drift_env_cfg.py` — `MushrDriftRecurrentRLEnvCfg`
- `source/wheeledlab_tasks/wheeledlab_tasks/drifting/recurrent_policy_cfg.py` — `RecurrentDriftObsCfg`
- `source/wheeledlab_tasks/wheeledlab_tasks/drifting/config/agents/mushr/rsl_rl_recurrent_cfg.py` — `RecurrentPPORunnerCfg`
- `source/wheeledlab_tasks/wheeledlab_tasks/__init__.py` — gym id `Isaac-MushrDriftRecurrentRL-v0`
- `source/wheeledlab_rl/wheeledlab_rl/configs/runs/recurrent_run_configs.py` — `RSS_DRIFT_RECURRENT_CONFIG`

**What it does**

`MushrDriftRecurrentRLEnvCfg` subclasses `MushrDriftRLEnvCfg` and only replaces `observations`. After `super().__post_init__()`, it sets `observations.policy.enable_corruption = True` so the recurrent actor is trained with the same noise switch as the baseline drift env.

The runner config is a copy of the MLP PPO settings (`[64, 64]`, entropy `0.005`, lr `0.001`, 128 steps per env, clip `0.2`, …) except:

- `policy.class_name = "ActorCriticRecurrent"`
- `experiment_name = "ppo_mushr_recurrent"`

Hydra run `RSS_DRIFT_RECURRENT_CONFIG` points `task_name` at `Isaac-MushrDriftRecurrentRL-v0` and still asks for `rsl_rl_cfg_entry_point`, which now resolves to `RecurrentPPORunnerCfg`.

**Train**

```bash
python source/wheeledlab_rl/scripts/train_rl.py --headless -r RSS_DRIFT_RECURRENT_CONFIG
```

MLP baseline is unchanged:

```bash
python source/wheeledlab_rl/scripts/train_rl.py --headless -r RSS_DRIFT_CONFIG
```

**If you experiment:** keep MLP vs LSTM on the **same** env MDP and same seeds if you want a fair architecture ablation. Do not mix in reward edits in the same run unless you are explicitly studying that.

---

## Change 2: Critic observation group (feedforward *and* recurrent)

**File:** `source/wheeledlab_tasks/wheeledlab_tasks/common/observations.py` (`BlindObsCfg`)

The baseline drift env uses `BlindObsCfg`. Previously it only had a **policy** group. A **critic** group was added:

| Group | Terms | Noise |
|--------|--------|--------|
| Policy | world pos, Euler xyz, base lin/ang vel, last action | Gaussian on pose/vel; last action clipped to `[-1, 1]` |
| Critic | world pos, Euler xyz, base lin/ang vel | none; **no last action** |

`RecurrentDriftObsCfg` mirrors that split (same noise stds: pos `0.1`, Euler `0.1`, lin vel `0.5`, ang vel `0.4`). So both gym tasks now train **asymmetric actor–critic** even if you never use the LSTM.

**If you experiment:** if you add a privileged term (true slip, wheel speeds, friction bucket id), put it on the **critic only** unless you also have that sensor at deploy. If you add history stacking on the actor, you are competing with the LSTM—document which one you meant to use.

---

## Change 3: Wheel friction randomization band

**File:** `mushr_drift_env_cfg.py`, `DriftEventsRandomCfg.change_wheel_friction`

| | Static / dynamic friction range |
|--|----------------------------------|
| Original RSS | `(0.3, 0.5)` |
| This branch | `(0.5, 0.7)` |

This is `mdp.randomize_rigid_body_material` on `.*wheel_link` at **startup** (`num_buckets=20`, `make_consistent=True`). It is not resampled every episode.

**Why:** the lower band was very slippery; the higher band still randomizes contact but is closer to a carpet-like material on the ground plane (`static_friction=1.1` / `dynamic_friction=1.0` on terrain, combine mode multiply). If your policy “only works in sim at train friction,” use playback `--friction` rather than editing this first.

**If you experiment:** this is one of the highest-leverage MDP knobs that *did* change. Sweep the range independently of architecture. Log the actual sampled friction if you need plots vs μ.

---

## Change 4: Eval, playback, and plots

Training W&B logs **returns**, not per-timestep slip/speed/steer. To get paper-style figures you need a **rollout file**.

**Playback** (`source/wheeledlab_rl/scripts/play_policy.py`)

- `-p <run_dir>` loads `run_config.pkl` + checkpoint under `models/`
- `-sd` writes `<play_name>-rollouts.pt` (`observations`, `actions`)
- `--friction <float>` calls `set_friction` after env init (overrides materials for that play)
- `--video` records mp4 into the run’s `playback/` folder

**Plots** (`source/wheeledlab_rl/scripts/analyze_rollouts.py`)

- Slip angle (deg), speed, throttle/steer vs time for high-slip windows
- Optional XY track colored by speed with rectangles on drift segments
- Positions are smoothed because policy obs include injected noise

**Friction comparison** (`compare_friction_performance.py`) aggregates smoothness / action stats across `*friction*.pt` files.

**Batch two-friction test:** `source/wheeledlab_rl/scripts/run_adaptation_test.py` (uses `wheeledlab_rl.utils.adaptation_test`).

**If you experiment:** always save rollouts with a name that includes architecture, seed, and friction (`rec_s40_mu0.40`). Compare the same checkpoint at train-like μ vs a held-out μ before claiming “adaptation.”

---

## Change 5: Entropy / seed sweeps (baseline task)

Scripts at repo root (`run_parallel.sh`, `run_all.sh`) launch many `train_rl.py` jobs. They are **not** a second env:

- `run_parallel.sh` — `RSS_DRIFT_CONFIG`, `agent.algorithm.entropy_coef` in `{0.03, 0.04, 0.05}`, seeds `{40, 50, 60}`
- `run_all.sh` — `RSS_DRIFT_RECURRENT_CONFIG`, seeds `{40, 50, 60}` (entropy left at config default `0.005`)

Default PPO entropy in both `MushrPPORunnerCfg` and `RecurrentPPORunnerCfg` is still **0.005**. Higher entropy was an **override** to see if more exploration helps aggressive steer/throttle.

You can do the same without the bash wrappers:

```bash
python source/wheeledlab_rl/scripts/train_rl.py --headless -r RSS_DRIFT_CONFIG \
  agent.seed=40 agent.algorithm.entropy_coef=0.02
```

**If you experiment:** entropy is cheap to sweep; keep `num_envs` and reward weights fixed. Watch whether higher entropy increases slip or just makes the car leave the track (`term_pens` is huge).

---

## Change 6: W&B entity

`train_rl.py` no longer hardcodes `entity="thanandnow-university-of-washington"`. Runs go to whatever entity your `wandb login` uses, project `WheeledLab` unless you override `train.log.wandb_project`.

---

## Suggested experiment order (if you are continuing this line)

1. **Sanity:** one recurrent and one MLP run, same seed, default entropy, W&B return curves.
2. **Friction:** play both checkpoints at μ in `{0.4, 0.5, 0.6, 0.7}` and plot slip/speed; do not retune rewards yet.
3. **Entropy:** only if the policy is too timid or too noisy; compare crash rate, not just return.
4. **Obs ablations:** drop `last_action` from the actor; add critic-only wheel speeds; try history_length on MLP instead of LSTM.
5. **MDP (only after architecture is stable):** reset with forward speed, phase-aware `vel_dist`, initial `tlgr` weight — those are the gaps in `CHANGES_ANALYSIS.md`.

---

## Pitfalls

- Recurrent gym register has **no** `play_env_cfg_entry_point`. Playback still uses the training env cfg from `run_config.pkl` unless you pass `--task`.
- `ClipAction` wraps the env in train and play; actions in rollouts are in **[-1, 1]**, then scaled by `actions.throttle_steer.scale = (MAX_SPEED, 0.488)` inside the env.
- `run_all.sh` / `run_parallel.sh` contain a leftover `DATA_DIR` from another project; ignore it for drift.
- Large `auto/log_*.txt` files were stripped from git; use W&B or local logs for numbers.

---

## Results (fill from W&B)

This repo does not store training tables. Record here (or in the W&B report) after a sweep:

| Run | Config | Seed | entropy_coef | Notes |
|-----|--------|------|--------------|--------|
| | `RSS_DRIFT_CONFIG` / `RSS_DRIFT_RECURRENT_CONFIG` | | | |

Qualitative: whether slip windows appear on the oval; behavior when `--friction` is below the train range `(0.5, 0.7)`.
