"""Entraînement PPO end-to-end rl_robot (reprise auto, PLR, EMA, Critic Warmup)."""

import argparse
from collections import deque
import copy
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from Env import (
    Env, PHYSICS_CONFIG, STATE_DIM, ACTION_DIM,
    configure_curriculum_level, configure_jump_finetune_level,
    configure_stage1_level, configure_stage2_level, configure_stage3_level,
    configure_stage5_level, configure_stage6_level,
)
from Models import RobotPolicy
from Eval import evaluate_policy, score_policy


def _fmt_dur(sec):
    sec = max(0, int(sec))
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h}h{m:02d}m" if h > 0 else f"{m:02d}m{s:02d}s"


def _progress_bar(frac, width=22):
    frac = max(0.0, min(1.0, float(frac)))
    filled = int(round(frac * width))
    if filled >= width:
        return "=" * width
    return "=" * max(0, filled - 1) + ">" + "." * max(0, width - filled)


def _get_git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=BASE_DIR, text=True).strip()
    except Exception:
        return "unknown"


def _sample_episode_level(cur_level, rng, max_level=5):
    """70 % niveau courant, 20 % révision niveaux inférieurs, 10 % aperçu niveau suivant."""
    L = int(np.clip(cur_level, 0, max_level))
    u = float(rng.random())
    if L > 0 and u < 0.20:
        return int(rng.integers(0, L))
    if L < max_level and u >= 0.90:
        return L + 1
    return L


_CFG_KEYS = (
    "default_terrain_mode",
    "enable_obstacles",
    "randomize_obstacles",
    "num_obstacles",
    "spacing_range",
    "box_h_range",
    "box_w_range",
    "gap_range",
    "rough_amp",
    "step_h_range",
    "enable_perturbations",
    "_train_family",
    "_curriculum_level",
)


def _snapshot_cfg(env):
    return {k: getattr(env, k) for k in _CFG_KEYS}


def _apply_cfg(env, cfg):
    for k, v in cfg.items():
        setattr(env, k, v)
    env.terrain_mode = env.default_terrain_mode


def _worker_fn(conn, seed, max_steps, init_level, curriculum_mode="standard", envs_per_worker=1, plr_prob=0.0):
    torch.set_num_threads(1)
    np.random.seed(seed)
    n_sub = max(1, int(envs_per_worker))
    ep_rngs = [np.random.default_rng(seed + 1000 + j * 97) for j in range(n_sub)]
    if curriculum_mode == "jump_finetune":
        max_level = 3
        cfg_fn = configure_jump_finetune_level
    elif curriculum_mode == "stage1":
        max_level = 3
        cfg_fn = configure_stage1_level
    elif curriculum_mode == "stage2":
        max_level = 0
        cfg_fn = configure_stage2_level
    elif curriculum_mode == "stage3":
        max_level = 0
        cfg_fn = configure_stage3_level
    elif curriculum_mode == "stage5":
        max_level = 0
        cfg_fn = configure_stage5_level
    elif curriculum_mode == "stage6":
        max_level = 0
        cfg_fn = configure_stage6_level
    else:
        max_level = 5
        cfg_fn = configure_curriculum_level
    cur_level = int(np.clip(init_level, 0, max_level))
    envs = [Env(render_mode=False, max_steps=max_steps, terrain_mode="flat", enable_obstacles=False) for _ in range(n_sub)]
    plr_prob = float(plr_prob)
    failed_pool = deque(maxlen=96)
    cur_meta = [None] * n_sub

    def reset_one(j):
        if plr_prob > 0.0 and failed_pool and float(ep_rngs[j].random()) < plr_prob:
            idx = int(ep_rngs[j].integers(0, len(failed_pool)))
            cfg, ep_seed = failed_pool[idx]
            del failed_pool[idx]
            _apply_cfg(envs[j], cfg)
            cur_meta[j] = (cfg, ep_seed)
            return envs[j].reset(randomize=True, seed=ep_seed)
        ep_lvl = _sample_episode_level(cur_level, ep_rngs[j], max_level=max_level)
        cfg_fn(envs[j], ep_lvl, ep_rngs[j])
        ep_seed = int(ep_rngs[j].integers(1_000_000, 2**31 - 1))
        cur_meta[j] = (_snapshot_cfg(envs[j]), ep_seed)
        return envs[j].reset(randomize=True, seed=ep_seed)

    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                obs_list = [reset_one(j) for j in range(n_sub)]
                conn.send(np.stack(obs_list, axis=0).astype(np.float32))
            elif cmd == "set_level":
                cur_level = int(np.clip(data, 0, max_level))
                conn.send(cur_level)
            elif cmd == "step":
                obs_list, rew_list, done_list, info_list = [], [], [], []
                for j in range(n_sub):
                    env = envs[j]
                    obs, rew, done = env.step(data[j])
                    info = dict(env.last_info)
                    if done:
                        info["ep_dx"] = float(env.torso.position.x - env.start_x) if env.torso else 0.0
                        info["ep_x"] = float(env.torso.position.x) if env.torso else 400.0
                        info["ep_boxes"] = int(env.cleared_count)
                        info["ep_clean_boxes"] = int(env.clean_cleared_count)
                        info["ep_landed"] = int(env.landed_count)
                        info["ep_stairs"] = int(env.stairs_cleared_count)
                        info["ep_head_hits"] = int(env.chassis_box_hits)
                        info["ep_shin_wall_hits"] = int(env.shin_wall_hits)
                        info["ep_has_obstacles"] = bool(len(env.obstacle_positions) > 0)
                        info["ep_survived"] = bool(not env.last_fallen and not env.last_stuck and not env.last_head_grind)
                        info["ep_level"] = int(env._curriculum_level)
                        if (not info["ep_survived"]) and plr_prob > 0.0 and cur_meta[j] is not None:
                            if all(m[1] != cur_meta[j][1] for m in failed_pool):
                                failed_pool.append(cur_meta[j])
                        obs = reset_one(j)
                    obs_list.append(obs)
                    rew_list.append(float(rew))
                    done_list.append(bool(done))
                    info_list.append(info)
                conn.send((np.stack(obs_list, axis=0).astype(np.float32), rew_list, done_list, info_list))
            elif cmd == "close":
                for env in envs:
                    env.close()
                conn.close()
                break
    except EOFError:
        for env in envs:
            env.close()


class SubprocVecEnv:
    def __init__(self, num_envs=12, max_steps=2400, base_seed=10000, init_level=0, curriculum_mode="standard", envs_per_worker=1, plr_prob=0.0):
        self.num_workers = int(num_envs)
        self.envs_per_worker = max(1, int(envs_per_worker))
        self.num_envs = self.num_workers * self.envs_per_worker
        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_workers)])
        self.procs = []
        for i, wr in enumerate(self.work_remotes):
            p = ctx.Process(
                target=_worker_fn,
                args=(wr, base_seed + i * 173, max_steps, init_level, curriculum_mode, self.envs_per_worker, float(plr_prob)),
                daemon=True,
            )
            p.start()
            wr.close()
            self.procs.append(p)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.concatenate([r.recv() for r in self.remotes], axis=0).astype(np.float32)

    def set_curriculum_level(self, level):
        for r in self.remotes:
            r.send(("set_level", int(level)))
        for r in self.remotes:
            r.recv()

    def step(self, actions):
        epw = self.envs_per_worker
        for i, r in enumerate(self.remotes):
            r.send(("step", actions[i * epw : (i + 1) * epw]))
        obs_chunks, rew_all, done_all, infos_all = [], [], [], []
        for r in self.remotes:
            o, rw, dn, infs = r.recv()
            obs_chunks.append(o)
            rew_all.extend(rw)
            done_all.extend(dn)
            infos_all.extend(infs)
        return (
            np.concatenate(obs_chunks, axis=0).astype(np.float32),
            np.array(rew_all, dtype=np.float32),
            np.array(done_all, dtype=np.float32),
            infos_all,
        )

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()


def save_checkpoint(policy, path, meta_extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "arch": "robot_e2e",
        "state_dim": int(policy.state_dim),
        "action_dim": int(policy.action_dim),
        "hidden_dims": list(getattr(policy, "hidden_dims", (256, 256, 128))),
        "physics_config": PHYSICS_CONFIG,
        "git_commit": _get_git_commit(),
        "state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
    }
    if meta_extra:
        payload.update(meta_extra)
    torch.save(payload, path)
    meta_path = os.path.splitext(path)[0] + ".json"
    meta = {k: v for k, v in payload.items() if k not in ("state_dict", "best_state", "ema_state", "opt_state")}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)


def train_robot(args):
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    save_dir = args.save_dir or os.path.join(BASE_DIR, "models")
    os.makedirs(save_dir, exist_ok=True)
    save_path = args.save_path or os.path.join(save_dir, "policy.pth")
    last_path = os.path.splitext(save_path)[0] + "_last.pth"
    snap_2m_path = os.path.splitext(save_path)[0] + "_2m.pth"
    snap_4m_path = os.path.splitext(save_path)[0] + "_4m.pth"
    hist_path = os.path.splitext(save_path)[0] + "_history.json"
    prog_path = os.path.join(save_dir, "progress.json")

    hidden_dims = tuple(int(v.strip()) for v in str(args.hidden_dims).split(",") if v.strip())
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    num_workers = int(args.num_envs)
    if num_workers >= 4:
        torch.set_num_threads(2)

    policy = RobotPolicy(state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_dims=hidden_dims)
    optimizer = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    envs_per_worker = max(1, int(args.envs_per_worker))
    num_envs = num_workers * envs_per_worker
    steps_per_env = args.steps_per_env
    batch_size = num_envs * steps_per_env
    num_updates = max(1, args.total_steps // batch_size)

    curriculum_mode = args.curriculum_mode
    max_level = 0 if curriculum_mode in ("stage2", "stage3", "stage5", "stage6") else (3 if curriculum_mode in ("jump_finetune", "stage1") else 5)
    start_update = 1
    curriculum_level = int(np.clip(args.start_level, 0, max_level))
    updates_on_level = 0
    history = []
    best_score = None
    best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
    best_eval = None
    snap_2m_saved = False
    snap_4m_saved = False
    elapsed_prev = 0.0
    cur_lr = float(args.lr)
    obs_norm_frozen = bool(args.freeze_norm_frac <= 0.0)
    ema_state = None

    resume_path = last_path if (args.resume == "auto") else args.resume
    if resume_path and os.path.exists(resume_path):
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        policy.load_compatible_state_dict(ckpt["state_dict"])
        policy.to("cpu")
        if "opt_state" in ckpt:
            optimizer.load_state_dict(ckpt["opt_state"])
            for state in optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(device)
        start_update = int(ckpt.get("update", 0)) + 1
        curriculum_level = int(np.clip(ckpt.get("curriculum_level", curriculum_level), 0, max_level))
        updates_on_level = int(ckpt.get("updates_on_level", 0))
        best_score = tuple(ckpt["best_score"]) if ckpt.get("best_score") is not None else None
        if "best_state" in ckpt:
            best_state = ckpt["best_state"]
        if ckpt.get("ema_state") is not None:
            ema_state = {k: v.detach().cpu().clone() for k, v in ckpt["ema_state"].items()}
        best_eval = ckpt.get("val_eval")
        snap_2m_saved = bool(ckpt.get("snap_2m_saved", False))
        snap_4m_saved = bool(ckpt.get("snap_4m_saved", False))
        elapsed_prev = float(ckpt.get("elapsed_sec", 0.0))
        obs_norm_frozen = bool(ckpt.get("obs_norm_frozen", False))
        cur_lr = float(ckpt.get("cur_lr", args.lr))
        if os.path.exists(hist_path):
            with open(hist_path, "r") as f:
                history = json.load(f)
        print(
            f"[Resume] Reprise depuis {resume_path} à MàJ {start_update}/{num_updates} "
            f"| Mode={curriculum_mode} Lvl={curriculum_level}/{max_level} dev={device} | temps cumulé {_fmt_dur(elapsed_prev)}",
            flush=True,
        )
    elif args.init_from and os.path.exists(args.init_from):
        ckpt_init = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd_init = ckpt_init["state_dict"] if (isinstance(ckpt_init, dict) and "state_dict" in ckpt_init) else ckpt_init
        exp_from = policy.load_compatible_state_dict(sd_init)
        with torch.no_grad():
            if args.init_log_std is not None or args.init_log_std_max is not None:
                lo_s = float(args.init_log_std) if args.init_log_std is not None else policy.LOG_STD_MIN
                hi_s = float(args.init_log_std_max) if args.init_log_std_max is not None else -0.25
                policy.actor_log_std.clamp_(min=lo_s, max=hi_s)
                std_note = f"log_std in [{lo_s:.2f}, {hi_s:.2f}]"
            else:
                policy.actor_log_std.clamp_(max=-0.35)
                std_note = "log_std<= -0.35"
        policy.to("cpu")
        if exp_from is not None:
            print(f"[Init-From] {args.init_from} chargé (zero-init {exp_from}D -> {STATE_DIM}D, {std_note})", flush=True)
        else:
            print(f"[Init-From] {args.init_from} chargé ({STATE_DIM}D exact, {std_note})", flush=True)
        best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

    if args.ema_decay > 0.0 and ema_state is None:
        ema_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

    if curriculum_mode == "jump_finetune":
        lvl_dx_thresholds = [900.0, 1000.0, 1100.0]
        lvl_clean_reqs = [0.85, 1.0, 1.1]
        lvl_clean_rate_reqs = [0.75, 0.75, 0.70]
        lvl_surv_reqs = [0.60, 0.55, 0.45]
        fallback_fracs = [0.50, 0.75, 0.90]
    elif curriculum_mode == "stage1":
        lvl_dx_thresholds = [1200.0, 1400.0, 1800.0]
        lvl_clean_reqs = [0.8, 1.0, 1.5]
        lvl_clean_rate_reqs = [0.55, 0.55, 0.55]
        lvl_surv_reqs = [0.65, 0.55, 0.50]
        fallback_fracs = [0.18, 0.42, 0.68]
    else:
        lvl_dx_thresholds = [2600.0, 2200.0, 1900.0, 1600.0, 1400.0]
        lvl_clean_reqs = [0.0, 0.0, 0.0, 0.0, 0.0]
        lvl_clean_rate_reqs = [0.0, 0.0, 0.0, 0.0, 0.0]
        lvl_surv_reqs = [0.70, 0.55, 0.45, 0.35, 0.30]
        fallback_fracs = [0.10, 0.22, 0.36, 0.50, 0.65]
    lvl_hist = deque(maxlen=48)

    if start_update == 1 and args.eval_every > 0 and args.eval_suite != "none":
        ev0 = evaluate_policy(policy, suite=args.eval_suite, workers=args.workers, label="robot@0")
        best_score = score_policy(ev0)
        best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}

    if args.ema_decay > 0.0 and ema_state is None:
        ema_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
        best_eval = ev0
        save_checkpoint(
            policy, save_path,
            meta_extra={
                "cli_args": vars(args), "seed": args.seed, "update": 0, "steps": 0,
                "curriculum_mode": curriculum_mode, "curriculum_level": curriculum_level,
                "obs_norm_frozen": obs_norm_frozen,
                "val_eval": {k: v for k, v in ev0.items() if k != "episodes"},
            },
        )
        history.append({"update": 0, "steps": 0, "curriculum_level": curriculum_level, "val_eval": {k: v for k, v in ev0.items() if k != "episodes"}})

    vec_env = SubprocVecEnv(
        num_envs=num_workers, max_steps=args.max_ep_steps,
        base_seed=max(10000, args.seed * 100), init_level=curriculum_level,
        curriculum_mode=curriculum_mode, envs_per_worker=envs_per_worker,
        plr_prob=args.plr_prob,
    )
    obs_buf = torch.zeros((steps_per_env, num_envs, STATE_DIM), dtype=torch.float32)
    act_buf = torch.zeros((steps_per_env, num_envs, ACTION_DIM), dtype=torch.float32)
    lp_buf = torch.zeros((steps_per_env, num_envs), dtype=torch.float32)
    rew_buf = torch.zeros((steps_per_env, num_envs), dtype=torch.float32)
    done_buf = torch.zeros((steps_per_env, num_envs), dtype=torch.float32)
    val_buf = torch.zeros((steps_per_env, num_envs), dtype=torch.float32)

    print(
        f"\n=== [Train END-TO-END] {num_updates} MàJ ({num_updates * batch_size:,} pas) | "
        f"rollout=cpu update={device} arch={hidden_dims} envs={num_workers}x{envs_per_worker}={num_envs} | "
        f"lr={args.lr} sched={args.lr_schedule} adaptive_kl={args.adaptive_kl} plr={args.plr_prob} warmup={args.critic_warmup} ema={args.ema_decay} ent={args.ent_coef_start}->{args.ent_coef_end} gamma={args.gamma} Lvl0={curriculum_level} ===",
        flush=True,
    )
    t_start = time.time()
    start_steps = (start_update - 1) * batch_size

    try:
        next_obs = torch.as_tensor(vec_env.reset(), dtype=torch.float32)
        next_done = torch.zeros(num_envs, dtype=torch.float32)
        ep_dx_win = deque(maxlen=40)
        ep_box_win = deque(maxlen=40)
        ep_clean_win = deque(maxlen=40)
        ep_land_win = deque(maxlen=40)
        ep_st_win = deque(maxlen=40)
        ep_hd_win = deque(maxlen=40)
        ep_sw_win = deque(maxlen=40)

        for update in range(start_update, num_updates + 1):
            frac = 1.0 - (update - 1.0) / max(1, num_updates)
            prog = (update - 1.0) / max(1, num_updates)
            if not obs_norm_frozen and args.freeze_norm_frac < 1.0 and prog >= args.freeze_norm_frac:
                obs_norm_frozen = True
                print(f"  [ObsNorm] Normaliseur gelé à MàJ {update}/{num_updates} ({100*prog:.0f}%)", flush=True)
            if not args.adaptive_kl:
                if args.lr_schedule == "cosine":
                    cur_lr = float(args.min_lr) + 0.5 * (float(args.lr) - float(args.min_lr)) * (1.0 + math.cos(math.pi * prog))
                else:
                    cur_lr = max(3e-5, args.lr * (0.10 + 0.90 * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            cur_ent = args.ent_coef_end + (args.ent_coef_start - args.ent_coef_end) * frac

            policy.eval()
            update_norm_now = not obs_norm_frozen
            for step in range(steps_per_env):
                obs_buf[step] = next_obs
                done_buf[step] = next_done
                with torch.no_grad():
                    u, lp, _, v = policy.get_action_and_value(next_obs, deterministic=False, update_norm=update_norm_now)
                act_buf[step] = u
                lp_buf[step] = lp
                val_buf[step] = v

                o_np, r_np, d_np, infos = vec_env.step(u.numpy())
                rew_buf[step] = torch.as_tensor(r_np, dtype=torch.float32)
                next_obs = torch.as_tensor(o_np, dtype=torch.float32)
                next_done = torch.as_tensor(d_np, dtype=torch.float32)
                for inf in infos:
                    if "ep_dx" in inf:
                        ep_dx_win.append(inf["ep_dx"])
                        ep_box_win.append(inf["ep_boxes"])
                        ep_clean_win.append(inf.get("ep_clean_boxes", 0))
                        ep_land_win.append(inf["ep_landed"])
                        ep_st_win.append(inf["ep_stairs"])
                        ep_hd_win.append(inf.get("ep_head_hits", 0))
                        ep_sw_win.append(inf.get("ep_shin_wall_hits", 0))
                        if inf.get("ep_level", -1) == curriculum_level:
                            lvl_hist.append(
                                (
                                    float(inf["ep_dx"]),
                                    1.0 if inf.get("ep_survived") else 0.0,
                                    float(inf.get("ep_clean_boxes", 0)),
                                    float(inf.get("ep_boxes", 0)),
                                    bool(inf.get("ep_has_obstacles", False)),
                                )
                            )

            with torch.no_grad():
                _, _, _, next_val = policy.get_action_and_value(next_obs, deterministic=False, update_norm=False)
                adv_buf = torch.zeros_like(rew_buf)
                last_gae = 0.0
                for t in reversed(range(steps_per_env)):
                    nnt = 1.0 - (next_done if t == steps_per_env - 1 else done_buf[t + 1])
                    nv = next_val if t == steps_per_env - 1 else val_buf[t + 1]
                    delta = rew_buf[t] + args.gamma * nv * nnt - val_buf[t]
                    last_gae = delta + args.gamma * args.gae_lambda * nnt * last_gae
                    adv_buf[t] = last_gae
                ret_buf = adv_buf + val_buf

            b_obs = obs_buf.reshape(-1, STATE_DIM).to(device)
            b_act = act_buf.reshape(-1, ACTION_DIM).to(device)
            b_lp = lp_buf.reshape(-1).to(device)
            b_adv = adv_buf.reshape(-1).to(device)
            b_ret = ret_buf.reshape(-1).to(device)
            b_val = val_buf.reshape(-1).to(device)

            if device.type == "cuda":
                policy.to(device)
            mb_size = min(args.minibatch_size, batch_size)
            v_losses, pg_losses, ents, kls = [], [], [], []
            policy.train()
            stop_early = False
            in_critic_warmup = bool(args.critic_warmup > 0 and update <= args.critic_warmup)

            for _epoch in range(args.epochs):
                perm = torch.randperm(batch_size, device=device)
                for start in range(0, batch_size, mb_size):
                    mb = perm[start : start + mb_size]
                    new_lp, ent, new_val, pre_reg = policy.evaluate_actions(b_obs[mb], b_act[mb])
                    v_clipped = b_val[mb] + torch.clamp(new_val - b_val[mb], -args.clip_coef, args.clip_coef)
                    v_loss = 0.5 * torch.max((new_val - b_ret[mb]) ** 2, (v_clipped - b_ret[mb]) ** 2).mean()
                    ent_m = ent.mean()

                    if in_critic_warmup:
                        loss = args.vf_coef * v_loss
                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                        optimizer.step()

                        pg_losses.append(0.0)
                        v_losses.append(float(v_loss.item()))
                        ents.append(float(ent_m.item()))
                        kls.append(0.0)
                        continue

                    log_ratio = new_lp - b_lp[mb]
                    ratio = log_ratio.exp()
                    with torch.no_grad():
                        approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                        kls.append(float(approx_kl))

                    mb_adv = b_adv[mb]
                    if mb_adv.numel() > 1:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg1, pg2).mean()
                    loss = pg_loss - cur_ent * ent_m + args.vf_coef * v_loss + 1e-4 * pre_reg.mean()

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    ents.append(float(ent_m.item()))

                    if args.target_kl > 0.0 and approx_kl > 1.5 * args.target_kl:
                        stop_early = True
                        break
                if stop_early:
                    break

            if device.type == "cuda":
                policy.to("cpu")

            if ema_state is not None and not in_critic_warmup:
                d_ema = float(args.ema_decay)
                with torch.no_grad():
                    cur_sd = policy.state_dict()
                    for k, v in cur_sd.items():
                        if v.is_floating_point():
                            ema_state[k].mul_(d_ema).add_(v.detach().cpu(), alpha=1.0 - d_ema)
                        else:
                            ema_state[k].copy_(v.detach().cpu())

            mean_kl_upd = float(np.mean(kls)) if kls else 0.0
            if args.adaptive_kl and args.target_kl > 0.0:
                min_lr = min(1.5e-5, float(args.lr) * 0.25)
                max_lr = min(2e-4, float(args.lr) * 2.0) if float(args.lr) < 1.5e-4 else max(5e-4, float(args.lr) * 2.0)
                if mean_kl_upd > 1.5 * args.target_kl:
                    cur_lr = max(min_lr, cur_lr * 0.80)
                elif mean_kl_upd < 0.5 * args.target_kl:
                    cur_lr = min(max_lr, cur_lr * 1.10)

            # Promotion automatique du curriculum progressif
            updates_on_level += 1
            promoted = False
            if curriculum_level < max_level:
                obs_eps = [x for x in lvl_hist if x[4]]
                obs_clean_mean = float(np.mean([x[2] for x in obs_eps])) if obs_eps else 0.0
                obs_clean_sum = float(sum(x[2] for x in obs_eps))
                obs_box_sum = float(sum(x[3] for x in obs_eps))
                clean_rate = (obs_clean_sum / max(1.0, obs_box_sum)) if obs_eps else 0.0

                if curriculum_mode == "jump_finetune":
                    cond_perf = (
                        updates_on_level >= 24
                        and len(lvl_hist) >= 16
                        and len(obs_eps) >= 10
                        and float(np.mean([x[0] for x in lvl_hist])) >= lvl_dx_thresholds[curriculum_level]
                        and float(np.mean([x[1] for x in lvl_hist])) >= lvl_surv_reqs[curriculum_level]
                        and obs_clean_mean >= lvl_clean_reqs[curriculum_level]
                        and clean_rate >= lvl_clean_rate_reqs[curriculum_level]
                    )
                    cond_fallback = (
                        update >= int(round(fallback_fracs[curriculum_level] * num_updates))
                        and num_updates >= 20
                        and len(obs_eps) >= 10
                        and clean_rate >= 0.50
                    )
                elif curriculum_mode == "stage1":
                    obs_box_mean = (obs_box_sum / max(1, len(obs_eps))) if obs_eps else 0.0
                    min_fb_box = 0.5 if curriculum_level == 0 else (0.7 if curriculum_level == 1 else 0.0)
                    cond_perf = (
                        updates_on_level >= 15
                        and len(lvl_hist) >= 16
                        and len(obs_eps) >= 10
                        and float(np.mean([x[0] for x in lvl_hist])) >= lvl_dx_thresholds[curriculum_level]
                        and float(np.mean([x[1] for x in lvl_hist])) >= lvl_surv_reqs[curriculum_level]
                        and obs_clean_mean >= lvl_clean_reqs[curriculum_level]
                        and clean_rate >= lvl_clean_rate_reqs[curriculum_level]
                    )
                    cond_fallback = (
                        update >= int(round(fallback_fracs[curriculum_level] * num_updates))
                        and num_updates >= 20
                        and len(obs_eps) >= 10
                        and obs_box_mean >= min_fb_box
                    )
                else:
                    cond_perf = (
                        updates_on_level >= 24
                        and len(lvl_hist) >= 16
                        and float(np.mean([x[0] for x in lvl_hist])) >= lvl_dx_thresholds[curriculum_level]
                        and float(np.mean([x[1] for x in lvl_hist])) >= lvl_surv_reqs[curriculum_level]
                        and float(np.mean([x[2] for x in lvl_hist])) >= lvl_clean_reqs[curriculum_level]
                    )
                    cond_fallback = (update >= int(round(fallback_fracs[curriculum_level] * num_updates))) and (num_updates >= 20)
                if cond_perf or cond_fallback:
                    reason = "perf" if cond_perf else "calendrier"
                    old_l = curriculum_level
                    curriculum_level += 1
                    updates_on_level = 0
                    lvl_hist.clear()
                    vec_env.set_curriculum_level(curriculum_level)
                    promoted = True
                    print(
                        f"  [Curriculum:{curriculum_mode}] Promotion niveau {old_l} -> {curriculum_level} "
                        f"({reason}, MàJ {update}, clean_rate={100*clean_rate:.0f}%)",
                        flush=True,
                    )

            cur_steps = update * batch_size
            elapsed_run = time.time() - t_start
            elapsed_tot = elapsed_prev + elapsed_run
            sps = max(1e-3, (cur_steps - start_steps) / max(1e-3, elapsed_run))
            rem_steps = max(0, num_updates * batch_size - cur_steps)
            eta = rem_steps / sps
            pct = 100.0 * update / num_updates
            mean_rew = float(rew_buf.mean().item())
            mean_dx = float(np.mean(ep_dx_win)) if ep_dx_win else 0.0
            mean_box = float(np.mean(ep_box_win)) if ep_box_win else 0.0
            mean_cln = float(np.mean(ep_clean_win)) if ep_clean_win else 0.0
            mean_lnd = float(np.mean(ep_land_win)) if ep_land_win else 0.0
            mean_st = float(np.mean(ep_st_win)) if ep_st_win else 0.0
            mean_hd = float(np.mean(ep_hd_win)) if ep_hd_win else 0.0
            mean_sw = float(np.mean(ep_sw_win)) if ep_sw_win else 0.0
            mean_kl = float(np.mean(kls)) if kls else 0.0
            mean_vl = float(np.mean(v_losses)) if v_losses else 0.0

            bar = _progress_bar(update / num_updates)
            print(
                f"[{bar}] {pct:5.1f}% | MàJ {update:3d}/{num_updates} ({cur_steps:,}/{num_updates * batch_size:,}) | "
                f"t={_fmt_dur(elapsed_tot)} ETA={_fmt_dur(eta)} ({sps:.0f} sps) | Lvl={curriculum_level}/{max_level} | "
                f"r={mean_rew:+.3f} dx={mean_dx:4.0f} box={mean_box:.2f} cln={mean_cln:.2f} hd={mean_hd:.1f} sw={mean_sw:.1f} st={mean_st:.2f} | kl={mean_kl:.4f}",
                flush=True,
            )

            rec = {
                "update": int(update),
                "steps": int(cur_steps),
                "curriculum_level": int(curriculum_level),
                "promoted": bool(promoted),
                "mean_rew": mean_rew,
                "mean_dx": mean_dx,
                "mean_boxes": mean_box,
                "mean_clean_boxes": mean_cln,
                "mean_landed": mean_lnd,
                "mean_head_hits": mean_hd,
                "mean_shin_wall_hits": mean_sw,
                "mean_stairs": mean_st,
                "v_loss": mean_vl,
                "kl": mean_kl,
                "lr": float(cur_lr),
                "ent_coef": float(cur_ent),
                "elapsed_sec": float(elapsed_tot),
            }

            if (not snap_2m_saved) and (args.total_steps >= 3_000_000) and (cur_steps >= 2_000_000):
                ev_2m = evaluate_policy(policy, suite=args.eval_suite, workers=args.workers, label=f"robot_2m@{update}")
                save_checkpoint(
                    policy, snap_2m_path,
                    meta_extra={"cli_args": vars(args), "seed": args.seed, "update": update, "steps": cur_steps, "curriculum_level": curriculum_level, "val_eval": {k: v for k, v in ev_2m.items() if k != "episodes"}},
                )
                snap_2m_saved = True

            if (not snap_4m_saved) and (args.total_steps >= 5_000_000) and (cur_steps >= 4_000_000):
                ev_4m = evaluate_policy(policy, suite=args.eval_suite, workers=args.workers, label=f"robot_4m@{update}")
                save_checkpoint(
                    policy, snap_4m_path,
                    meta_extra={"cli_args": vars(args), "seed": args.seed, "update": update, "steps": cur_steps, "curriculum_level": curriculum_level, "val_eval": {k: v for k, v in ev_4m.items() if k != "episodes"}},
                )
                snap_4m_saved = True

            if args.eval_every > 0 and args.eval_suite != "none" and (update % args.eval_every == 0 or update == num_updates):
                ev = evaluate_policy(policy, suite=args.eval_suite, workers=args.workers, label=f"robot@{update}")
                sc = score_policy(ev)
                rec["val_eval"] = {k: v for k, v in ev.items() if k != "episodes"}
                if args.save_high_surv_dir and int(ev.get("overall_survived", 0)) >= int(args.save_high_surv_min):
                    surv_live = int(ev.get("overall_survived", 0))
                    os.makedirs(args.save_high_surv_dir, exist_ok=True)
                    save_checkpoint(
                        policy,
                        os.path.join(args.save_high_surv_dir, f"u{update:03d}_live_s{surv_live}.pth"),
                        meta_extra={
                            "cli_args": vars(args), "seed": args.seed, "update": update, "steps": cur_steps,
                            "curriculum_level": curriculum_level, "obs_norm_frozen": obs_norm_frozen,
                            "cur_lr": float(cur_lr), "is_ema": False,
                            "val_eval": {k: v for k, v in ev.items() if k != "episodes"},
                        },
                    )
                if best_score is None or sc > best_score:
                    best_score = sc
                    best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
                    best_eval = ev
                    save_checkpoint(
                        policy, save_path,
                        meta_extra={
                            "cli_args": vars(args), "seed": args.seed, "update": update, "steps": cur_steps,
                            "curriculum_level": curriculum_level,
                            "obs_norm_frozen": obs_norm_frozen,
                            "cur_lr": float(cur_lr),
                            "is_ema": False,
                            "val_eval": {k: v for k, v in ev.items() if k != "episodes"},
                        },
                    )
                if ema_state is not None and update > args.critic_warmup:
                    ema_pol = RobotPolicy(state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_dims=hidden_dims)
                    ema_pol.load_state_dict(ema_state)
                    ema_pol.eval()
                    ev_ema = evaluate_policy(ema_pol, suite=args.eval_suite, workers=args.workers, label=f"robot_ema@{update}")
                    sc_ema = score_policy(ev_ema)
                    rec["val_eval_ema"] = {k: v for k, v in ev_ema.items() if k != "episodes"}
                    if args.save_high_surv_dir and int(ev_ema.get("overall_survived", 0)) >= int(args.save_high_surv_min):
                        surv_ema = int(ev_ema.get("overall_survived", 0))
                        os.makedirs(args.save_high_surv_dir, exist_ok=True)
                        save_checkpoint(
                            ema_pol,
                            os.path.join(args.save_high_surv_dir, f"u{update:03d}_ema_s{surv_ema}.pth"),
                            meta_extra={
                                "cli_args": vars(args), "seed": args.seed, "update": update, "steps": cur_steps,
                                "curriculum_level": curriculum_level, "obs_norm_frozen": obs_norm_frozen,
                                "cur_lr": float(cur_lr), "is_ema": True,
                                "val_eval": {k: v for k, v in ev_ema.items() if k != "episodes"},
                            },
                        )
                    if best_score is None or sc_ema > best_score:
                        best_score = sc_ema
                        best_state = {k: v.detach().cpu().clone() for k, v in ema_pol.state_dict().items()}
                        best_eval = ev_ema
                        save_checkpoint(
                            ema_pol, save_path,
                            meta_extra={
                                "cli_args": vars(args), "seed": args.seed, "update": update, "steps": cur_steps,
                                "curriculum_level": curriculum_level,
                                "obs_norm_frozen": obs_norm_frozen,
                                "cur_lr": float(cur_lr),
                                "is_ema": True,
                                "val_eval": {k: v for k, v in ev_ema.items() if k != "episodes"},
                            },
                        )

            history.append(rec)
            with open(hist_path, "w") as f:
                json.dump(history, f, indent=2)

            with open(prog_path, "w") as f:
                json.dump(
                    {
                        "update": int(update),
                        "num_updates": int(num_updates),
                        "pct": round(pct, 1),
                        "steps": int(cur_steps),
                        "total_steps": int(num_updates * batch_size),
                        "curriculum_level": int(curriculum_level),
                        "elapsed": _fmt_dur(elapsed_tot),
                        "eta": _fmt_dur(eta),
                        "sps": round(sps, 1),
                        "best_score": round(best_score[0], 2) if best_score else None,
                        "mean_dx": round(mean_dx, 1),
                        "rollout_boxes": round(mean_box, 3),
                        "rollout_clean_boxes": round(mean_cln, 3),
                        "rollout_head_hits": round(mean_hd, 2),
                        "rollout_shin_wall_hits": round(mean_sw, 2),
                        "rollout_landed": round(mean_lnd, 3),
                    },
                    f,
                    indent=2,
                )

            save_checkpoint(
                policy, last_path,
                meta_extra={
                    "cli_args": vars(args),
                    "seed": args.seed,
                    "update": int(update),
                    "steps": int(cur_steps),
                    "curriculum_level": int(curriculum_level),
                    "updates_on_level": int(updates_on_level),
                    "best_score": list(best_score) if best_score else None,
                    "best_state": best_state,
                    "ema_state": ema_state,
                    "opt_state": optimizer.state_dict(),
                    "elapsed_sec": float(elapsed_tot),
                    "snap_2m_saved": bool(snap_2m_saved),
                    "snap_4m_saved": bool(snap_4m_saved),
                    "obs_norm_frozen": bool(obs_norm_frozen),
                    "cur_lr": float(cur_lr),
                    "val_eval": {k: v for k, v in best_eval.items() if k != "episodes"} if best_eval else None,
                },
            )

        if ema_state is not None:
            ema_last_path = os.path.splitext(save_path)[0] + "_ema_last.pth"
            ema_pol = RobotPolicy(state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_dims=hidden_dims)
            ema_pol.load_state_dict(ema_state)
            ema_pol.eval()
            save_checkpoint(
                ema_pol, ema_last_path,
                meta_extra={
                    "cli_args": vars(args), "seed": args.seed, "update": int(num_updates),
                    "steps": int(num_updates * batch_size), "curriculum_level": curriculum_level,
                    "obs_norm_frozen": obs_norm_frozen, "is_ema": True,
                },
            )
            print(f"[EMA] Dernière EMA sauvegardée : {ema_last_path}", flush=True)

        print(f"\n[Terminé] Meilleur modèle : {save_path} | Historique : {hist_path}", flush=True)
    finally:
        vec_env.close()


def main():
    parser = argparse.ArgumentParser(description="Entraînement PPO end-to-end du robot")
    parser.add_argument("--total-steps", type=int, default=6000000)
    parser.add_argument("--num-envs", type=int, default=12)
    parser.add_argument("--envs-per-worker", type=int, default=1)
    parser.add_argument("--steps-per-env", type=int, default=512)
    parser.add_argument("--max-ep-steps", type=int, default=2400)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--hidden-dims", type=str, default="256,256,128")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-schedule", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--min-lr", type=float, default=4e-6)
    parser.add_argument("--adaptive-kl", action="store_true")
    parser.add_argument("--plr-prob", type=float, default=0.0)
    parser.add_argument("--critic-warmup", type=int, default=0)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--freeze-norm-frac", type=float, default=0.70)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef-start", type=float, default=0.008)
    parser.add_argument("--ent-coef-end", type=float, default=0.001)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=0.025)
    parser.add_argument("--eval-every", type=int, default=24)
    parser.add_argument("--eval-suite", type=str, default="val42", choices=["val42", "val52", "val82", "val102", "test100", "smoke", "none"])
    parser.add_argument("--start-level", type=int, default=0)
    parser.add_argument("--curriculum-mode", type=str, default="standard", choices=["standard", "jump_finetune", "stage1", "stage2", "stage3", "stage5", "stage6"])
    parser.add_argument("--save-high-surv-dir", type=str, default=None)
    parser.add_argument("--save-high-surv-min", type=int, default=80)
    parser.add_argument("--init-from", type=str, default=None, help="Checkpoint initial (supporte zero-init 50D -> 56D)")
    parser.add_argument("--init-log-std", type=float, default=None, help="Plancher minimal de actor_log_std au chargement --init-from")
    parser.add_argument("--init-log-std-max", type=float, default=None, help="Plafond maximal de actor_log_std au chargement --init-from")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default=os.path.join(BASE_DIR, "models"))
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="'auto' ou chemin vers un checkpoint _last.pth")
    args = parser.parse_args()
    train_robot(args)


if __name__ == "__main__":
    main()
