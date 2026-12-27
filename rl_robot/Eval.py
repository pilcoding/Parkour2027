"""Évaluation multi-cœurs et chargement de politique rl_robot."""

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from Env import Env, STATE_DIM, ACTION_DIM
from Models import RobotPolicy


def load_policy(path, device="cpu"):
    payload = torch.load(path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        sd = payload["state_dict"]
        meta = {k: v for k, v in payload.items() if k not in ("state_dict", "best_state", "opt_state")}
        hidden_dims = tuple(int(v) for v in payload.get("hidden_dims", (256, 256, 128)))
    else:
        sd = payload
        meta = {"arch": "robot_e2e"}
        hidden_dims = (256, 256, 128)
    pol = RobotPolicy(state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_dims=hidden_dims)
    pol.load_compatible_state_dict(sd)
    pol.eval()
    return pol, meta


def _eval_worker(args):
    if len(args) == 7:
        scenario, sd_cpu, seed, max_steps, vis_obs, finish_x, hidden_dims = args
    else:
        scenario, sd_cpu, seed, max_steps, vis_obs, finish_x = args
        hidden_dims = (256, 256, 128)
    torch.set_num_threads(1)
    pol = RobotPolicy(state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden_dims=tuple(hidden_dims))
    pol.load_compatible_state_dict(sd_cpu)
    pol.eval()

    if scenario == "mixed":
        env = Env(
            render_mode=False, max_steps=max_steps, terrain_mode="mixed",
            enable_obstacles=True, box_h_range=(40.0, 85.0), box_w_range=(180.0, 320.0),
        )
        obs = env.reset(randomize=True, seed=seed)
    elif scenario == "vis2":
        env = Env(
            render_mode=False, max_steps=max_steps, terrain_mode="flat",
            enable_obstacles=True, randomize_obstacles=False, num_obstacles=2,
            box_h_range=(65.0, 65.0), box_w_range=(250.0, 250.0),
        )
        env.reset(randomize=True, seed=seed)
        env.obstacle_heights = {float(bx): 65.0 for bx in vis_obs}
        env.obstacle_widths = {float(bx): 250.0 for bx in vis_obs}
        env._rebuild_obstacles(list(vis_obs))
        obs = env._get_obs()
    elif scenario == "stepping":
        tmode = "stepping_stones" if (seed % 2 == 0) else "platforms"
        env = Env(
            render_mode=False, max_steps=max_steps, terrain_mode=tmode,
            enable_obstacles=True, box_h_range=(40.0, 85.0), box_w_range=(200.0, 320.0),
            gap_range=(60.0, 125.0) if tmode == "stepping_stones" else (260.0, 540.0),
        )
        obs = env.reset(randomize=True, seed=seed)
    elif scenario == "dropoffs":
        env = Env(
            render_mode=False, max_steps=max_steps, terrain_mode="dropoffs",
            enable_obstacles=False, box_h_range=(40.0, 85.0),
        )
        obs = env.reset(randomize=True, seed=seed)
    else:  # rough
        env = Env(
            render_mode=False, max_steps=max_steps, terrain_mode="random",
            enable_obstacles=True, randomize_obstacles=True, num_obstacles=15,
            spacing_range=(450.0, 1150.0), box_h_range=(40.0, 85.0), box_w_range=(180.0, 320.0),
            rough_amp=12.0,
        )
        obs = env.reset(randomize=True, seed=seed)

    vxs, pitches = [], []
    ep_ret = 0.0
    reason = "timeout"
    vis_finished = False
    vis_cleared = 0
    failure_diag = None

    with torch.no_grad():
        for _ in range(max_steps):
            o_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            act_t, _, _, _ = pol.get_action_and_value(o_t, deterministic=True, update_norm=False)
            obs, r, done = env.step(act_t.squeeze(0).numpy())
            ep_ret += float(r)
            if env.torso is not None:
                vxs.append(float(env.torso.velocity.x))
                pitches.append(abs(math.degrees(env.torso.angle)))

            if scenario == "vis2" and env.torso is not None:
                tx = float(env.torso.position.x)
                vis_cleared = sum(1 for bx in vis_obs if tx > (bx + 125.0))
                nc, _ = env._count_foot_contacts()
                h_surf = float(env.get_surface_height(tx) - env.torso.position.y)
                ang_deg = abs(math.degrees(env.torso.angle))
                if tx >= float(finish_x) and vis_cleared >= len(vis_obs) and nc >= 2 and ang_deg < 28.0 and h_surf < 70.0:
                    vis_finished = True
                    reason = "finish"
                    break

            if done:
                if env.last_fallen:
                    reason = "fall"
                elif env.last_head_grind:
                    reason = "head_grind"
                elif env.last_stuck:
                    reason = "stuck"
                else:
                    reason = "timeout"
                if reason in ("fall", "stuck", "head_grind"):
                    failure_diag = {
                        "scenario": scenario,
                        "seed": int(seed),
                        "step": int(env.current_step),
                        "reason": reason,
                        "pitch_deg": float(env.last_info.get("pitch_deg", 0.0)),
                        "height_px": float(env.last_info.get("height_px", 0.0)),
                        "vx": float(env.last_info.get("vx", 0.0)),
                        "x": float(env.torso.position.x) if env.torso else 0.0,
                        "boxes_cleared": int(env.cleared_count),
                        "clean_boxes": int(env.clean_cleared_count),
                        "boxes_landed": int(env.landed_count),
                        "chassis_box_hits": int(env.chassis_box_hits),
                    }
                break

    x_fin = float(env.torso.position.x) if env.torso else 400.0
    boxes_clr = vis_cleared if scenario == "vis2" else int(env.cleared_count)
    out = {
        "scenario": scenario,
        "seed": int(seed),
        "steps": int(env.current_step),
        "reason": reason,
        "survived": bool(
            vis_finished
            if scenario == "vis2"
            else (not env.last_fallen and not env.last_stuck and not env.last_head_grind and reason == "timeout")
        ),
        "vis_finished": bool(vis_finished),
        "vis_clean_finished": bool(
            vis_finished and env.chassis_box_hits == 0 and env.thigh_box_hits == 0 and env.shin_wall_hits == 0
        ),
        "final_x": x_fin,
        "dx": float(x_fin - env.start_x),
        "boxes_cleared": int(boxes_clr),
        "clean_boxes": int(env.clean_cleared_count),
        "boxes_landed": int(env.landed_count),
        "stairs_cleared": int(env.stairs_cleared_count),
        "chassis_box_hits": int(env.chassis_box_hits),
        "thigh_box_hits": int(env.thigh_box_hits),
        "shin_wall_hits": int(env.shin_wall_hits),
        "head_grind": bool(env.last_head_grind),
        "mean_vx": float(np.mean(vxs)) if vxs else 0.0,
        "mean_pitch_abs_deg": float(np.mean(pitches)) if pitches else 0.0,
        "ep_ret": float(ep_ret),
        "failure_diag": failure_diag,
    }
    env.close()
    return out


def _build_tasks(suite, sd_cpu, hidden_dims=(256, 256, 128)):
    tasks = []
    hd = tuple(int(v) for v in hidden_dims)
    if suite == "val42":
        for i in range(16):
            tasks.append(("mixed", sd_cpu, 3000 + i, 3600, None, None, hd))
        for i in range(16):
            if i < 8:
                obs_pos, fx = [1100.0, 2000.0], 2450.0
            else:
                rng = np.random.default_rng(42 + i)
                o1 = float(rng.uniform(900.0, 1250.0))
                o2 = float(o1 + rng.uniform(700.0, 1200.0))
                obs_pos, fx = [o1, o2], o2 + 450.0
            tasks.append(("vis2", sd_cpu, 4000 + i, 2400, obs_pos, fx, hd))
        for i in range(10):
            tasks.append(("rough", sd_cpu, 5000 + i, 3600, None, None, hd))
    elif suite == "test100":
        for i in range(40):
            tasks.append(("mixed", sd_cpu, 13000 + i, 3600, None, None, hd))
        for i in range(30):
            if i < 15:
                obs_pos, fx = [1100.0, 2000.0], 2450.0
            else:
                rng = np.random.default_rng(1042 + i)
                o1 = float(rng.uniform(900.0, 1250.0))
                o2 = float(o1 + rng.uniform(700.0, 1200.0))
                obs_pos, fx = [o1, o2], o2 + 450.0
            tasks.append(("vis2", sd_cpu, 14000 + i, 2400, obs_pos, fx, hd))
        for i in range(30):
            tasks.append(("rough", sd_cpu, 15000 + i, 3600, None, None, hd))
    elif suite == "stepping20":
        for i in range(20):
            tasks.append(("stepping", sd_cpu, 20000 + i, 3000, None, None, hd))
    elif suite == "dropoffs20":
        for i in range(20):
            tasks.append(("dropoffs", sd_cpu, 23000 + i, 3000, None, None, hd))
    elif suite == "val52":
        tasks.extend(_build_tasks("val42", sd_cpu, hd))
        for i in range(10):
            tasks.append(("stepping", sd_cpu, 21000 + i, 3000, None, None, hd))
    elif suite == "val82":
        tasks.extend(_build_tasks("val42", sd_cpu, hd))
        for i in range(20):
            tasks.append(("stepping", sd_cpu, 21000 + i, 3000, None, None, hd))
        for i in range(10):
            tasks.append(("dropoffs", sd_cpu, 24000 + i, 3000, None, None, hd))
        for i in range(10):
            tasks.append(("rough", sd_cpu, 25000 + i, 3600, None, None, hd))
    elif suite == "val102":
        tasks.extend(_build_tasks("val82", sd_cpu, hd))
        for i in range(20):
            tasks.append(("rough", sd_cpu, 26000 + i, 3600, None, None, hd))
    elif suite == "all182":
        for sub in ("val42", "test100", "stepping20", "dropoffs20"):
            tasks.extend(_build_tasks(sub, sd_cpu, hd))
    elif suite == "smoke":
        tasks.append(("mixed", sd_cpu, 13000, 600, None, None, hd))
        tasks.append(("vis2", sd_cpu, 14000, 600, [1100.0, 2000.0], 2450.0, hd))
        tasks.append(("stepping", sd_cpu, 20000, 600, None, None, hd))
    else:
        raise ValueError(f"Suite inconnue: {suite}")
    return tasks


def score_policy(res):
    """Score composite invariant à la taille des suites, valorisant survie globale et sauts propres."""
    comp = (
        45.0 * float(res.get("overall_surv_rate", 0.0))
        + (15.0 * float(res.get("stepping_surv_rate", 0.0)) if float(res.get("stepping_mean_x", 0.0)) > 0.0 else 0.0)
        + (10.0 * float(res.get("dropoffs_surv_rate", 0.0)) if float(res.get("dropoffs_mean_x", 0.0)) > 0.0 else 0.0)
        + 8.0 * float(res["vis_finish_rate"])
        + 18.0 * float(res.get("vis_clean_finish_rate", 0.0))
        + 0.3 * float(res["mean_boxes"])
        + 2.2 * float(res.get("mean_clean_boxes", 0.0))
        + 1.0 * float(res.get("mean_boxes_landed", 0.0))
        + 2.5 * float(res["mean_stairs"])
        + 0.3 * float(res["rough_mean_boxes"])
        + 2.2 * float(res.get("rough_clean_boxes", 0.0))
        + 0.0008 * float(res["mean_x"])
        + 0.025 * float(res["mean_vx"])
        - 0.25 * float(res["mean_pitch_abs_deg"])
        - 0.40 * float(res.get("mean_head_hits", 0.0))
        - 0.15 * float(res.get("mean_shin_wall_hits", 0.0))
        - 5.0 * (
            float(res["rough_fall_rate"])
            + float(res["rough_stuck_rate"])
            + float(res.get("rough_head_grind_rate", 0.0))
            + float(res.get("mix_fall_rate", 0.0))
            + float(res.get("mix_head_grind_rate", 0.0))
        )
    )
    return (float(comp), float(res.get("overall_surv_rate", 0.0)), float(res.get("vis_clean_finish_rate", 0.0)))


def evaluate_policy(policy_or_path, suite="test100", workers=8, label="robot"):
    t0 = time.time()
    if isinstance(policy_or_path, str):
        policy, meta = load_policy(policy_or_path, device="cpu")
        arch = meta.get("arch", "robot_e2e")
    else:
        policy = policy_or_path
        arch = "robot_e2e"

    hidden_dims = getattr(policy, "hidden_dims", (256, 256, 128))
    sd_cpu = {k: v.detach().cpu() for k, v in policy.state_dict().items()}
    tasks = _build_tasks(suite, sd_cpu, hidden_dims=hidden_dims)
    if workers > 1 and len(tasks) > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(workers, len(tasks))) as pool:
            episodes = pool.map(_eval_worker, tasks)
    else:
        episodes = [_eval_worker(t) for t in tasks]

    mix = [e for e in episodes if e["scenario"] == "mixed"]
    vis = [e for e in episodes if e["scenario"] == "vis2"]
    rgh = [e for e in episodes if e["scenario"] == "rough"]
    stp = [e for e in episodes if e["scenario"] == "stepping"]
    drp = [e for e in episodes if e["scenario"] == "dropoffs"]

    reasons_all = Counter(e["failure_diag"]["reason"] for e in episodes if e["failure_diag"])
    rough_falls = sum(1 for e in rgh if e["reason"] == "fall")
    rough_stucks = sum(1 for e in rgh if e["reason"] == "stuck")
    rough_hgrinds = sum(1 for e in rgh if e["reason"] == "head_grind")
    mix_falls = sum(1 for e in mix if e["reason"] == "fall")
    mix_hgrinds = sum(1 for e in mix if e["reason"] == "head_grind")
    overall_survived = sum(1 for e in episodes if e["survived"])
    vis_ok = sum(1 for e in vis if e["vis_finished"])
    vis_clean_ok = sum(1 for e in vis if e.get("vis_clean_finished", False))
    elapsed = time.time() - t0

    res = {
        "label": label,
        "suite": suite,
        "arch": arch,
        "num_episodes": len(episodes),
        "overall_survived": int(overall_survived),
        "overall_surv_rate": float(overall_survived / max(1, len(episodes))) if episodes else 0.0,
        "mean_x": float(np.mean([e["final_x"] for e in mix])) if mix else (float(np.mean([e["final_x"] for e in episodes])) if episodes else 0.0),
        "mean_boxes": float(np.mean([e["boxes_cleared"] for e in mix])) if mix else 0.0,
        "mean_clean_boxes": float(np.mean([e["clean_boxes"] for e in mix])) if mix else 0.0,
        "mean_boxes_landed": float(np.mean([e["boxes_landed"] for e in episodes])) if episodes else 0.0,
        "mean_head_hits": float(np.mean([e["chassis_box_hits"] for e in episodes])) if episodes else 0.0,
        "mean_shin_wall_hits": float(np.mean([e.get("shin_wall_hits", 0) for e in episodes])) if episodes else 0.0,
        "mean_stairs": float(np.mean([e["stairs_cleared"] for e in mix])) if mix else 0.0,
        "mean_vx": float(np.mean([e["mean_vx"] for e in mix])) if mix else (float(np.mean([e["mean_vx"] for e in episodes])) if episodes else 0.0),
        "mean_pitch_abs_deg": float(np.mean([e["mean_pitch_abs_deg"] for e in mix])) if mix else (float(np.mean([e["mean_pitch_abs_deg"] for e in episodes])) if episodes else 0.0),
        "mix_reasons": dict(Counter(e["reason"] for e in mix)),
        "mix_surv_rate": float(np.mean([e["survived"] for e in mix])) if mix else 0.0,
        "mix_fall_rate": float(mix_falls / max(1, len(mix))) if mix else 0.0,
        "mix_head_grind_rate": float(mix_hgrinds / max(1, len(mix))) if mix else 0.0,
        "vis_finished": vis_ok,
        "vis_clean_finished": vis_clean_ok,
        "vis_total": len(vis),
        "vis_finish_rate": float(vis_ok / max(1, len(vis))) if vis else 0.0,
        "vis_clean_finish_rate": float(vis_clean_ok / max(1, len(vis))) if vis else 0.0,
        "rough_mean_boxes": float(np.mean([e["boxes_cleared"] for e in rgh])) if rgh else 0.0,
        "rough_clean_boxes": float(np.mean([e["clean_boxes"] for e in rgh])) if rgh else 0.0,
        "rough_falls": rough_falls,
        "rough_stucks": rough_stucks,
        "rough_head_grinds": rough_hgrinds,
        "rough_total": len(rgh),
        "rough_surv_rate": float(np.mean([e["survived"] for e in rgh])) if rgh else 0.0,
        "rough_fall_rate": float(rough_falls / max(1, len(rgh))) if rgh else 0.0,
        "rough_stuck_rate": float(rough_stucks / max(1, len(rgh))) if rgh else 0.0,
        "rough_head_grind_rate": float(rough_hgrinds / max(1, len(rgh))) if rgh else 0.0,
        "stepping_mean_boxes": float(np.mean([e["boxes_cleared"] for e in stp])) if stp else 0.0,
        "stepping_mean_landed": float(np.mean([e["boxes_landed"] for e in stp])) if stp else 0.0,
        "stepping_mean_x": float(np.mean([e["final_x"] for e in stp])) if stp else 0.0,
        "stepping_surv_rate": float(np.mean([e["survived"] for e in stp])) if stp else 0.0,
        "dropoffs_mean_x": float(np.mean([e["final_x"] for e in drp])) if drp else 0.0,
        "dropoffs_surv_rate": float(np.mean([e["survived"] for e in drp])) if drp else 0.0,
        "autopsy_reason_counts": dict(reasons_all),
        "elapsed": float(elapsed),
        "episodes": episodes,
    }
    res["composite_score"] = score_policy(res)[0]

    if suite == "stepping20":
        print(
            f"[Eval {label} | {suite}] Score={res['composite_score']:.2f} | Surv={overall_survived}/{len(episodes)} ({100*res['overall_surv_rate']:.0f}%) | "
            f"Stepping({len(stp)}): x={res['stepping_mean_x']:.0f} box={res['stepping_mean_boxes']:.2f} "
            f"land={res['stepping_mean_landed']:.2f} hd={res['mean_head_hits']:.1f} sw={res['mean_shin_wall_hits']:.1f} vx={res['mean_vx']:.1f} ({elapsed:.1f}s)",
            flush=True,
        )
    elif suite == "dropoffs20":
        print(
            f"[Eval {label} | {suite}] Score={res['composite_score']:.2f} | Surv={overall_survived}/{len(episodes)} ({100*res['overall_surv_rate']:.0f}%) | "
            f"Dropoffs({len(drp)}): x={res['dropoffs_mean_x']:.0f} surv={100*res['dropoffs_surv_rate']:.0f}% "
            f"vx={res['mean_vx']:.1f} ({elapsed:.1f}s)",
            flush=True,
        )
    else:
        stp_s = f" | Stp={100*res['stepping_surv_rate']:.0f}%" if stp else ""
        drp_s = f" | Drp={100*res['dropoffs_surv_rate']:.0f}%" if drp else ""
        print(
            f"[Eval {label} | {suite}] Score={res['composite_score']:.2f} | Surv={overall_survived}/{len(episodes)} ({100*res['overall_surv_rate']:.1f}%) | "
            f"Mix({len(mix)}): surv={100*res['mix_surv_rate']:.0f}% x={res['mean_x']:.0f} box={res['mean_boxes']:.2f} (cln={res['mean_clean_boxes']:.2f}) "
            f"st={res['mean_stairs']:.2f} vx={res['mean_vx']:.1f} | "
            f"Vis2: {vis_ok}/{len(vis)} ({100*res['vis_finish_rate']:.0f}%, propres={vis_clean_ok}/{len(vis)}) | "
            f"Rough({len(rgh)}): surv={100*res['rough_surv_rate']:.0f}% box={res['rough_mean_boxes']:.2f} (cln={res['rough_clean_boxes']:.2f}) "
            f"F={rough_falls} S={rough_stucks} H={rough_hgrinds} sw={res['mean_shin_wall_hits']:.1f}{stp_s}{drp_s} ({elapsed:.1f}s)",
            flush=True,
        )
    return res


def main():
    parser = argparse.ArgumentParser(description="Évaluation du robot")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--suite", type=str, default="test100", choices=["val42", "val52", "val82", "val102", "test100", "stepping20", "dropoffs20", "all182", "smoke"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    label = args.label or os.path.basename(args.model)
    res = evaluate_policy(args.model, suite=args.suite, workers=args.workers, label=label)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Exporté vers {args.out}", flush=True)


if __name__ == "__main__":
    main()
