#!/usr/bin/env python3
"""Собирает компактные артефакты экспериментов из logs/ в results/.

Для каждого эксперимента создаёт results/<exp>/:
  train.log            — stdout обучения без ANSI-кодов и дублей итераций (resume)
  inference.log        — вывод инференса на 10 эпизодах
  experiment.json      — параметры запуска (из logs/<exp>/experiment.json)
  config.json          — конфиг RSL-RL (из logs/<exp>/config.json)
  metrics.csv          — метрики по итерациям (iteration, mean_reward, ...)
  inference_summary.json — SR, захваты, средняя награда на инференсе

Также строит results/summary.csv, results/learning_curves.png и
results/reward_components.png.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"

EXPERIMENTS = [
    ("baseline", "python3 train.py --exp_name baseline"),
    ("max_iters_500", "python3 train.py --max_iters 500 --exp_name max_iters_500"),
    ("box_target_strong", "python3 train.py --profile box_target_strong --exp_name box_target_strong"),
    ("qpos_strong", "python3 train.py --profile qpos_strong --exp_name qpos_strong"),
    ("learning_rate_3e4", "python3 train.py --profile learning_rate_3e4 --exp_name learning_rate_3e4"),
]

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
FIELDS = [
    ("mean_reward", r"Mean reward:\s+([\-\d.]+)"),
    ("mean_episode_length", r"Mean episode length:\s+([\d.]+)"),
    ("box_target", r"Mean episode box_target:\s+([\-\d.]+)"),
    ("gripper_box", r"Mean episode gripper_box:\s+([\-\d.]+)"),
    ("no_floor_collision", r"Mean episode no_floor_collision:\s+([\-\d.]+)"),
    ("out_of_bounds", r"Mean episode out_of_bounds:\s+([\-\d.]+)"),
    ("robot_target_qpos", r"Mean episode robot_target_qpos:\s+([\-\d.]+)"),
    ("learning_rate", r"Learning rate:\s+([\d.eE\-]+)"),
    ("policy_std", r"Mean (?:policy|action) std:\s+([\d.]+)"),
    ("steps_per_second", r"Steps per second:\s+([\d.]+)"),
    ("iteration_time", r"Iteration time:\s+([\d.]+)s"),
]


def rolling_mean_nan(ys: np.ndarray, window: int = 25) -> np.ndarray:
    out = np.full_like(ys, np.nan, dtype=float)
    for k in range(len(ys)):
        lo = max(0, k - window + 1)
        vals = ys[lo:k + 1]
        vals = vals[~np.isnan(vals)]
        if len(vals) >= min(window, 5):
            out[k] = vals.mean()
    return out


def parse_blocks(text: str):
    text = ANSI_RE.sub("", text)
    blocks = re.split(r"Learning iteration\s+", text)[1:]
    by_iter = {}
    for block in blocks:
        m = re.match(r"(\d+)/(\d+)", block)
        if not m:
            continue
        row = {"iteration": int(m.group(1))}
        for name, pat in FIELDS:
            mm = re.search(pat, block)
            row[name] = float(mm.group(1)) if mm else ""
        by_iter[row["iteration"]] = row
    return by_iter


def parse_inference(path: Path):
    if not path.exists():
        return None
    text = ANSI_RE.sub("", path.read_text(errors="ignore"))
    m = re.search(
        r"Итого: захватов (\d+)/(\d+), success rate = (\d+)/(\d+), средняя награда ([\d.]+)",
        text,
    )
    if not m:
        return None
    return {
        "grasps": int(m.group(1)),
        "episodes": int(m.group(2)),
        "successes": int(m.group(3)),
        "success_rate": f"{m.group(3)}/{m.group(4)}",
        "success_rate_value": int(m.group(3)) / max(1, int(m.group(4))),
        "mean_reward_inference": float(m.group(5)),
    }


def collect_one(exp_name: str, command: str):
    log_dir = LOGS / exp_name
    if not log_dir.exists():
        return None
    out_dir = RESULTS / exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Логи обучения: либо train.log, либо части после resume
    blocks = {}
    part_files = sorted(log_dir.glob("train_part*.log"))
    if (log_dir / "train.log").exists() and not part_files:
        source_logs = [log_dir / "train.log"]
    elif part_files:
        source_logs = part_files
    elif (log_dir / "train.log").exists():
        source_logs = [log_dir / "train.log"]
    else:
        return None
    for lf in source_logs:
        new_blocks = parse_blocks(lf.read_text(errors="ignore"))
        for it, row in new_blocks.items():
            # В resume-логе первые блоки (600–601 для baseline) могут быть без
            # Mean reward: логгер ещё не накопил эпизоды. Такой неполный дубль
            # пропускаем целиком, чтобы не смешивать поля двух отрезков.
            if it in blocks and row.get("mean_reward", "") == "":
                continue
            blocks[it] = row
    # learning_rate не печатается в stdout rsl-rl 5.4.2 — берём из TensorBoard
    lr_by_step = {}
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        for ev in sorted(log_dir.glob("events.out.tfevents.*")):
            ea = EventAccumulator(str(ev), size_guidance={"scalars": 0})
            ea.Reload()
            if "Loss/learning_rate" in ea.Tags().get("scalars", []):
                for e in ea.Scalars("Loss/learning_rate"):
                    lr_by_step[e.step] = e.value
    except Exception:
        pass
    for it, row in blocks.items():
        if row.get("learning_rate", "") == "" and it in lr_by_step:
            row["learning_rate"] = lr_by_step[it]
    rows = [blocks[k] for k in sorted(blocks)]
    if not rows:
        return None

    # Чистый объединённый train.log (без ANSI, итерации по порядку, без дублей)
    with open(out_dir / "train.log", "w") as f:
        for r in rows:
            f.write(
                f"Learning iteration {r['iteration']}: "
                f"mean_reward={r['mean_reward']}, "
                f"box_target={r['box_target']}, gripper_box={r['gripper_box']}, "
                f"no_floor_collision={r['no_floor_collision']}, "
                f"robot_target_qpos={r['robot_target_qpos']}, "
                f"lr={r['learning_rate']}, std={r['policy_std']}\n"
            )

    keys = ["iteration"] + [n for n, _ in FIELDS]
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    for fname in ("inference.log", "experiment.json", "config.json"):
        src = log_dir / fname
        if not src.exists() and fname == "inference.log":
            src = log_dir / "inference_part2.log"
        if not src.exists():
            continue
        if fname == "inference.log":
            # Убираем абсолютный путь окружения из warning-строк JAX
            text = src.read_text(errors="ignore")
            text = re.sub(
                r"/home/[^/\s]+/[^\s]*?/site-packages/", "site-packages/", text
            )
            (out_dir / fname).write_text(text)
        else:
            shutil.copy(src, out_dir / fname)

    inf = parse_inference(out_dir / "inference.log")
    if inf:
        (out_dir / "inference_summary.json").write_text(
            json.dumps(inf, ensure_ascii=False, indent=2) + "\n"
        )

    meta = {}
    if (out_dir / "experiment.json").exists():
        meta = json.loads((out_dir / "experiment.json").read_text())
    return {
        "name": exp_name,
        "command": command,
        "meta": meta,
        "rows": rows,
        "inference": inf,
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    collected = []
    for name, command in EXPERIMENTS:
        res = collect_one(name, command)
        if res:
            collected.append(res)
            print(f"{name}: {len(res['rows'])} iterations, "
                  f"final reward={res['rows'][-1]['mean_reward']}, "
                  f"SR={res['inference']['success_rate'] if res['inference'] else '?'}")
    if not collected:
        return

    colors = plt.cm.tab10.colors
    # Кривые mean_reward
    plt.figure(figsize=(10, 5.5))
    for i, res in enumerate(collected):
        xs = [r["iteration"] for r in res["rows"]]
        ys = np.array([r["mean_reward"] if r["mean_reward"] != "" else np.nan
                       for r in res["rows"]], dtype=float)
        color = colors[i % 10]
        plt.plot(xs, ys, color=color, alpha=0.18, linewidth=0.7)
        if len(ys) >= 25:
            smooth = rolling_mean_nan(ys, 25)
            plt.plot(xs, smooth, color=color, linewidth=1.8, label=res["name"])
        else:
            plt.plot(xs, ys, color=color, linewidth=1.8, label=res["name"])
    plt.xlabel("Итерация обучения")
    plt.ylabel("mean_reward (скользящее среднее по 25 итерациям)")
    plt.title("PandaPickCube: кривые обучения экспериментов")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "learning_curves.png", dpi=160)
    plt.close()

    # Компоненты награды по экспериментам (сырые значения до умножения на вес)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    components = [
        ("gripper_box", "gripper_box (подход к кубу)"),
        ("box_target", "box_target (куб у цели)"),
        ("robot_target_qpos", "robot_target_qpos (стартовая поза)"),
        ("no_floor_collision", "no_floor_collision"),
    ]
    for ax, (key, title) in zip(axes.flat, components):
        for i, res in enumerate(collected):
            xs = [r["iteration"] for r in res["rows"]]
            ys = np.array([r[key] if r[key] != "" else np.nan for r in res["rows"]], dtype=float)
            color = colors[i % 10]
            if len(ys) >= 25:
                smooth = rolling_mean_nan(ys, 25)
                ax.plot(xs, smooth, color=color, linewidth=1.4, label=res["name"])
            else:
                ax.plot(xs, ys, color=color, linewidth=1.4, label=res["name"])
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        if key == "gripper_box":
            ax.legend(fontsize=7)
    fig.suptitle("Сырые компоненты награды по итерациям (до умножения на веса)")
    fig.tight_layout()
    plt.savefig(RESULTS / "reward_components.png", dpi=160)
    plt.close()

    # Сводная таблица
    summary_rows = []
    baseline = next((r for r in collected if r["name"] == "baseline"), None)
    base_reward = baseline["rows"][-1]["mean_reward"] if baseline else None
    base_sr = baseline["inference"]["success_rate_value"] if baseline and baseline["inference"] else None
    for res in collected:
        meta = res["meta"]
        final_reward = res["rows"][-1]["mean_reward"]
        inf = res["inference"] or {}
        sr_val = inf.get("success_rate_value")
        elapsed = meta.get("elapsed_seconds")
        if res["name"] == "baseline" and elapsed is None:
            elapsed = 5459.0
        summary_rows.append({
            "experiment": res["name"],
            "profile": meta.get("profile") or "",
            "code_change": meta.get("code_change") or "",
            "command": res["command"],
            "num_envs": meta.get("num_envs", ""),
            "max_iters": meta.get("max_iters", ""),
            "learning_rate_start": meta.get("learning_rate", ""),
            "final_mean_reward": final_reward,
            "delta_mean_reward": "" if base_reward is None or res["name"] == "baseline"
            else round(final_reward - base_reward, 2),
            "success_rate": inf.get("success_rate", ""),
            "delta_sr": "" if base_sr is None or sr_val is None or res["name"] == "baseline"
            else inf.get("successes", 0) - int(round(base_sr * inf.get("episodes", 10))),
            "grasps": inf.get("grasps", ""),
            "inference_mean_reward": inf.get("mean_reward_inference", ""),
            "training_seconds": elapsed,
            "training_minutes": round(elapsed / 60, 1) if elapsed else "",
            "nan_rewards_zeroed": meta.get("nan_rewards_zeroed", 0),
        })
    if summary_rows:
        with open(RESULTS / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
    print("Готово: results/summary.csv, learning_curves.png, reward_components.png")


if __name__ == "__main__":
    main()
