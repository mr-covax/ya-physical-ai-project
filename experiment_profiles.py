"""Именованные профили экспериментов Практики 2.

Профиль — это одно изолированное изменение конфигурации относительно baseline.
Он применяется в train.py до создания среды (веса награды) или после
build_runner_cfg() (гиперпараметры алгоритма), а фактические значения
сохраняются в logs/<exp_name>/experiment.json.

Соответствие между профилем и строкой изменения в коде из таблицы наблюдений
хранится в поле code_change — оно же попадает в experiment.json.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass(frozen=True)
class ExperimentProfile:
    name: str
    title: str
    code_change: str
    env_overrides: Dict[str, Any] = field(default_factory=dict)
    algorithm_overrides: Dict[str, Any] = field(default_factory=dict)


EXPERIMENT_PROFILES: Dict[str, ExperimentProfile] = {
    "box_target_strong": ExperimentProfile(
        name="box_target_strong",
        title="Усиление основной компоненты box_target (x5)",
        code_change="env_cfg.reward_config.scales.box_target = 40.0",
        env_overrides={"reward_config.scales.box_target": 40.0},
    ),
    "qpos_strong": ExperimentProfile(
        name="qpos_strong",
        title="Усиление вспомогательной компоненты robot_target_qpos (x100)",
        code_change="env_cfg.reward_config.scales.robot_target_qpos = 30.0",
        env_overrides={"reward_config.scales.robot_target_qpos": 30.0},
    ),
    "learning_rate_3e4": ExperimentProfile(
        name="learning_rate_3e4",
        title="Уменьшение шага обучения PPO (3e-4)",
        code_change='cfg_dict["algorithm"]["learning_rate"] = 3e-4',
        algorithm_overrides={"learning_rate": 3e-4},
    ),
}


def _set_nested_attr(obj: Any, dotted_path: str, value: Any) -> None:
    parts = dotted_path.split(".")
    target = obj
    for part in parts[:-1]:
        target = getattr(target, part)
    setattr(target, parts[-1], value)


def apply_env_overrides(env_cfg: Any, profile: ExperimentProfile | None) -> None:
    """Применяет переопределения env_cfg до registry.load(...)."""
    if profile is None:
        return
    for path, value in profile.env_overrides.items():
        _set_nested_attr(env_cfg, path, value)


def apply_algorithm_overrides(
    cfg_dict: dict, profile: ExperimentProfile | None
) -> None:
    """Применяет переопределения PPO-конфига после build_runner_cfg()."""
    if profile is None:
        return
    for key, value in profile.algorithm_overrides.items():
        cfg_dict["algorithm"][key] = value


def get_profile(name: str | None) -> ExperimentProfile | None:
    if name is None:
        return None
    if name not in EXPERIMENT_PROFILES:
        known = ", ".join(sorted(EXPERIMENT_PROFILES))
        raise KeyError(f"Неизвестный профиль {name!r}. Доступные: {known}")
    return EXPERIMENT_PROFILES[name]
