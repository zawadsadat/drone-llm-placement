from __future__ import annotations

from typing import Any

from controllers.base import Controller

CONTROLLER_NAMES = ("relay", "greedy", "receding_horizon", "oracle_visit", "oracle_skip")
LABELS = {"relay": "Relay", "greedy": "Greedy", "receding_horizon": "Planner", "oracle_visit": "Oracle (visits every cell)",
          "oracle_skip": "Oracle (skips clean cells)"}


def make_controller(name: str, seed: int, config: dict[str, Any], env: Any = None) -> Controller:
    """Factory of the classical controllers. Only the two oracles receive the environment."""
    if name == "relay":
        from controllers.relay import RelayController
        return RelayController(seed, config)
    if name == "greedy":
        from controllers.greedy import GreedyController
        return GreedyController(seed, config)
    if name == "receding_horizon":
        from controllers.receding_horizon import RecedingHorizonController
        return RecedingHorizonController(seed, config)
    if name == "oracle_visit":
        from controllers.oracle import OracleController
        return OracleController(seed, config, env=env)
    if name == "oracle_skip":
        from controllers.oracle_skip import OracleSkipController
        return OracleSkipController(seed, config, env=env)
    raise KeyError(f"unknown controller {name!r}; choose from {CONTROLLER_NAMES}")
