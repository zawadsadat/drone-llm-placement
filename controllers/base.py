from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from sim.env import Observation
from sim.resources import Action


class Controller(ABC):
    """Maps an Observation to an action and its kwargs. Sees no ground truth."""

    def reset(self) -> None:  # noqa: B027 - optional hook
        pass

    @abstractmethod
    def act(self, observation: Observation) -> tuple[Action, dict[str, Any]]:
        ...
