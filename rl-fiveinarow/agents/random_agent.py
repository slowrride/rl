"""
随机策略智能体
"""
import numpy as np
from typing import List
import random
from .base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """
    随机选择合法动作的智能体
    用作基线对手
    """

    def __init__(self, name: str = "RandomAgent"):
        super().__init__(name)

    def select_action(self, state: np.ndarray, legal_actions: List[int],
                      training: bool = True) -> int:
        if not legal_actions:
            raise ValueError("No legal actions available")
        return random.choice(legal_actions)

    def save(self, path: str):
        pass  # 随机智能体无需保存

    def load(self, path: str):
        pass  # 随机智能体无需加载
