"""
智能体基类
"""
from abc import ABC, abstractmethod
import numpy as np
from typing import List, Optional


class BaseAgent(ABC):
    """
    所有智能体的抽象基类

    所有继承此类的智能体必须实现:
    - select_action: 选择动作
    - save: 保存模型
    - load: 加载模型
    """

    def __init__(self, name: str = "BaseAgent"):
        self.name = name
        self.training = True

    @abstractmethod
    def select_action(self, state: np.ndarray, legal_actions: List[int],
                      training: bool = True) -> int:
        """
        选择动作

        Args:
            state: 当前状态 (3, 15, 15)
            legal_actions: 合法动作列表
            training: 是否在训练模式

        Returns:
            action: 选择的动作索引
        """
        pass

    def store_transition(self, state: np.ndarray, action: int, reward: float,
                         next_state: np.ndarray, done: bool):
        """
        存储经验转移（用于需要经验回放的智能体）

        Args:
            state: 当前状态
            action: 执行的动作
            reward: 获得的奖励
            next_state: 下一个状态
            done: 是否结束
        """
        pass

    def train_step(self):
        """执行一步训练"""
        pass

    def episode_end(self, reward: float):
        """
        Episode结束回调

        Args:
            reward: 最终奖励
        """
        pass

    @abstractmethod
    def save(self, path: str):
        """保存模型"""
        pass

    @abstractmethod
    def load(self, path: str):
        """加载模型"""
        pass

    def set_training(self, training: bool):
        """设置训练/评估模式"""
        self.training = training
