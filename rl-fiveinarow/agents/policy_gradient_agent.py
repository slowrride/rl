"""
Policy Gradient (REINFORCE) 智能体
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List
import os

from .base_agent import BaseAgent
from .tactical_guard import TacticalGuard
from config import TrainConfig, BOARD_SIZE, MODEL_DIR


class PolicyNetwork(nn.Module):
    """
    策略网络

    输出每个位置的策略logits
    """

    def __init__(self, board_size: int = 15):
        super().__init__()
        self.board_size = board_size

        # 卷积层
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # 策略头
        self.policy_head = nn.Sequential(
            nn.Conv2d(128, 2, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * board_size * board_size, board_size * board_size),
        )

    def forward(self, x):
        """
        前向传播

        Returns:
            logits: (batch, 225) 动作logits
        """
        features = self.conv_layers(x)
        return self.policy_head(features)


class PolicyGradientAgent(BaseAgent):
    """
    REINFORCE策略梯度智能体

    特点:
    - 直接优化策略
    - 使用折扣累积奖励
    - 基线方差减小
    """

    def __init__(self, board_size: int = BOARD_SIZE,
                 lr: float = TrainConfig.PG_LR,
                 gamma: float = TrainConfig.PG_GAMMA,
                 entropy_coef: float = 0.02,
                 name: str = "PolicyGradientAgent"):
        super().__init__(name)

        self.board_size = board_size
        self.lr = lr
        self.gamma = gamma
        self.entropy_coef = entropy_coef

        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[{name}] Using device: {self.device}")

        # 网络
        self.policy_net = PolicyNetwork(board_size).to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.tactical_guard = TacticalGuard(board_size)
        self.eval_candidate_top_k = min(20, board_size * board_size)

        # 存储一个episode的数据
        self.rewards: List[float] = []
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.legal_actions_history: List[List[int]] = []

    @staticmethod
    def _mask_logits(logits: torch.Tensor, legal_actions_history: List[List[int]]) -> torch.Tensor:
        masked_logits = torch.full_like(logits, -1e9)
        for i, legal_actions in enumerate(legal_actions_history):
            masked_logits[i, legal_actions] = logits[i, legal_actions]
        return masked_logits

    def select_action(self, state: np.ndarray, legal_actions: List[int],
                      training: bool = True) -> int:
        """选择动作"""
        if not legal_actions:
            raise ValueError("No legal actions available")

        if not training:
            guarded_action = self.tactical_guard.select_action(state, legal_actions)
            if guarded_action is not None:
                return guarded_action

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        logits = self.policy_net(state_tensor).squeeze(0)
        masked_logits = torch.full_like(logits, -1e9)
        masked_logits[legal_actions] = logits[legal_actions]

        if training:
            m = torch.distributions.Categorical(logits=masked_logits)
            action = m.sample()
        else:
            candidate_actions = sorted(
                legal_actions,
                key=lambda selected_action: masked_logits[selected_action].item(),
                reverse=True,
            )[:self.eval_candidate_top_k]
            guided_action = self.tactical_guard.guided_action(state, candidate_actions)
            if guided_action is not None:
                return guided_action
            action = masked_logits.argmax()

        # 存储用于训练
        if training:
            self.states.append(state)
            self.actions.append(action.item())
            self.legal_actions_history.append(list(legal_actions))

        return action.item()

    def store_transition(self, state: np.ndarray, action: int, reward: float,
                         next_state: np.ndarray, done: bool):
        """存储奖励"""
        self.rewards.append(reward)

    def episode_end(self, reward: float):
        """回放里已经包含终局反馈，这里不再重复传播。"""
        return

    def train_step(self):
        """训练一步 (episode结束后调用)"""
        if len(self.rewards) == 0:
            return 0.0

        # 计算折扣累积奖励
        returns = []
        R = 0
        for r in reversed(self.rewards):
            R = r + self.gamma * R
            returns.insert(0, R)

        returns = torch.FloatTensor(returns).to(self.device)

        # 归一化 (基线)
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.LongTensor(self.actions).to(self.device)

        logits = self.policy_net(states)
        masked_logits = self._mask_logits(logits, self.legal_actions_history)
        dist = torch.distributions.Categorical(logits=masked_logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy().mean()

        # 反向传播
        self.optimizer.zero_grad()
        loss = -(log_probs * returns).mean() - self.entropy_coef * entropy
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 0.5)
        self.optimizer.step()

        # 清空
        self.rewards = []
        self.states = []
        self.actions = []
        self.legal_actions_history = []

        return loss.item()

    def save(self, path: str):
        """保存模型"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else MODEL_DIR, exist_ok=True)
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, path)
        print(f"[{self.name}] Model saved to {path}")

    def load(self, path: str):
        """加载模型"""
        if not os.path.exists(path):
            print(f"[{self.name}] Model file not found: {path}")
            return

        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        print(f"[{self.name}] Model loaded from {path}")
