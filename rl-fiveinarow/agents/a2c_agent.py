"""
Advantage Actor-Critic (A2C) 智能体
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Tuple
import os

from .base_agent import BaseAgent
from .tactical_guard import TacticalGuard
from config import TrainConfig, BOARD_SIZE, MODEL_DIR


class ActorCriticNetwork(nn.Module):
    """
    Actor-Critic共享网络

    共享卷积特征提取层
    Actor头: 输出策略logits
    Critic头: 输出状态价值
    """

    def __init__(self, board_size: int = 15):
        super().__init__()
        self.board_size = board_size

        # 共享特征提取层
        self.shared_conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
        )

        # Actor头 (策略)
        self.actor_conv = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1),
            nn.ReLU(),
        )
        self.actor_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * board_size * board_size, board_size * board_size),
        )

        # Critic头 (价值)
        self.critic_conv = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1),
            nn.ReLU(),
        )
        self.critic_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * board_size * board_size, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播

        Returns:
            policy_logits: (batch, 225) 策略logits
            value: (batch, 1) 状态价值
        """
        shared_features = self.shared_conv(x)

        # Actor
        actor_features = self.actor_conv(shared_features)
        policy_logits = self.actor_fc(actor_features)

        # Critic
        critic_features = self.critic_conv(shared_features)
        value = self.critic_fc(critic_features)

        return policy_logits, value


class A2CAgent(BaseAgent):
    """
    Advantage Actor-Critic智能体

    特点:
    - 同时学习策略和价值函数
    - 使用Advantage减小方差
    - 熵正则化鼓励探索
    """

    def __init__(self, board_size: int = BOARD_SIZE,
                 lr: float = TrainConfig.A2C_LR,
                 gamma: float = TrainConfig.A2C_GAMMA,
                 entropy_coef: float = TrainConfig.A2C_ENTROPY_COEF,
                 value_coef: float = 0.5,
                 name: str = "A2CAgent"):
        super().__init__(name)

        self.board_size = board_size
        self.lr = lr
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef

        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[{name}] Using device: {self.device}")

        # 网络
        self.network = ActorCriticNetwork(board_size).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr)
        self.tactical_guard = TacticalGuard(board_size)
        self.eval_candidate_top_k = min(20, board_size * board_size)

        # 存储一个episode的数据
        self.states: List[np.ndarray] = []
        self.actions: List[int] = []
        self.rewards: List[float] = []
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

        with torch.no_grad():
            policy_logits, _ = self.network(state_tensor)

        logits = policy_logits.squeeze(0)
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

        # 存储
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
        """A2C训练"""
        if len(self.rewards) == 0:
            return 0.0

        # 计算returns和advantages
        returns = []
        R = 0
        for r in reversed(self.rewards):
            R = r + self.gamma * R
            returns.insert(0, R)

        # 转换为张量
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions = torch.LongTensor(self.actions).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)

        # 前向传播
        policy_logits, values = self.network(states)
        values = values.squeeze(1)
        masked_logits = self._mask_logits(policy_logits, self.legal_actions_history)
        dist = torch.distributions.Categorical(logits=masked_logits)

        # 计算advantage
        advantages = returns - values.detach()
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Actor损失 (策略梯度)
        log_probs = dist.log_prob(actions)
        actor_loss = -(log_probs * advantages).mean()

        # 熵奖励 (鼓励探索)
        entropy = dist.entropy().mean()
        actor_loss -= self.entropy_coef * entropy

        # Critic损失 (价值函数)
        critic_loss = nn.MSELoss()(values, returns)

        # 总损失
        loss = actor_loss + self.value_coef * critic_loss

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
        self.optimizer.step()

        # 清空
        self.states = []
        self.actions = []
        self.rewards = []
        self.legal_actions_history = []

        return loss.item()

    def save(self, path: str):
        """保存模型"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else MODEL_DIR, exist_ok=True)
        torch.save({
            'network': self.network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, path)
        print(f"[{self.name}] Model saved to {path}")

    def load(self, path: str):
        """加载模型"""
        if not os.path.exists(path):
            print(f"[{self.name}] Model file not found: {path}")
            return

        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        print(f"[{self.name}] Model loaded from {path}")
