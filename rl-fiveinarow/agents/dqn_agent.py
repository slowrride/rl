"""
Deep Q-Network (DQN) 智能体
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
from typing import List, Optional
import os

from .base_agent import BaseAgent
from .tactical_guard import TacticalGuard
import sys

sys.path.append('..')
from config import TrainConfig, BOARD_SIZE, MODEL_DIR


class ResidualBlock(nn.Module):
    """轻量残差块。"""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = torch.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return torch.relu(x + residual)


class DQNetwork(nn.Module):
    """
    DQN网络结构

    输入: (batch, 3, 15, 15) 棋盘状态
    输出: (batch, 225) 每个位置的动作价值
    """

    def __init__(self, board_size: int = 15):
        super().__init__()
        self.board_size = board_size

        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            ResidualBlock(64),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            ResidualBlock(128),
        )

        self.q_head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Flatten(),
        )

    def forward(self, x):
        """
        前向传播

        Args:
            x: (batch, 3, 15, 15)

        Returns:
            q_values: (batch, 225)
        """
        return self.q_head(self.backbone(x))


class ReplayBuffer:
    """经验回放缓冲区"""

    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent(BaseAgent):
    """
    DQN智能体

    特点:
    - 使用卷积网络提取棋盘特征
    - 经验回放提高样本效率
    - 目标网络稳定训练
    - ε-greedy探索策略
    """

    def __init__(self, board_size: int = BOARD_SIZE,
                 lr: float = TrainConfig.DQN_LR,
                 gamma: float = TrainConfig.DQN_GAMMA,
                 epsilon: float = TrainConfig.DQN_EPSILON_START,
                 epsilon_min: float = TrainConfig.DQN_EPSILON_END,
                 epsilon_decay: float = TrainConfig.DQN_EPSILON_DECAY,
                 batch_size: int = TrainConfig.DQN_BATCH_SIZE,
                 memory_size: int = TrainConfig.DQN_MEMORY_SIZE,
                 target_update: int = TrainConfig.DQN_TARGET_UPDATE,
                 name: str = "DQNAgent"):
        super().__init__(name)

        self.board_size = board_size
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update

        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[{name}] Using device: {self.device}")

        # 网络
        self.policy_net = DQNetwork(board_size).to(self.device)
        self.target_net = DQNetwork(board_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # 优化器
        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=lr, weight_decay=1e-4)

        # 经验回放
        self.memory = ReplayBuffer(memory_size)
        self.tactical_guard = TacticalGuard(board_size)
        self.eval_candidate_top_k = min(20, board_size * board_size)

        # 训练计数器
        self.train_step_count = 0
        self.update_count = 0

    @staticmethod
    def _build_legal_mask(states: torch.Tensor) -> torch.Tensor:
        occupied = states[:, 0] + states[:, 1]
        return occupied.view(states.shape[0], -1) < 0.5

    def select_action(self, state: np.ndarray, legal_actions: List[int],
                      training: bool = True) -> int:
        """
        选择动作 (ε-greedy策略)
        """
        if not legal_actions:
            raise ValueError("No legal actions available")

        if not training:
            guarded_action = self.tactical_guard.select_action(state, legal_actions)
            if guarded_action is not None:
                return guarded_action

        # 探索
        if training and random.random() < self.epsilon:
            return random.choice(legal_actions)

        # 利用
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor).squeeze(0)

            # 屏蔽非法动作
            mask = torch.full(q_values.shape, float('-inf'), device=self.device)
            for action in legal_actions:
                mask[action] = 0

            masked_q = q_values + mask
            if not training:
                candidate_actions = sorted(
                    legal_actions,
                    key=lambda action: masked_q[action].item(),
                    reverse=True,
                )[:self.eval_candidate_top_k]
                guided_action = self.tactical_guard.guided_action(state, candidate_actions)
                if guided_action is not None:
                    return guided_action

            # 选择最大Q值的动作
            return masked_q.argmax().item()

    def store_transition(self, state: np.ndarray, action: int, reward: float,
                         next_state: np.ndarray, done: bool):
        """存储经验"""
        self.memory.push(state, action, reward, next_state, done)

    def train_step(self):
        """执行一步训练"""
        if len(self.memory) < self.batch_size:
            return 0.0

        # 采样
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)

        # 转换为张量
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # 计算当前Q值
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # 计算目标Q值 (Double DQN)
        with torch.no_grad():
            legal_mask = self._build_legal_mask(next_states)
            next_q_policy = self.policy_net(next_states).masked_fill(~legal_mask, -1e9)
            next_actions = next_q_policy.argmax(dim=1)
            # 使用target网络评估
            next_q_target = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q = rewards + (1 - dones) * self.gamma * next_q_target

        # 计算损失
        loss = nn.SmoothL1Loss()(current_q, target_q)

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        # 更新计数器
        self.train_step_count += 1

        # 定期更新目标网络
        if self.train_step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.update_count += 1

        # 衰减探索率
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return loss.item()

    def save(self, path: str):
        """保存模型"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else MODEL_DIR, exist_ok=True)
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'train_step_count': self.train_step_count,
        }, path)
        print(f"[{self.name}] Model saved to {path}")

    def load(self, path: str):
        """加载模型"""
        if not os.path.exists(path):
            print(f"[{self.name}] Model file not found: {path}")
            return

        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon_min)
        self.train_step_count = checkpoint.get('train_step_count', 0)
        print(f"[{self.name}] Model loaded from {path}")
