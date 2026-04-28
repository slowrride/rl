#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
改进的Dueling DQN智能体 v2

改进:
1. Dueling架构分离状态价值和优势函数
2. Prioritized Experience Replay (PER)
3. N-step returns减少偏差
4. 全局平均池化+1x1卷积替代巨大全连接层
5. v2: 更快的epsilon衰减，更合理的超参数
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
from typing import List, Optional, Tuple
import os
from collections import namedtuple

from .base_agent import BaseAgent
from .tactical_guard import TacticalGuard
import sys
sys.path.append('..')
from config import TrainConfig, BOARD_SIZE, MODEL_DIR

# 经验元组
Experience = namedtuple('Experience',
                      ['state', 'action', 'reward', 'next_state', 'done'])

# N-step经验元组
NStepExperience = namedtuple('NStepExperience',
                            ['state', 'action', 'reward', 'next_state', 'done'])


class ResidualBlock(nn.Module):
    """残差块"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = self.shortcut(x)
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return torch.relu(out)


class DuelingDQNetwork(nn.Module):
    """
    Dueling DQN网络结构（高效版）

    关键改进：使用全局平均池化(GAP) + 1x1卷积替代巨大的全连接层
    - Value流: GAP → FC → 标量（状态价值）
    - Advantage流: 1x1 Conv → 空间优势图（保留位置信息）
    - Q(s, a) = V(s) + (A(s, a) - mean(A(s, a)))
    """

    def __init__(self, board_size: int = 15):
        super().__init__()
        self.board_size = board_size

        # 卷积特征提取 - 使用残差块
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            ResidualBlock(64, 64),
            ResidualBlock(64, 128),
            ResidualBlock(128, 128),
        )

        # Value流: GAP → FC → 标量
        self.value_stream = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

        # Advantage流: 1x1 Conv → 空间优势图（保留位置信息）
        self.advantage_stream = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Flatten(),  # (batch, board_size * board_size)
        )

    def forward(self, x):
        """
        前向传播
        Args: x: (batch, 3, 15, 15)
        Returns: q_values: (batch, 225)
        """
        features = self.conv_layers(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        return q_values


class PrioritizedReplayBuffer:
    """优先级经验回放缓冲区"""

    def __init__(self, capacity: int = 50000, alpha: float = 0.6, beta: float = 0.4):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = 0.001
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(self, state, action, reward, next_state, done):
        max_priority = self.priorities.max() if self.size > 0 else 1.0
        if self.size < self.capacity:
            self.buffer.append(Experience(state, action, reward, next_state, done))
            self.size += 1
        else:
            self.buffer[self.pos] = Experience(state, action, reward, next_state, done)
        self.priorities[self.pos] = max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int) -> Tuple:
        if self.size == 0:
            return None

        priorities = self.priorities[:self.size]
        probs = priorities ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(self.size, batch_size, p=probs)

        samples = [self.buffer[i] for i in indices]
        states = np.array([s.state for s in samples])
        actions = np.array([s.action for s in samples])
        rewards = np.array([s.reward for s in samples])
        next_states = np.array([s.next_state for s in samples])
        dones = np.array([s.done for s in samples])

        # 重要性采样权重
        self.beta = min(1.0, self.beta + self.beta_increment)
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights = weights / weights.max()

        return states, actions, rewards, next_states, dones, indices, weights

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray):
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + 1e-6

    def __len__(self):
        return self.size


class NStepBuffer:
    """N-step回放缓冲区"""

    def __init__(self, n_step: int = 3, gamma: float = 0.99):
        self.n_step = n_step
        self.gamma = gamma
        self.buffer = deque(maxlen=n_step)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append(Experience(state, action, reward, next_state, done))

    def get_nstep_experience(self):
        if len(self.buffer) < self.n_step:
            return None

        state = self.buffer[0].state
        action = self.buffer[0].action
        next_state = self.buffer[-1].next_state
        done = self.buffer[-1].done

        reward = 0.0
        for i, exp in enumerate(self.buffer):
            reward += (self.gamma ** i) * exp.reward

        self.buffer.clear()
        return NStepExperience(state, action, reward, next_state, done)

    def reset(self):
        self.buffer.clear()

    def is_ready(self):
        return len(self.buffer) >= self.n_step

    def get_remaining(self):
        """获取缓冲区中剩余的经验（episode结束时调用）"""
        experiences = list(self.buffer)
        self.buffer.clear()
        return experiences


class DuelingDQNAgent(BaseAgent):
    """
    Dueling DQN智能体（优化版v2）

    优化点:
    - GAP+1x1Conv架构，参数量降低100倍
    - 更快的epsilon衰减，更快收敛
    - 更大的学习率初始值
    """

    def __init__(self, board_size: int = BOARD_SIZE,
                 lr: float = 5e-4,
                 gamma: float = 0.99,
                 epsilon: float = 1.0,
                 epsilon_min: float = 0.05,
                 epsilon_decay: float = 0.999,
                 batch_size: int = 128,
                 memory_size: int = 50000,
                 target_update: int = 500,
                 n_step: int = 3,
                 use_per: bool = True,
                 name: str = "DuelingDQN"):
        super().__init__(name)

        self.board_size = board_size
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update
        self.n_step = n_step
        self.use_per = use_per

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[{name}] Using device: {self.device}")

        # 网络
        self.policy_net = DuelingDQNetwork(board_size).to(self.device)
        self.target_net = DuelingDQNetwork(board_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # 优化器
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr, eps=1e-5)

        # 经验回放
        if use_per:
            self.memory = PrioritizedReplayBuffer(memory_size, alpha=0.6, beta=0.4)
        else:
            from .dqn_agent import ReplayBuffer
            self.memory = ReplayBuffer(memory_size)
        self.tactical_guard = TacticalGuard(board_size)
        self.eval_candidate_top_k = min(20, board_size * board_size)

        # N-step缓冲区
        self.nstep_buffer = NStepBuffer(n_step, gamma)

        # 训练计数器
        self.train_step_count = 0
        self.update_count = 0

    @staticmethod
    def _build_legal_mask(states: torch.Tensor) -> torch.Tensor:
        occupied = states[:, 0] + states[:, 1]
        return occupied.view(states.shape[0], -1) < 0.5

    def select_action(self, state: np.ndarray, legal_actions: List[int],
                      training: bool = True) -> int:
        if not legal_actions:
            raise ValueError("No legal actions available")

        if not training:
            guarded_action = self.tactical_guard.select_action(state, legal_actions)
            if guarded_action is not None:
                return guarded_action

        if training and random.random() < self.epsilon:
            return random.choice(legal_actions)

        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor).squeeze(0)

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
            return masked_q.argmax().item()

    def store_transition(self, state: np.ndarray, action: int, reward: float,
                         next_state: np.ndarray, done: bool):
        """存储经验（带N-step处理）"""
        self.nstep_buffer.push(state, action, reward, next_state, done)

        if self.nstep_buffer.is_ready():
            nstep_exp = self.nstep_buffer.get_nstep_experience()
            self.memory.push(nstep_exp.state, nstep_exp.action,
                            nstep_exp.reward, nstep_exp.next_state,
                            nstep_exp.done)

        if done:
            remaining = self.nstep_buffer.get_remaining()
            for exp in remaining:
                self.memory.push(exp.state, exp.action,
                                exp.reward, exp.next_state,
                                exp.done)
            self.nstep_buffer.reset()

    def train_step(self):
        """执行一步训练"""
        if len(self.memory) < self.batch_size:
            return 0.0

        if self.use_per:
            result = self.memory.sample(self.batch_size)
            if result is None:
                return 0.0
            states, actions, rewards, next_states, dones, indices, weights = result
            weights_tensor = torch.FloatTensor(weights).unsqueeze(1).to(self.device)
        else:
            states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
            weights_tensor = None

        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # 当前Q值
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Double DQN目标Q值
        with torch.no_grad():
            legal_mask = self._build_legal_mask(next_states)
            next_q_policy = self.policy_net(next_states).masked_fill(~legal_mask, -1e9)
            next_actions = next_q_policy.argmax(dim=1)
            next_q_target = self.target_net(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q = rewards + (1 - dones) * (self.gamma ** self.n_step) * next_q_target

        # 损失
        loss = nn.SmoothL1Loss(reduction='none')(current_q, target_q)

        if weights_tensor is not None:
            loss = (loss * weights_tensor.squeeze(1)).mean()
        else:
            loss = loss.mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()

        # 更新PER优先级
        if self.use_per:
            td_errors = (current_q - target_q).abs().detach().cpu().numpy()
            self.memory.update_priorities(indices, td_errors)

        self.train_step_count += 1

        # 更新目标网络
        if self.train_step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            self.update_count += 1

        # 衰减探索率
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return loss.item()

    def save(self, path: str):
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
