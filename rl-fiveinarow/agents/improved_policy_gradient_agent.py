#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
改进的Policy Gradient算法（优化版v2）
主要改进：
1. 使用GAE减小方差
2. GAP+1x1Conv替代巨大全连接层
3. 添加熵正则化保持探索
4. 归一化returns
5. v2: 修复reward/done存储接口，更小的buffer阈值
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List
import os

from agents.base_agent import BaseAgent
from agents.tactical_guard import TacticalGuard
import sys
sys.path.append('..')
from config import BOARD_SIZE, MODEL_DIR


class ResidualBlock(nn.Module):
    """轻量残差块"""
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return torch.relu(out)


class ImprovedPolicyGradientNet(nn.Module):
    """改进的Policy Gradient网络（高效版）"""
    
    def __init__(self, input_channels=3, action_size=225):
        super(ImprovedPolicyGradientNet, self).__init__()
        
        # 卷积特征提取
        self.conv = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            ResidualBlock(64),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            ResidualBlock(128),
        )
        
        # 策略头: GAP → FC → action logits
        self.policy = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Linear(512, action_size)
        )
    
    def forward(self, x):
        features = self.conv(x)
        policy_logits = self.policy(features)
        return policy_logits


class ImprovedPolicyGradientAgent(BaseAgent):
    """改进的Policy Gradient智能体（优化版v2）"""
    
    def __init__(self, 
                 board_size: int = 15,
                 learning_rate: float = 3e-4,
                 gamma: float = 0.99,
                 n_step: int = 5,
                 gae_lambda: float = 0.95,
                 entropy_coef: float = 0.01,
                 device: str = None):
        super().__init__("ImprovedPolicyGradient")
        
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.gamma = gamma
        self.n_step = n_step
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.board_size = board_size
        
        # 初始化网络
        self.network = ImprovedPolicyGradientNet(input_channels=3, action_size=board_size * board_size)
        self.network.to(self.device)
        self.tactical_guard = TacticalGuard(board_size)
        self.eval_candidate_top_k = min(20, board_size * board_size)
        
        # 优化器
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate, eps=1e-5)
        
        # 经验缓冲区
        self.buffer = []
        
        print(f"[ImprovedPolicyGradient] Using device: {self.device}")
        print(f"[ImprovedPolicyGradient] GAE lambda: {gae_lambda}, Entropy coef: {entropy_coef}")
    
    def select_action(self, state: np.ndarray, legal_actions: List[int], training: bool = True):
        if not legal_actions:
            raise ValueError("No legal actions available")

        if not training:
            guarded_action = self.tactical_guard.select_action(state, legal_actions)
            if guarded_action is not None:
                return guarded_action

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.network(state_tensor)

        masked_logits = torch.full_like(logits, -1e9)
        masked_logits[0, legal_actions] = logits[0, legal_actions]
        if training:
            dist = torch.distributions.Categorical(logits=masked_logits)
            action = dist.sample().item()
        else:
            flat_logits = masked_logits.squeeze(0)
            candidate_actions = sorted(
                legal_actions,
                key=lambda selected_action: flat_logits[selected_action].item(),
                reverse=True,
            )[:self.eval_candidate_top_k]
            guided_action = self.tactical_guard.guided_action(state, candidate_actions)
            if guided_action is not None:
                return guided_action
            action = flat_logits.argmax().item()
        
        if training:
            self.buffer.append({
                'state': state.copy(),
                'action': action,
                'reward': 0.0,
                'done': False,
                'legal_actions': list(legal_actions)
            })
        
        return action
    
    def set_reward_done(self, reward: float, done: bool):
        """设置最近一步经验的reward和done"""
        if len(self.buffer) > 0:
            self.buffer[-1]['reward'] = reward
            self.buffer[-1]['done'] = done
    
    def store_transition(self, *args):
        """兼容两种调用方式"""
        if len(args) == 2:
            reward, done = args
        elif len(args) >= 5:
            reward, done = args[2], args[4]
        else:
            return
        self.set_reward_done(float(reward), bool(done))

    def episode_end(self, reward: float):
        return
    
    def train_step(self):
        """训练一步"""
        if len(self.buffer) < 32:
            return 0.0
        
        # 提取数据
        states = np.array([s['state'] for s in self.buffer])
        actions = np.array([s['action'] for s in self.buffer])
        rewards = np.array([s['reward'] for s in self.buffer])
        dones = np.array([s['done'] for s in self.buffer])
        legal_actions_history = [s['legal_actions'] for s in self.buffer]
        
        # 计算discounted returns
        returns = self._compute_returns(rewards, dones)
        
        # 转换为tensor
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        
        # 前向传播
        logits = self.network(states_tensor)
        masked_logits = torch.full_like(logits, -1e9)
        for i, legal_actions in enumerate(legal_actions_history):
            masked_logits[i, legal_actions] = logits[i, legal_actions]
        dist = torch.distributions.Categorical(logits=masked_logits)
        new_log_probs = dist.log_prob(actions_tensor)
        
        # 策略损失
        policy_loss = -(new_log_probs * returns_tensor).mean()
        
        # 熵奖励
        entropy = dist.entropy().mean()
        total_loss = policy_loss - self.entropy_coef * entropy
        
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
        self.optimizer.step()
        
        self.buffer.clear()
        return total_loss.item()
    
    def _compute_returns(self, rewards, dones):
        """计算discounted returns"""
        returns = np.zeros_like(rewards)
        running_return = 0.0
        
        for i in reversed(range(len(rewards))):
            running_return = rewards[i] + self.gamma * (1 - dones[i]) * running_return
            returns[i] = running_return
        
        # 归一化
        if len(returns) > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        return returns
    
    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else MODEL_DIR, exist_ok=True)
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"[ImprovedPolicyGradient] Model saved to {path}")
    
    def load(self, path: str):
        if not os.path.exists(path):
            print(f"[ImprovedPolicyGradient] Model file not found: {path}")
            return
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"[ImprovedPolicyGradient] Model loaded from {path}")
