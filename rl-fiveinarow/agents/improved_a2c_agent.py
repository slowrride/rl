#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
改进的A2C算法（优化版v2）
主要改进：
1. 使用GAE (Generalized Advantage Estimation) 减小方差
2. GAP+1x1Conv替代巨大全连接层，参数量大幅降低
3. 简化网络结构，提高训练速度
4. v2: 修复reward/done存储接口，更小的buffer阈值
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import List, Tuple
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


class ImprovedA2CNet(nn.Module):
    """改进的A2C网络（高效版：GAP替代巨大FC层）"""
    
    def __init__(self, input_channels=3, action_size=225):
        super(ImprovedA2CNet, self).__init__()
        
        # 共享的卷积特征提取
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
        
        # Actor头: GAP → FC → action logits
        self.actor = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 512),
            nn.ReLU(),
            nn.Linear(512, action_size)
        )
        
        # Critic头: GAP → FC → value
        self.critic = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
    
    def forward(self, x):
        features = self.conv(x)
        policy_logits = self.actor(features)
        value = self.critic(features).squeeze(-1)
        return policy_logits, value
    
    def get_action(self, x, legal_actions):
        policy_logits, value = self.forward(x)
        
        # 屏蔽非法动作
        legal_mask = torch.zeros_like(policy_logits)
        legal_mask[:, legal_actions] = 1.0
        policy_logits = policy_logits + (1 - legal_mask) * (-1e10)
        
        probs = F.softmax(policy_logits, dim=1)
        action = torch.multinomial(probs, num_samples=1).squeeze(1)
        log_prob = torch.log(probs.gather(1, action.unsqueeze(1)).squeeze(1) + 1e-8)
        
        return action, log_prob, value


class ImprovedA2CAgent(BaseAgent):
    """改进的A2C智能体（优化版v2）"""
    
    def __init__(self, 
                 board_size: int = 15,
                 learning_rate: float = 3e-4,
                 gamma: float = 0.99,
                 n_step: int = 5,
                 gae_lambda: float = 0.95,
                 entropy_coef: float = 0.01,
                 value_coef: float = 0.5,
                 num_epochs: int = 4,
                 batch_size: int = 64,
                 device: str = None):
        super().__init__("ImprovedA2C")
        
        self.device = torch.device(device if device else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.gamma = gamma
        self.n_step = n_step
        self.gae_lambda = gae_lambda
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.board_size = board_size
        
        # 初始化网络
        self.network = ImprovedA2CNet(input_channels=3, action_size=board_size * board_size)
        self.network.to(self.device)
        self.tactical_guard = TacticalGuard(board_size)
        self.eval_candidate_top_k = min(20, board_size * board_size)
        
        # 优化器
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate, eps=1e-5)
        
        # 经验缓冲区
        self.buffer = []
        
        print(f"[ImprovedA2C] Using device: {self.device}")
        print(f"[ImprovedA2C] n-step: {n_step}, GAE lambda: {gae_lambda}")
    
    def select_action(self, state: np.ndarray, legal_actions: List[int], training: bool = True):
        if not legal_actions:
            raise ValueError("No legal actions available")

        if not training:
            guarded_action = self.tactical_guard.select_action(state, legal_actions)
            if guarded_action is not None:
                return guarded_action

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if training:
                action, _, value = self.network.get_action(state_tensor, legal_actions)
                action = action.item()
                value = value.item()
            else:
                policy_logits, value = self.network(state_tensor)
                masked_logits = torch.full_like(policy_logits, -1e9)
                masked_logits[0, legal_actions] = policy_logits[0, legal_actions]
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
                value = value.item()
        
        if training:
            self.buffer.append({
                'state': state.copy(),
                'action': action,
                'value': value,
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
        if len(self.buffer) < self.batch_size:
            return 0.0
        
        # 提取数据
        states = np.array([s['state'] for s in self.buffer])
        actions = np.array([s['action'] for s in self.buffer])
        values = np.array([s['value'] for s in self.buffer])
        rewards = np.array([s['reward'] for s in self.buffer])
        dones = np.array([s['done'] for s in self.buffer])
        legal_actions_history = [s['legal_actions'] for s in self.buffer]
        
        # 计算GAE和returns
        advantages, returns = self._compute_gae(rewards, values, dones)
        
        # 转换为tensor
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        
        total_loss = 0.0
        
        # 多轮更新
        for epoch in range(self.num_epochs):
            indices = np.arange(len(self.buffer))
            np.random.shuffle(indices)
            
            for start in range(0, len(indices), self.batch_size):
                batch_indices = indices[start:start + self.batch_size]
                
                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                
                batch_legal_actions = [legal_actions_history[i] for i in batch_indices]
                policy_logits, new_values = self.network(batch_states)

                masked_logits = torch.full_like(policy_logits, -1e9)
                for i, legal_actions in enumerate(batch_legal_actions):
                    masked_logits[i, legal_actions] = policy_logits[i, legal_actions]
                dist = torch.distributions.Categorical(logits=masked_logits)
                log_probs = dist.log_prob(batch_actions)
                policy_loss = -(log_probs * batch_advantages.detach()).mean()
                
                # 价值损失
                value_loss = F.mse_loss(new_values, batch_returns)
                
                # 熵奖励
                entropy = dist.entropy().mean()
                
                # 总损失
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()
                
                total_loss += loss.item()
        
        buffer_len = len(self.buffer)
        self.buffer.clear()
        
        num_batches = max(1, buffer_len // self.batch_size)
        return total_loss / (self.num_epochs * num_batches)
    
    def _compute_gae(self, rewards, values, dones):
        advantages = []
        gae = 0.0
        
        for i in reversed(range(len(rewards))):
            if i == len(rewards) - 1:
                next_value = 0.0
            else:
                next_value = values[i + 1]
            
            delta = rewards[i] + self.gamma * next_value * (1 - dones[i]) - values[i]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[i]) * gae
            advantages.insert(0, gae)
        
        advantages = np.array(advantages)
        returns = advantages + values
        
        # 归一化advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages, returns
    
    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else MODEL_DIR, exist_ok=True)
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"[ImprovedA2C] Model saved to {path}")
    
    def load(self, path: str):
        if not os.path.exists(path):
            print(f"[ImprovedA2C] Model file not found: {path}")
            return
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"[ImprovedA2C] Model loaded from {path}")
