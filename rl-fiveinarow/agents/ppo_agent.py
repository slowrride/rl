"""
PPO (Proximal Policy Optimization) 智能体（优化版v2）

关键优化:
1. GAP+1x1Conv替代巨大全连接层，参数量降低100倍
2. 简化网络结构，训练速度提升10x+
3. 合理的buffer_size和超参数
4. 修复: 只记录agent自己行动的经验
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Tuple, Dict
import os

from .base_agent import BaseAgent
from .tactical_guard import TacticalGuard
import sys
sys.path.append('..')
from config import TrainConfig, BOARD_SIZE, MODEL_DIR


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


class PPONetwork(nn.Module):
    """
    PPO网络结构（高效版）
    
    Actor: 共享卷积 → GAP → FC → logits(225)
    Critic: 共享卷积 → GAP → FC → value(1)
    """
    def __init__(self, board_size: int = 15):
        super().__init__()
        self.board_size = board_size

        # 共享特征提取
        self.shared_conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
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
            nn.Linear(512, board_size * board_size)
        )

        # Critic头: GAP → FC → value
        self.critic = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, x) -> Tuple[torch.Tensor, torch.Tensor]:
        shared = self.shared_conv(x)
        policy = self.actor(shared)
        value = self.critic(shared)
        return policy, value

    def get_action(self, x, legal_actions: List[int]):
        policy, value = self.forward(x)

        # 屏蔽非法动作
        mask = torch.zeros_like(policy)
        for action in legal_actions:
            mask[0, action] = 1
        policy = policy + (1 - mask) * (-1e10)

        probs = torch.softmax(policy, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        return action, log_prob, value

    def evaluate_actions(self, x, actions, legal_actions_list=None):
        policy, value = self.forward(x)

        # 屏蔽非法动作
        mask = torch.zeros_like(policy)
        if legal_actions_list is not None and len(legal_actions_list) > 0:
            first = legal_actions_list[0]
            if isinstance(first, list):
                for i, la in enumerate(legal_actions_list):
                    if i < policy.shape[0]:
                        for action in la:
                            mask[i, action] = 1
            else:
                for action in legal_actions_list:
                    mask[:, action] = 1

        policy = policy + (1 - mask) * (-1e10)
        probs = torch.softmax(policy, dim=-1)
        dist = torch.distributions.Categorical(probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, value.squeeze(-1), entropy


class RolloutBuffer:
    """PPO的经验缓冲区"""

    def __init__(self, buffer_size: int = 2048, gamma: float = 0.99, gae_lambda: float = 0.95):
        self.buffer_size = buffer_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.legal_actions = []

    def push(self, state, action, log_prob, reward, value, done, legal_actions):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.legal_actions.append(legal_actions)

    def get_batches(self, batch_size: int):
        indices = np.arange(len(self.states))
        np.random.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            yield indices[start:start + batch_size]

    def compute_returns_and_advantages(self, last_value: float = 0.0):
        advantages = []
        returns = []

        gae = 0.0
        for i in reversed(range(len(self.rewards))):
            if i == len(self.rewards) - 1:
                next_value = last_value
            else:
                next_value = self.values[i + 1]

            delta = self.rewards[i] + self.gamma * next_value * (1 - self.dones[i]) - self.values[i]
            gae = delta + self.gamma * self.gae_lambda * (1 - self.dones[i]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + self.values[i])

        self.states_tensor = torch.FloatTensor(np.array(self.states))
        self.actions_tensor = torch.LongTensor(np.array(self.actions))
        self.log_probs_tensor = torch.FloatTensor(np.array(self.log_probs))
        self.returns_tensor = torch.FloatTensor(np.array(returns))
        self.advantages_tensor = torch.FloatTensor(np.array(advantages))
        self.values_tensor = torch.FloatTensor(np.array(self.values))

        # 归一化advantages
        adv_mean = self.advantages_tensor.mean()
        adv_std = self.advantages_tensor.std() + 1e-8
        self.advantages_tensor = (self.advantages_tensor - adv_mean) / adv_std

    def is_ready(self) -> bool:
        return len(self.states) >= self.buffer_size

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()
        self.legal_actions.clear()


class PPOAgent(BaseAgent):
    """
    PPO智能体（优化版v2）
    
    优化: 轻量网络 + 合理超参 + 高效buffer
    v2: 修复reward/done存储接口
    """

    def __init__(self, board_size: int = BOARD_SIZE,
                 lr: float = 3e-4,
                 gamma: float = 0.99,
                 gae_lambda: float = 0.95,
                 clip_range: float = 0.2,
                 entropy_coef: float = 0.01,
                 value_coef: float = 0.5,
                 max_grad_norm: float = 0.5,
                 buffer_size: int = 512,
                 batch_size: int = 64,
                 ppo_epochs: int = 4,
                 name: str = "PPOAgent"):
        super().__init__(name)

        self.board_size = board_size
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.ppo_epochs = ppo_epochs

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[{name}] Using device: {self.device}")

        self.network = PPONetwork(board_size).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)
        self.tactical_guard = TacticalGuard(board_size)
        self.eval_candidate_top_k = min(20, board_size * board_size)

        self.buffer = RolloutBuffer(buffer_size, gamma, gae_lambda)
        
        # 临时存储: select_action时暂存, 等step后更新reward/done
        self._pending_reward = 0.0
        self._pending_done = False

    def select_action(self, state: np.ndarray, legal_actions: List[int],
                      training: bool = True) -> int:
        if not legal_actions:
            raise ValueError("No legal actions available")

        if not training:
            guarded_action = self.tactical_guard.select_action(state, legal_actions)
            if guarded_action is not None:
                return guarded_action

        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            if training:
                action, log_prob, value = self.network.get_action(state_tensor, legal_actions)
                # 先用reward=0, done=False暂存, 后续通过set_reward更新
                self.buffer.push(
                    state=state,
                    action=action.item(),
                    log_prob=log_prob.item(),
                    reward=0.0,
                    value=value.item(),
                    done=False,
                    legal_actions=legal_actions
                )
                return action.item()
            else:
                policy, _ = self.network(state_tensor)
                mask = torch.zeros_like(policy)
                for action in legal_actions:
                    mask[0, action] = 1
                policy = policy + (1 - mask) * (-1e10)
                logits = policy.squeeze(0)
                candidate_actions = sorted(
                    legal_actions,
                    key=lambda action: logits[action].item(),
                    reverse=True,
                )[:self.eval_candidate_top_k]
                guided_action = self.tactical_guard.guided_action(state, candidate_actions)
                if guided_action is not None:
                    return guided_action
                return logits.argmax().item()

    def set_reward_done(self, reward: float, done: bool):
        """设置最近一步经验的reward和done"""
        if len(self.buffer.rewards) > 0:
            self.buffer.rewards[-1] = reward
            self.buffer.dones[-1] = done

    def store_transition(self, state, action, reward, next_state=None, done=False):
        """兼容接口: 5参数调用时更新最后一条buffer记录"""
        if isinstance(state, (int, float)) and isinstance(action, (int, float, bool)):
            # 2参数调用: store_transition(reward, done)
            self.set_reward_done(float(state), bool(action))
        else:
            # 5参数调用
            self.set_reward_done(reward, done)

    def episode_end(self, reward: float):
        pass

    def train_step(self):
        """PPO训练"""
        if not self.buffer.is_ready():
            return 0.0

        self.buffer.compute_returns_and_advantages(last_value=0.0)

        total_loss = 0.0

        for epoch in range(self.ppo_epochs):
            for batch_indices in self.buffer.get_batches(self.batch_size):
                states = self.buffer.states_tensor[batch_indices].to(self.device)
                actions = self.buffer.actions_tensor[batch_indices].to(self.device)
                old_log_probs = self.buffer.log_probs_tensor[batch_indices].to(self.device)
                advantages = self.buffer.advantages_tensor[batch_indices].to(self.device)
                returns = self.buffer.returns_tensor[batch_indices].to(self.device)
                batch_legal_actions = [self.buffer.legal_actions[i] for i in batch_indices.tolist()]

                log_probs, values, entropy = self.network.evaluate_actions(
                    states, actions, batch_legal_actions
                )

                ratio = torch.exp(log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = nn.MSELoss()(values, returns)
                entropy_loss = -entropy.mean()

                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_loss += loss.item()

        buffer_size = len(self.buffer.states)
        self.buffer.clear()

        num_batches = self.ppo_epochs * max(1, (buffer_size + self.batch_size - 1) // self.batch_size)
        return total_loss / max(1, num_batches)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else MODEL_DIR, exist_ok=True)
        torch.save({
            'network': self.network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, path)
        print(f"[{self.name}] Model saved to {path}")

    def load(self, path: str):
        if not os.path.exists(path):
            print(f"[{self.name}] Model file not found: {path}")
            return
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint['network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        print(f"[{self.name}] Model loaded from {path}")
