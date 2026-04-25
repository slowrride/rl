"""
训练器 - 统一管理训练流程
"""
import os
import json
from datetime import datetime
from typing import Dict, List, Optional
import numpy as np

import sys

sys.path.append('..')
from env.fiveinarow_env import FiveInARowEnv
from env.improved_reward_env import ImprovedRewardEnv
from agents.base_agent import BaseAgent
from agents.random_agent import RandomAgent
from agents.greedy_agent import GreedyAgent
from agents.dqn_agent import DQNAgent
from agents.policy_gradient_agent import PolicyGradientAgent
from agents.a2c_agent import A2CAgent
from training.self_play import SelfPlayEngine, IterativeSelfPlay
from training.evaluator import Evaluator
from training.plot_utils import save_json, save_metric_curves
from config import TrainConfig, BOARD_SIZE, MODEL_DIR


class Trainer:
    """
    统一训练管理器

    支持多种算法的训练、评估和对比
    """

    AGENT_CLASSES = {
        "dqn": DQNAgent,
        "pg": PolicyGradientAgent,
        "a2c": A2CAgent,
        "random": RandomAgent,
        "greedy": GreedyAgent,
    }

    def __init__(self, save_dir: str = None, use_improved_reward: bool = True,
                 plot_interval: int = 1000):
        self.use_improved_reward = use_improved_reward
        self.plot_interval = plot_interval
        if use_improved_reward:
            self.env = ImprovedRewardEnv(BOARD_SIZE, use_intermediate_reward=True)
        else:
            self.env = FiveInARowEnv(BOARD_SIZE)
        self.save_dir = save_dir or MODEL_DIR
        os.makedirs(self.save_dir, exist_ok=True)

        # 创建时间戳子目录
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(self.save_dir, self.timestamp)
        os.makedirs(self.run_dir, exist_ok=True)

        self.training_history = []

    def create_agent(self, agent_type: str, **kwargs) -> BaseAgent:
        """创建智能体"""
        if agent_type not in self.AGENT_CLASSES:
            raise ValueError(f"Unknown agent type: {agent_type}. "
                             f"Available: {list(self.AGENT_CLASSES.keys())}")

        agent_class = self.AGENT_CLASSES[agent_type]
        return agent_class(**kwargs)

    def train_single_agent(self, agent_type: str,
                           num_games: int = TrainConfig.NUM_EPISODES,
                           opponent_type: str = "random",
                           **agent_kwargs) -> Dict:
        """
        训练单个智能体

        Args:
            agent_type: 智能体类型
            num_games: 训练局数
            opponent_type: 对手类型
            **agent_kwargs: 智能体参数

        Returns:
            训练结果字典
        """
        print(f"\n{'=' * 60}")
        print(f"Training {agent_type} agent against {opponent_type}")
        print(f"{'=' * 60}\n")

        # 创建智能体
        agent = self.create_agent(agent_type, **agent_kwargs)
        opponent = self.create_agent(opponent_type)

        # 训练
        engine = SelfPlayEngine(self.env, agent, opponent)
        save_path = os.path.join(self.run_dir, f"{agent_type}")

        def on_progress(snapshot: Dict):
            partial_result = dict(snapshot)
            partial_result["agent_type"] = agent_type
            partial_result["opponent_type"] = opponent_type
            partial_result["num_games"] = num_games
            self._save_single_agent_artifacts(agent_type, partial_result)

        result = engine.self_play_training(
            num_games=num_games,
            save_path=save_path,
            plot_interval=self.plot_interval,
            progress_callback=on_progress,
        )

        # 评估
        evaluator = Evaluator(self.env)
        random_eval = evaluator.evaluate(agent, opponent_type="random", num_games=100)
        greedy_eval = evaluator.evaluate(agent, opponent_type="greedy", num_games=100)

        # 记录结果
        result["eval"] = {
            "random": random_eval,
            "greedy": greedy_eval
        }
        result["agent_type"] = agent_type
        result["opponent_type"] = opponent_type
        result["num_games"] = num_games

        self._save_single_agent_artifacts(agent_type, result)
        self.training_history.append(result)
        self._save_history()

        return result

    def train_iterative_self_play(self, agent_type: str = "dqn",
                                  num_iterations: int = 10,
                                  games_per_iteration: int = 1000,
                                  **agent_kwargs) -> Dict:
        """
        迭代式自博弈训练

        Args:
            agent_type: 智能体类型
            num_iterations: 迭代次数
            games_per_iteration: 每次迭代训练局数
            **agent_kwargs: 智能体参数

        Returns:
            训练结果
        """
        print(f"\n{'=' * 60}")
        print(f"Iterative Self-Play Training: {agent_type}")
        print(f"Iterations: {num_iterations}, Games per iteration: {games_per_iteration}")
        print(f"{'=' * 60}\n")

        iterative = IterativeSelfPlay(
            self.env,
            self.AGENT_CLASSES[agent_type],
            agent_kwargs,
            save_dir=self.run_dir
        )

        history = iterative.train(num_iterations, games_per_iteration)

        result = {
            "agent_type": agent_type,
            "num_iterations": num_iterations,
            "history": history,
            "best_agent_path": os.path.join(self.run_dir, "best_final.pth")
        }

        self._save_iterative_artifacts(agent_type, result)
        self.training_history.append(result)
        self._save_history()

        return result

    def compare_agents(self, agent_types: List[str],
                       num_games: int = 100,
                       **kwargs) -> Dict:
        """
        对比多个智能体

        Args:
            agent_types: 智能体类型列表
            num_games: 每对对战的局数

        Returns:
            对比结果
        """
        print(f"\n{'=' * 60}")
        print(f"Comparing agents: {agent_types}")
        print(f"{'=' * 60}\n")

        evaluator = Evaluator(self.env)
        results = {}

        # 每对智能体对战
        for i, agent1_type in enumerate(agent_types):
            for agent2_type in agent_types[i + 1:]:
                agent1 = self.create_agent(agent1_type, **kwargs)
                agent2 = self.create_agent(agent2_type, **kwargs)

                stats = evaluator.evaluate_against_agent(agent1, agent2, num_games)
                key = f"{agent1_type}_vs_{agent2_type}"
                results[key] = stats
                print(f"{agent1_type} vs {agent2_type}: "
                      f"Win={stats['win_rate']:.1%}, "
                      f"Draw={stats['draw_rate']:.1%}")

        return results

    def run_all(self, num_games: int = 5000):
        """运行所有智能体的训练和对比"""
        results = {}

        # 训练每种算法
        for agent_type in ["dqn", "pg", "a2c"]:
            print(f"\n\n{'#' * 60}")
            print(f"# Training {agent_type.upper()}")
            print(f"{'#' * 60}")

            result = self.train_single_agent(agent_type, num_games=num_games)
            results[agent_type] = result

        # 对比所有智能体
        print(f"\n\n{'#' * 60}")
        print("# Comparing All Agents")
        print(f"{'#' * 60}")

        comparison = self.compare_agents(["random", "greedy", "dqn", "pg", "a2c"],
                                         num_games=100)
        results["comparison"] = comparison

        return results

    def _save_history(self):
        """保存训练历史"""
        history_path = os.path.join(self.run_dir, "training_history.json")

        # 转换为可序列化格式
        serializable_history = []
        for record in self.training_history:
            serializable_record = {}
            for k, v in record.items():
                if isinstance(v, (int, float, str, bool)):
                    serializable_record[k] = v
                elif isinstance(v, dict):
                    serializable_record[k] = {kk: vv for kk, vv in v.items()
                                              if isinstance(vv, (int, float, str, bool))}
            serializable_history.append(serializable_record)

        with open(history_path, 'w') as f:
            json.dump(serializable_history, f, indent=2)

    def _save_single_agent_artifacts(self, agent_type: str, result: Dict):
        """保存单智能体训练指标和曲线。"""
        save_json(os.path.join(self.run_dir, f"{agent_type}_training_summary.json"), result)
        history = result.get("history", [])
        save_metric_curves(
            self.run_dir,
            f"{agent_type}_training_curves",
            history,
            title=f"{agent_type.upper()} Training Curves",
            x_key="game",
            groups=[
                ("Win/Loss Rate", [
                    ("overall_win_rate", "overall win rate"),
                    ("interval_win_rate", "interval win rate"),
                    ("interval_loss_rate", "interval loss rate"),
                    ("interval_draw_rate", "interval draw rate"),
                ]),
                ("Optimization", [
                    ("avg_loss", "avg loss"),
                    ("epsilon", "epsilon"),
                ]),
            ],
        )

    def _save_iterative_artifacts(self, agent_type: str, result: Dict):
        """保存迭代自博弈指标和曲线。"""
        save_json(os.path.join(self.run_dir, f"{agent_type}_iterative_summary.json"), result)
        points = []
        for point in result.get("history", []):
            points.append({
                "iteration": point["iteration"],
                "win_rate": point["win_rate"],
                "updated": 1.0 if point["updated"] else 0.0,
            })
        save_metric_curves(
            self.run_dir,
            f"{agent_type}_iterative_curves",
            points,
            title=f"{agent_type.upper()} Iterative Self-Play",
            x_key="iteration",
            groups=[
                ("Iteration Performance", [
                    ("win_rate", "win rate vs best"),
                    ("updated", "updated best model"),
                ]),
            ],
        )

    def load_agent(self, agent_type: str, path: str) -> BaseAgent:
        """加载已训练的智能体"""
        agent = self.create_agent(agent_type)
        agent.load(path)
        return agent
