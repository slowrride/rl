"""
评估器 - 评估智能体性能
"""
import numpy as np
from typing import Dict, List, Optional
from tqdm import tqdm

import sys

sys.path.append('..')
from env.fiveinarow_env import FiveInARowEnv
from agents.base_agent import BaseAgent
from agents.random_agent import RandomAgent
from agents.greedy_agent import GreedyAgent


class Evaluator:
    """
    智能体评估器

    提供多种评估方式:
    - 与固定对手对战
    - 多个智能体互相对战
    - 详细统计信息
    """

    def __init__(self, env: FiveInARowEnv = None):
        self.env = env or FiveInARowEnv()

        # 预定义对手
        self.opponents = {
            "random": RandomAgent(),
            "greedy": GreedyAgent(),
        }

    def evaluate(self, agent: BaseAgent, opponent_type: str = "random",
                 num_games: int = 100) -> Dict:
        """
        评估智能体对指定对手的表现

        Args:
            agent: 待评估智能体
            opponent_type: 对手类型
            num_games: 对战局数

        Returns:
            统计字典
        """
        opponent = self.opponents.get(opponent_type, RandomAgent())
        return self.evaluate_against_agent(agent, opponent, num_games)

    def evaluate_against_agent(self, agent: BaseAgent, opponent: BaseAgent,
                               num_games: int = 100) -> Dict:
        """
        评估智能体对指定对手智能体的表现
        """
        stats = {
            "wins": 0, "losses": 0, "draws": 0,
            "total_moves": 0, "games": num_games
        }

        # 交替执黑
        for i in tqdm(range(num_games), desc=f"Evaluating vs {opponent.name}"):
            agent_first = (i % 2 == 0)
            result, moves = self._play_game(agent, opponent, agent_first)

            if result == 1:
                stats["wins"] += 1
            elif result == -1:
                stats["losses"] += 1
            else:
                stats["draws"] += 1
            stats["total_moves"] += moves

        stats["win_rate"] = stats["wins"] / num_games
        stats["loss_rate"] = stats["losses"] / num_games
        stats["draw_rate"] = stats["draws"] / num_games
        stats["avg_moves"] = stats["total_moves"] / num_games if num_games > 0 else 0

        return stats

    def _play_game(self, agent: BaseAgent, opponent: BaseAgent,
                   agent_first: bool = True) -> tuple[int, int]:
        """
        进行一局评估游戏

        Returns:
            1: agent胜, -1: opponent胜, 0: 平局
        """
        state = self.env.reset()
        done = False
        moves = 0

        while not done:
            legal_actions = self.env.get_legal_actions()

            if self.env.current_player.value == (1 if agent_first else 2):
                action = agent.select_action(state, legal_actions, training=False)
            else:
                action = opponent.select_action(state, legal_actions, training=False)

            state, reward, done, info = self.env.step(action)
            moves += 1

        # 判断结果
        winner_name = info.get("winner")
        agent_color = "BLACK" if agent_first else "WHITE"
        opponent_color = "WHITE" if agent_first else "BLACK"

        if winner_name == agent_color:
            return 1, moves
        elif winner_name == opponent_color:
            return -1, moves
        else:
            return 0, moves

    def detailed_analysis(self, agent: BaseAgent, opponent_type: str = "random",
                          num_games: int = 100) -> Dict:
        """
        详细分析智能体表现
        """
        stats = {
            "wins": 0, "losses": 0, "draws": 0,
            "wins_as_black": 0, "wins_as_white": 0,
            "moves_to_win": [], "moves_to_lose": [],
            "early_wins": 0,  # 30步内获胜
        }

        opponent = self.opponents.get(opponent_type, RandomAgent())

        for i in tqdm(range(num_games), desc="Detailed analysis"):
            agent_first = (i % 2 == 0)
            state = self.env.reset()
            done = False
            moves = 0

            while not done:
                legal_actions = self.env.get_legal_actions()

                if self.env.current_player.value == (1 if agent_first else 2):
                    action = agent.select_action(state, legal_actions, training=False)
                else:
                    action = opponent.select_action(state, legal_actions, training=False)

                state, reward, done, info = self.env.step(action)
                moves += 1

            winner_name = info.get("winner")
            agent_color = "BLACK" if agent_first else "WHITE"

            if winner_name == agent_color:
                stats["wins"] += 1
                stats["moves_to_win"].append(moves)
                if moves <= 30:
                    stats["early_wins"] += 1
                if agent_first:
                    stats["wins_as_black"] += 1
                else:
                    stats["wins_as_white"] += 1
            elif winner_name is None:
                stats["draws"] += 1
            else:
                stats["losses"] += 1
                stats["moves_to_lose"].append(moves)

        # 计算统计量
        stats["win_rate"] = stats["wins"] / num_games
        stats["avg_moves_to_win"] = np.mean(stats["moves_to_win"]) if stats["moves_to_win"] else 0
        stats["avg_moves_to_lose"] = np.mean(stats["moves_to_lose"]) if stats["moves_to_lose"] else 0

        return stats

    def compare_multiple(self, agents: Dict[str, BaseAgent],
                         num_games: int = 50) -> Dict:
        """
        对比多个智能体

        Args:
            agents: {name: agent} 字典
            num_games: 每对对战局数

        Returns:
            对比结果矩阵
        """
        names = list(agents.keys())
        results = {name: {opp: {"wins": 0, "losses": 0, "draws": 0}
                          for opp in names if opp != name}
                   for name in names}

        for i, name1 in enumerate(names):
            for name2 in names[i + 1:]:
                agent1 = agents[name1]
                agent2 = agents[name2]

                # 双向对战
                for _ in range(num_games // 2):
                    # agent1先手
                    result, _ = self._play_game(agent1, agent2, agent_first=True)
                    if result == 1:
                        results[name1][name2]["wins"] += 1
                        results[name2][name1]["losses"] += 1
                    elif result == -1:
                        results[name1][name2]["losses"] += 1
                        results[name2][name1]["wins"] += 1
                    else:
                        results[name1][name2]["draws"] += 1
                        results[name2][name1]["draws"] += 1

                    # agent2先手
                    result, _ = self._play_game(agent1, agent2, agent_first=False)
                    if result == 1:
                        results[name1][name2]["wins"] += 1
                        results[name2][name1]["losses"] += 1
                    elif result == -1:
                        results[name1][name2]["losses"] += 1
                        results[name2][name1]["wins"] += 1
                    else:
                        results[name1][name2]["draws"] += 1
                        results[name2][name1]["draws"] += 1

        # 计算胜率
        for name1 in names:
            for name2 in results[name1]:
                total = results[name1][name2]["wins"] + results[name1][name2]["losses"] + results[name1][name2]["draws"]
                results[name1][name2]["win_rate"] = results[name1][name2]["wins"] / total if total > 0 else 0

        return results
