"""
Greedy战术题评估模块。

最小可用版:
- win_in_one: 当前玩家存在一步直接获胜的落点
- block_loss: 当前玩家必须防守对手下一手直接获胜
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from agents.base_agent import BaseAgent
from agents.greedy_agent import GreedyAgent
from agents.random_agent import RandomAgent
from env.fiveinarow_env import FiveInARowEnv, Player


@dataclass
class TacticalPuzzle:
    puzzle_type: str
    board: np.ndarray
    current_player: Player
    legal_actions: List[int]
    solutions: List[int]
    source_moves: int


class TacticalSuite:
    """自动生成并评估简单战术题。"""

    def __init__(self, board_size: int = 15, seed: int = 0):
        self.board_size = board_size
        self.rng = random.Random(seed)
        self.env = FiveInARowEnv(board_size)
        self.greedy = GreedyAgent(board_size=board_size)
        self.random_agent = RandomAgent()

    def _legal_actions_for_board(self, board: np.ndarray) -> List[int]:
        legal = []
        for row in range(self.board_size):
            for col in range(self.board_size):
                if board[row, col] == Player.EMPTY.value:
                    legal.append(row * self.board_size + col)
        return legal

    def _observation_for_board(self, board: np.ndarray, current_player: Player) -> np.ndarray:
        env = FiveInARowEnv(self.board_size)
        env.board = board.copy()
        env.current_player = current_player
        env.done = False
        env.winner = None
        env.move_count = int(np.count_nonzero(board))
        return env._get_observation()

    def _winning_actions(self, board: np.ndarray, player: Player) -> List[int]:
        actions = []
        env = FiveInARowEnv(self.board_size)
        env.board = board.copy()
        env.current_player = player
        env.done = False
        env.winner = None
        env.move_count = int(np.count_nonzero(board))

        for action in self._legal_actions_for_board(board):
            row, col = env._action_to_pos(action)
            env.board[row, col] = player.value
            if env._check_win(row, col):
                actions.append(action)
            env.board[row, col] = Player.EMPTY.value
        return actions

    def _blocking_actions(self, board: np.ndarray, current_player: Player) -> List[int]:
        opponent = Player.WHITE if current_player == Player.BLACK else Player.BLACK
        opponent_wins = set(self._winning_actions(board, opponent))
        if not opponent_wins:
            return []

        blocking = []
        for action in self._legal_actions_for_board(board):
            row, col = action // self.board_size, action % self.board_size
            if action in opponent_wins:
                blocking.append(action)
                continue

            board[row, col] = current_player.value
            remaining_wins = self._winning_actions(board, opponent)
            board[row, col] = Player.EMPTY.value
            if not remaining_wins:
                blocking.append(action)

        return sorted(set(blocking))

    def _random_or_greedy_move(self, obs: np.ndarray, legal_actions: List[int], bias_greedy: float) -> int:
        if self.rng.random() < bias_greedy:
            return self.greedy.select_action(obs, legal_actions, training=False)
        return self.random_agent.select_action(obs, legal_actions, training=False)

    def _rollout_until_puzzle(self, puzzle_type: str, max_moves: int = 40) -> Optional[TacticalPuzzle]:
        env = FiveInARowEnv(self.board_size)
        state = env.reset()

        for _ in range(max_moves):
            board = env.board.copy()
            current_player = env.current_player
            legal_actions = env.get_legal_actions()

            if puzzle_type == "win_in_one":
                solutions = self._winning_actions(board, current_player)
                if solutions:
                    return TacticalPuzzle(
                        puzzle_type=puzzle_type,
                        board=board.copy(),
                        current_player=current_player,
                        legal_actions=legal_actions,
                        solutions=solutions,
                        source_moves=env.move_count,
                    )
            elif puzzle_type == "block_loss":
                solutions = self._blocking_actions(board, current_player)
                opponent = Player.WHITE if current_player == Player.BLACK else Player.BLACK
                opponent_wins = self._winning_actions(board, opponent)
                if opponent_wins and solutions:
                    return TacticalPuzzle(
                        puzzle_type=puzzle_type,
                        board=board.copy(),
                        current_player=current_player,
                        legal_actions=legal_actions,
                        solutions=solutions,
                        source_moves=env.move_count,
                    )

            action = self._random_or_greedy_move(state, legal_actions, bias_greedy=0.65)
            state, reward, done, info = env.step(action)
            if done:
                break

        return None

    def generate_puzzles(self, num_puzzles: int = 40,
                         puzzle_types: Optional[List[str]] = None,
                         max_attempts: int = 500) -> List[TacticalPuzzle]:
        puzzle_types = puzzle_types or ["win_in_one", "block_loss"]
        puzzles: List[TacticalPuzzle] = []
        attempts = 0

        while len(puzzles) < num_puzzles and attempts < max_attempts:
            puzzle_type = puzzle_types[len(puzzles) % len(puzzle_types)]
            puzzle = self._rollout_until_puzzle(puzzle_type)
            if puzzle is not None:
                puzzles.append(puzzle)
            attempts += 1

        return puzzles

    def evaluate_agent(self, agent: BaseAgent, puzzles: List[TacticalPuzzle]) -> Dict:
        details = []
        summary = {
            "total": len(puzzles),
            "correct": 0,
            "accuracy": 0.0,
            "by_type": {},
        }

        for puzzle in puzzles:
            obs = self._observation_for_board(puzzle.board, puzzle.current_player)
            action = agent.select_action(obs, puzzle.legal_actions, training=False)
            correct = action in puzzle.solutions
            if correct:
                summary["correct"] += 1

            by_type = summary["by_type"].setdefault(
                puzzle.puzzle_type,
                {"total": 0, "correct": 0, "accuracy": 0.0},
            )
            by_type["total"] += 1
            if correct:
                by_type["correct"] += 1

            details.append({
                "puzzle_type": puzzle.puzzle_type,
                "source_moves": puzzle.source_moves,
                "action": action,
                "solutions": puzzle.solutions,
                "correct": correct,
            })

        if summary["total"] > 0:
            summary["accuracy"] = summary["correct"] / summary["total"]
        for stats in summary["by_type"].values():
            if stats["total"] > 0:
                stats["accuracy"] = stats["correct"] / stats["total"]

        summary["details"] = details
        return summary

    @staticmethod
    def save_report(report: Dict, output_path: str):
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
