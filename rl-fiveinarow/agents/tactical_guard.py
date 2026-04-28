"""
学习型智能体的战术护栏。

用于在推理阶段优先处理强制战术:
- 一步必胜
- 一步必防
- 活四攻防
- 双威胁
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .greedy_agent import GreedyAgent


class TacticalGuard:
    """复用GreedyAgent的局部战术规则，避免学习模型在强制手上犯低级错误。"""

    def __init__(self, board_size: int = 15):
        self.board_size = board_size
        self.greedy = GreedyAgent(board_size=board_size)

    def _build_board(self, state: np.ndarray) -> np.ndarray:
        my_pieces = state[0]
        opp_pieces = state[1]
        board = np.zeros((self.board_size, self.board_size), dtype=np.int8)
        board[my_pieces == 1] = 1
        board[opp_pieces == 1] = 2
        return board

    def _best_heuristic_action(self, board: np.ndarray, actions: List[int], player: int = 1) -> Optional[int]:
        if not actions:
            return None

        best_action = actions[0]
        best_score = float("-inf")
        for action in actions:
            row, col = action // self.board_size, action % self.board_size
            score = self.greedy._evaluate_position(board, row, col, player)
            if score > best_score:
                best_score = score
                best_action = action
        return best_action

    def guided_action(self, state: np.ndarray, candidate_actions: List[int]) -> Optional[int]:
        """
        在学习模型给出的候选动作里，用Greedy启发式挑出更稳的一手。
        """
        if not candidate_actions:
            return None
        board = self._build_board(state)
        return self._best_heuristic_action(board, candidate_actions, player=1)

    def select_action(self, state: np.ndarray, legal_actions: List[int]) -> Optional[int]:
        """
        仅当局面存在强制战术手时返回动作，否则返回None交给学习模型。
        """
        if not legal_actions:
            return None

        board = self._build_board(state)
        my_player = 1
        opponent = 2

        # 1. 己方一步必胜
        for action in legal_actions:
            row, col = action // self.board_size, action % self.board_size
            board[row, col] = my_player
            if self.greedy._check_win(board, row, col, my_player):
                board[row, col] = 0
                return action
            board[row, col] = 0

        # 2. 对手一步必胜, 必须防守
        urgent_blocks = []
        for action in legal_actions:
            row, col = action // self.board_size, action % self.board_size
            board[row, col] = opponent
            if self.greedy._check_win(board, row, col, opponent):
                urgent_blocks.append(action)
            board[row, col] = 0

        if len(urgent_blocks) == 1:
            return urgent_blocks[0]
        if len(urgent_blocks) > 1:
            return self._best_heuristic_action(board, urgent_blocks, player=my_player)

        # 3. 己方活四
        for action in legal_actions:
            row, col = action // self.board_size, action % self.board_size
            board[row, col] = my_player
            patterns = self.greedy._get_all_patterns(board, row, col, my_player)
            board[row, col] = 0
            if patterns["open_four"] > 0:
                return action

        # 4. 对手活四, 必须防守
        for action in legal_actions:
            row, col = action // self.board_size, action % self.board_size
            board[row, col] = opponent
            patterns = self.greedy._get_all_patterns(board, row, col, opponent)
            board[row, col] = 0
            if patterns["open_four"] > 0:
                return action

        # 5. 己方双威胁
        for action in legal_actions:
            row, col = action // self.board_size, action % self.board_size
            board[row, col] = my_player
            patterns = self.greedy._get_all_patterns(board, row, col, my_player)
            board[row, col] = 0
            if patterns["open_three"] >= 2:
                return action
            if patterns["four"] >= 1 and patterns["open_three"] >= 1:
                return action
            if patterns["four"] >= 2:
                return action

        return None
