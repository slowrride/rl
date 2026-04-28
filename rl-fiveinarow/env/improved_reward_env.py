"""
五子棋环境 - 改进奖励函数版本
支持中间奖励，提供更丰富的学习信号
"""
import numpy as np
from typing import Tuple, Dict, List, Optional
from .fiveinarow_env import FiveInARowEnv, Player


class ImprovedRewardEnv(FiveInARowEnv):
    """
    改进奖励的五子棋环境

    奖励设计:
    - 胜利: +10.0
    - 失败: -10.0
    - 平局: 0.0
    - 形成连五: +8.0 (间接)
    - 形成活四: +5.0
    - 形成冲四: +3.0
    - 形成活三: +1.5
    - 阻止对手活四: +4.0
    - 阻止对手冲四: +2.0
    - 阻止对手活三: +1.0
    """

    def __init__(self, board_size: int = 15, use_intermediate_reward: bool = True):
        super().__init__(board_size)
        self.use_intermediate_reward = use_intermediate_reward

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """执行动作，返回改进后的奖励"""
        # 保存落子前的状态用于评估
        board_before = self.board.copy()
        current_player_before = self.current_player

        # 执行原始step
        obs, reward, done, info = super().step(action)

        # 如果使用中间奖励且游戏未结束
        if self.use_intermediate_reward and not done:
            intermediate_reward = self._compute_intermediate_reward(
                board_before, action, current_player_before
            )
            reward = intermediate_reward

        return obs, reward, done, info

    def _compute_intermediate_reward(self, board_before: np.ndarray,
                                    action: int, player: Player) -> float:
        """
        计算中间奖励

        基于落子后形成的棋型和对对手的阻止
        """
        row, col = self._action_to_pos(action)
        opponent = Player.WHITE if player == Player.BLACK else Player.BLACK
        board_after = self.board.copy()

        reward = 0.0

        # 评估己方形成的棋型
        my_score = self._evaluate_pattern_score(board_before, row, col, player)

        # 评估阻止对手形成的棋型
        opponent_score = self._evaluate_pattern_score(board_before, row, col, opponent)

        # 计算奖励
        if my_score['five']:
            reward += 8.0  # 即将获胜
        elif my_score['open_four']:
            reward += 5.0
        elif my_score['four']:
            reward += 3.0
        elif my_score['open_three']:
            reward += 1.5
        elif my_score['three']:
            reward += 0.5

        # 阻止对手的奖励
        if opponent_score['open_four']:
            reward += 4.0
        elif opponent_score['four']:
            reward += 2.0
        elif opponent_score['open_three']:
            reward += 1.0
        elif opponent_score['three']:
            reward += 0.3

        # 中心位置奖励（鼓励在棋盘中心区域下棋）
        center = self.board_size // 2
        dist_to_center = abs(row - center) + abs(col - center)
        reward += (self.board_size - dist_to_center) * 0.01

        # 战术惩罚: 如果这一步之后，对手出现一步直接取胜的手段，说明当前落子存在严重漏防。
        # 这类失误正是GreedyAgent最容易抓住的点。
        before_opponent_wins = self._count_immediate_winning_moves(board_before, opponent)
        after_opponent_wins = self._count_immediate_winning_moves(board_after, opponent)
        if before_opponent_wins == 0 and after_opponent_wins > 0:
            reward -= 2.5
        elif after_opponent_wins > before_opponent_wins:
            reward -= 1.5
        elif before_opponent_wins > 0 and after_opponent_wins == 0:
            reward += 1.5
        elif before_opponent_wins > after_opponent_wins:
            reward += 0.75

        # 保持奖励尺度温和，避免策略梯度被极端 shaped reward 主导。
        return float(np.clip(reward, -4.0, 4.0))

    def _count_immediate_winning_moves(self, board: np.ndarray, player: Player) -> int:
        """统计指定玩家当前局面下一步即可获胜的落点数。"""
        winning_moves = 0
        for row in range(self.board_size):
            for col in range(self.board_size):
                if board[row, col] != Player.EMPTY.value:
                    continue
                board[row, col] = player.value
                if self._check_win_on_board(board, row, col):
                    winning_moves += 1
                board[row, col] = Player.EMPTY.value
        return winning_moves

    def _check_win_on_board(self, board: np.ndarray, row: int, col: int) -> bool:
        """在给定棋盘副本上检查某个落子是否构成五连。"""
        piece = board[row, col]
        if piece == Player.EMPTY.value:
            return False

        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1

            for i in range(1, 5):
                r, c = row + dr * i, col + dc * i
                if 0 <= r < self.board_size and 0 <= c < self.board_size and board[r, c] == piece:
                    count += 1
                else:
                    break

            for i in range(1, 5):
                r, c = row - dr * i, col - dc * i
                if 0 <= r < self.board_size and 0 <= c < self.board_size and board[r, c] == piece:
                    count += 1
                else:
                    break

            if count >= 5:
                return True

        return False

    def _evaluate_pattern_score(self, board: np.ndarray, row: int, col: int,
                               player: Player) -> Dict:
        """
        评估在(row, col)位置落子后形成的棋型

        Returns:
            dict: 包含各种棋型的标志
        """
        score = {
            'five': False,
            'open_four': False,
            'four': False,
            'open_three': False,
            'three': False,
            'open_two': False,
            'two': False
        }

        # 模拟落子
        board[row, col] = player.value

        # 检查四个方向
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dr, dc in directions:
            count, open_ends, blocked = self._analyze_line(board, row, col, dr, dc, player)

            if count >= 5:
                score['five'] = True
            elif count == 4:
                if open_ends == 2:
                    score['open_four'] = True
                elif open_ends == 1:
                    score['four'] = True
            elif count == 3:
                if open_ends == 2:
                    score['open_three'] = True
                elif open_ends == 1:
                    score['three'] = True
            elif count == 2:
                if open_ends == 2:
                    score['open_two'] = True
                elif open_ends == 1:
                    score['two'] = True

        # 恢复棋盘
        board[row, col] = 0

        return score

    def _analyze_line(self, board: np.ndarray, row: int, col: int,
                     dr: int, dc: int, player: Player) -> Tuple[int, int, int]:
        """
        分析某方向上的连线情况

        Returns:
            count: 连续棋子数
            open_ends: 开放端数
            blocked: 被阻挡的端数
        """
        count = 1
        open_ends = 0
        blocked = 0

        # 正向搜索
        for i in range(1, 5):
            r, c = row + dr * i, col + dc * i
            if 0 <= r < self.board_size and 0 <= c < self.board_size:
                if board[r, c] == player.value:
                    count += 1
                elif board[r, c] == 0:
                    open_ends += 1
                    break
                else:  # 被对手棋子阻挡
                    blocked += 1
                    break
            else:  # 出界
                blocked += 1
                break

        # 反向搜索
        for i in range(1, 5):
            r, c = row - dr * i, col - dc * i
            if 0 <= r < self.board_size and 0 <= c < self.board_size:
                if board[r, c] == player.value:
                    count += 1
                elif board[r, c] == 0:
                    open_ends += 1
                    break
                else:
                    blocked += 1
                    break
            else:
                blocked += 1
                break

        return count, open_ends, blocked
