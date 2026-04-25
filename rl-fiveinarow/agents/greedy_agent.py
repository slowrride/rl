"""
贪心策略智能体
使用启发式规则 + 威胁空间搜索
"""
import numpy as np
from typing import List, Tuple, Dict
from .base_agent import BaseAgent


class GreedyAgent(BaseAgent):
    """
    贪心智能体 - 使用启发式评估函数

    策略:
    1. 检测己方必胜走法（连五）→ 立即落子
    2. 检测对手必胜威胁（活四/冲四）→ 必须防守
    3. 寻找双重威胁（双活三、四三等）→ 进攻
    4. 评估每个位置的攻防得分，选择最高分
    """

    def __init__(self, board_size: int = 15, name: str = "GreedyAgent"):
        super().__init__(name)
        self.board_size = board_size

        # 位置权重（中心区域权重更高）
        self.position_weights = self._create_position_weights()

        # 棋型得分
        self.pattern_scores = {
            'FIVE': 100000,       # 连五
            'OPEN_FOUR': 50000,   # 活四（必胜）
            'FOUR': 5000,         # 冲四
            'OPEN_THREE': 5000,   # 活三
            'THREE': 500,         # 眠三
            'OPEN_TWO': 500,      # 活二
            'TWO': 50,            # 眠二
        }

    def _create_position_weights(self) -> np.ndarray:
        """创建位置权重矩阵，中心区域权重更高"""
        weights = np.zeros((self.board_size, self.board_size))
        center = self.board_size // 2

        for i in range(self.board_size):
            for j in range(self.board_size):
                # 距离中心越近权重越高
                dist = abs(i - center) + abs(j - center)
                weights[i, j] = max(0, self.board_size - dist)

        return weights

    def select_action(self, state: np.ndarray, legal_actions: List[int],
                      training: bool = True) -> int:
        if not legal_actions:
            raise ValueError("No legal actions available")

        # 获取棋盘状态
        my_pieces = state[0]  # 当前玩家棋子
        opp_pieces = state[1]  # 对手棋子
        board = np.zeros((self.board_size, self.board_size), dtype=np.int8)
        board[my_pieces == 1] = 1   # 己方棋子 → 1
        board[opp_pieces == 1] = 2  # 对手棋子 → 2

        # 内部棋盘始终: 1=己方, 2=对手
        my_player = 1
        opponent = 2

        # === 第一步：检测己方必胜走法 ===
        for action in legal_actions:
            row, col = action // self.board_size, action % self.board_size
            board[row, col] = my_player
            if self._check_win(board, row, col, my_player):
                board[row, col] = 0
                return action
            board[row, col] = 0

        # === 第二步：检测对手必胜威胁，必须防守 ===
        urgent_blocks = []
        for action in legal_actions:
            row, col = action // self.board_size, action % self.board_size
            board[row, col] = opponent
            if self._check_win(board, row, col, opponent):
                urgent_blocks.append(action)
            board[row, col] = 0

        if len(urgent_blocks) == 1:
            return urgent_blocks[0]
        elif len(urgent_blocks) > 1:
            # 多个必防点，无法同时防守，选最好的一个
            best_score = float('-inf')
            best_action = urgent_blocks[0]
            for action in urgent_blocks:
                row, col = action // self.board_size, action % self.board_size
                score = self._evaluate_position(board, row, col, my_player)
                if score > best_score:
                    best_score = score
                    best_action = action
            return best_action

        # === 第三步：检测己方活四（一步必胜） ===
        for action in legal_actions:
            row, col = action // self.board_size, action % self.board_size
            board[row, col] = my_player
            patterns = self._get_all_patterns(board, row, col, my_player)
            board[row, col] = 0
            if patterns['open_four'] > 0:
                return action

        # === 第四步：检测对手活四，必须防守 ===
        for action in legal_actions:
            row, col = action // self.board_size, action % self.board_size
            board[row, col] = opponent
            patterns = self._get_all_patterns(board, row, col, opponent)
            board[row, col] = 0
            if patterns['open_four'] > 0:
                return action

        # === 第五步：寻找双重威胁（双活三、四三等）===
        for action in legal_actions:
            row, col = action // self.board_size, action % self.board_size
            board[row, col] = my_player
            patterns = self._get_all_patterns(board, row, col, my_player)
            board[row, col] = 0

            # 双活三 = 必胜
            if patterns['open_three'] >= 2:
                return action
            # 冲四+活三 = 必胜
            if patterns['four'] >= 1 and patterns['open_three'] >= 1:
                return action
            # 双冲四 = 必胜
            if patterns['four'] >= 2:
                return action

        # === 第六步：综合评估所有位置 ===
        best_score = float('-inf')
        best_actions = []

        for action in legal_actions:
            row, col = action // self.board_size, action % self.board_size
            score = self._evaluate_position(board, row, col, my_player)

            if score > best_score:
                best_score = score
                best_actions = [action]
            elif score == best_score:
                best_actions.append(action)

        import random
        return random.choice(best_actions)

    def _get_all_patterns(self, board: np.ndarray, row: int, col: int,
                          player: int) -> Dict[str, int]:
        """统计落子后形成的所有棋型数量"""
        patterns = {
            'five': 0, 'open_four': 0, 'four': 0,
            'open_three': 0, 'three': 0,
            'open_two': 0, 'two': 0
        }
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for dr, dc in directions:
            count, open_ends = self._count_line(board, row, col, dr, dc, player)

            if count >= 5:
                patterns['five'] += 1
            elif count == 4:
                if open_ends == 2:
                    patterns['open_four'] += 1
                elif open_ends == 1:
                    patterns['four'] += 1
            elif count == 3:
                if open_ends == 2:
                    patterns['open_three'] += 1
                elif open_ends == 1:
                    patterns['three'] += 1
            elif count == 2:
                if open_ends == 2:
                    patterns['open_two'] += 1
                elif open_ends == 1:
                    patterns['two'] += 1

        return patterns

    def _evaluate_position(self, board: np.ndarray, row: int, col: int,
                           my_player: int) -> float:
        """
        评估在(row, col)位置落子的得分
        内部棋盘: 1=己方, 2=对手
        """
        score = 0.0
        opponent = 3 - my_player  # 2

        # 位置基础分
        score += self.position_weights[row, col]

        # === 评估己方进攻 ===
        board[row, col] = my_player  # 放置己方棋子

        # 检查是否获胜
        if self._check_win(board, row, col, my_player):
            board[row, col] = 0
            return self.pattern_scores['FIVE']

        # 评估己方棋型
        attack_score = self._evaluate_patterns(board, row, col, my_player)
        score += attack_score * 1.1  # 进攻权重略高

        # === 评估防守 ===
        board[row, col] = opponent  # 假设对手下在这里

        # 检查对手是否获胜
        if self._check_win(board, row, col, opponent):
            score += self.pattern_scores['FIVE'] * 0.9  # 阻止对手获胜
        else:
            # 评估阻止对手的棋型
            defense_score = self._evaluate_patterns(board, row, col, opponent)
            score += defense_score * 0.8  # 防守权重

        # 恢复
        board[row, col] = 0

        return score

    def _evaluate_patterns(self, board: np.ndarray, row: int, col: int,
                           player: int) -> float:
        """评估棋型得分"""
        score = 0.0
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for dr, dc in directions:
            count, open_ends = self._count_line(board, row, col, dr, dc, player)

            if count >= 5:
                score += self.pattern_scores['FIVE']
            elif count == 4:
                if open_ends == 2:
                    score += self.pattern_scores['OPEN_FOUR']
                elif open_ends == 1:
                    score += self.pattern_scores['FOUR']
            elif count == 3:
                if open_ends == 2:
                    score += self.pattern_scores['OPEN_THREE']
                elif open_ends == 1:
                    score += self.pattern_scores['THREE']
            elif count == 2:
                if open_ends == 2:
                    score += self.pattern_scores['OPEN_TWO']
                elif open_ends == 1:
                    score += self.pattern_scores['TWO']

        return score

    def _count_line(self, board: np.ndarray, row: int, col: int,
                    dr: int, dc: int, player: int) -> Tuple[int, int]:
        """
        统计某方向上的连续棋子数和开放端数

        Returns:
            count: 连续棋子数
            open_ends: 开放端数 (0-2)
        """
        count = 1
        open_ends = 0

        # 正向
        for i in range(1, 5):
            r, c = row + dr * i, col + dc * i
            if 0 <= r < self.board_size and 0 <= c < self.board_size:
                if board[r, c] == player:
                    count += 1
                elif board[r, c] == 0:
                    open_ends += 1
                    break
                else:
                    break
            else:
                break

        # 反向
        for i in range(1, 5):
            r, c = row - dr * i, col - dc * i
            if 0 <= r < self.board_size and 0 <= c < self.board_size:
                if board[r, c] == player:
                    count += 1
                elif board[r, c] == 0:
                    open_ends += 1
                    break
                else:
                    break
            else:
                break

        return count, open_ends

    def _check_win(self, board: np.ndarray, row: int, col: int, player: int) -> bool:
        """检查是否获胜"""
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for dr, dc in directions:
            count = 1
            for i in range(1, 5):
                r, c = row + dr * i, col + dc * i
                if 0 <= r < self.board_size and 0 <= c < self.board_size:
                    if board[r, c] == player:
                        count += 1
                    else:
                        break
                else:
                    break

            for i in range(1, 5):
                r, c = row - dr * i, col - dc * i
                if 0 <= r < self.board_size and 0 <= c < self.board_size:
                    if board[r, c] == player:
                        count += 1
                    else:
                        break
                else:
                    break

            if count >= 5:
                return True

        return False

    def save(self, path: str):
        pass

    def load(self, path: str):
        pass
