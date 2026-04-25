"""
五子棋环境 - 符合OpenAI Gym接口
"""
import numpy as np
from typing import Tuple, Dict, List, Optional
from enum import Enum
import copy


class Player(Enum):
    """玩家枚举"""
    EMPTY = 0
    BLACK = 1  # 先手
    WHITE = 2  # 后手


class FiveInARowEnv:
    """
    五子棋游戏环境

    状态空间: (3, 15, 15) 的numpy数组
    - channel 0: 当前玩家棋子位置 (1表示有棋子)
    - channel 1: 对手棋子位置 (1表示有棋子)
    - channel 2: 当前玩家是否是黑棋 (全1或全0)

    动作空间: 离散值 0-224，表示落子位置
    - action = row * 15 + col

    奖励设计:
    - 胜利: +1.0
    - 失败: -1.0
    - 平局: 0.0
    - 非法落子: -1.0 (直接结束游戏)
    - 正常落子: 0.0
    """

    def __init__(self, board_size: int = 15):
        self.board_size = board_size
        self.action_space = board_size * board_size

        # 游戏状态
        self.board: Optional[np.ndarray] = None
        self.current_player: Optional[Player] = None
        self.done: bool = False
        self.winner: Optional[Player] = None
        self.move_count: int = 0
        self.last_move: Optional[Tuple[int, int]] = None

        # 历史记录（用于复现）
        self.history: List[Tuple[int, int, Player]] = []

    def reset(self) -> np.ndarray:
        """
        重置环境，返回初始状态
        Returns:
            observation: 初始观察状态
        """
        self.board = np.zeros((self.board_size, self.board_size), dtype=np.int8)
        self.current_player = Player.BLACK
        self.done = False
        self.winner = None
        self.move_count = 0
        self.last_move = None
        self.history = []

        return self._get_observation()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        执行动作

        Args:
            action: 动作索引 (0-224)

        Returns:
            observation: 新的棋盘状态
            reward: 奖励值
            done: 游戏是否结束
            info: 额外信息字典
        """
        assert not self.done, "Game is already over. Call reset() to start a new game."

        row, col = self._action_to_pos(action)

        # 检查动作合法性
        if not self._is_valid_move(row, col):
            self.done = True
            return self._get_observation(), -1.0, True, {
                "illegal_move": True,
                "error": f"Invalid move at ({row}, {col})"
            }

        # 执行落子
        self.board[row, col] = self.current_player.value
        self.move_count += 1
        self.last_move = (row, col)
        self.history.append((row, col, self.current_player))

        # 检查胜负
        if self._check_win(row, col):
            self.done = True
            self.winner = self.current_player
            reward = 1.0
            info = {"winner": self.winner.name}
        elif self._is_board_full():
            self.done = True
            reward = 0.0
            info = {"winner": "DRAW"}
        else:
            reward = 0.0
            info = {}
            # 切换玩家
            self.current_player = Player.WHITE if self.current_player == Player.BLACK else Player.BLACK

        info.update({
            "move_count": self.move_count,
            "last_move": self.last_move,
            "current_player": self.current_player.name if not self.done else None
        })

        return self._get_observation(), reward, self.done, info

    def get_legal_actions(self) -> List[int]:
        """获取所有合法动作"""
        legal = []
        for i in range(self.board_size):
            for j in range(self.board_size):
                if self.board[i, j] == Player.EMPTY.value:
                    legal.append(i * self.board_size + j)
        return legal

    def get_legal_actions_mask(self) -> np.ndarray:
        """获取合法动作的mask (1=合法, 0=非法)"""
        mask = np.zeros(self.action_space, dtype=np.float32)
        for action in self.get_legal_actions():
            mask[action] = 1.0
        return mask

    def _get_observation(self) -> np.ndarray:
        """
        获取观察状态

        Returns:
            shape=(3, 15, 15) 的numpy数组
        """
        if self.board is None:
            return np.zeros((3, self.board_size, self.board_size), dtype=np.float32)

        obs = np.zeros((3, self.board_size, self.board_size), dtype=np.float32)
        current = self.current_player.value if self.current_player else 1

        # Channel 0: 当前玩家棋子
        obs[0] = (self.board == current).astype(np.float32)

        # Channel 1: 对手棋子
        opponent = 3 - current  # 1->2, 2->1
        obs[1] = (self.board == opponent).astype(np.float32)

        # Channel 2: 是否是黑棋(先手)
        obs[2] = np.full((self.board_size, self.board_size),
                         1.0 if current == Player.BLACK.value else 0.0,
                         dtype=np.float32)

        return obs

    def _is_valid_move(self, row: int, col: int) -> bool:
        """检查落子是否合法"""
        if row < 0 or row >= self.board_size:
            return False
        if col < 0 or col >= self.board_size:
            return False
        if self.board[row, col] != Player.EMPTY.value:
            return False
        return True

    def _check_win(self, row: int, col: int) -> bool:
        """检查是否获胜（从最后落子位置检查四个方向）"""
        piece = self.board[row, col]
        if piece == Player.EMPTY.value:
            return False

        # 四个方向：横、竖、主对角线、副对角线
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for dr, dc in directions:
            count = 1

            # 正向搜索
            for i in range(1, 5):
                r, c = row + dr * i, col + dc * i
                if 0 <= r < self.board_size and 0 <= c < self.board_size:
                    if self.board[r, c] == piece:
                        count += 1
                    else:
                        break
                else:
                    break

            # 反向搜索
            for i in range(1, 5):
                r, c = row - dr * i, col - dc * i
                if 0 <= r < self.board_size and 0 <= c < self.board_size:
                    if self.board[r, c] == piece:
                        count += 1
                    else:
                        break
                else:
                    break

            if count >= 5:
                return True

        return False

    def _is_board_full(self) -> bool:
        """检查棋盘是否已满"""
        return self.move_count >= self.board_size * self.board_size

    def _action_to_pos(self, action: int) -> Tuple[int, int]:
        """将动作索引转换为行列坐标"""
        return action // self.board_size, action % self.board_size

    def pos_to_action(self, row: int, col: int) -> int:
        """将行列坐标转换为动作索引"""
        return row * self.board_size + col

    def render(self, mode: str = "human"):
        """打印棋盘"""
        symbols = {0: '.', 1: '●', 2: '○'}

        print("\n   ", end="")
        for i in range(self.board_size):
            print(f"{i:2d} ", end="")
        print()

        for i in range(self.board_size):
            print(f"{i:2d} ", end="")
            for j in range(self.board_size):
                print(f" {symbols[self.board[i, j]]} ", end="")
            print()

        print(f"\n当前玩家: {self.current_player.name if self.current_player else 'N/A'}")
        print(f"步数: {self.move_count}")

        if self.done:
            if self.winner:
                print(f"游戏结束! 胜者: {self.winner.name}")
            else:
                print("游戏结束! 平局")
        print()

    def copy(self) -> "FiveInARowEnv":
        """创建环境副本"""
        new_env = FiveInARowEnv(self.board_size)
        new_env.board = self.board.copy()
        new_env.current_player = self.current_player
        new_env.done = self.done
        new_env.winner = self.winner
        new_env.move_count = self.move_count
        new_env.last_move = self.last_move
        new_env.history = self.history.copy()
        return new_env

    def get_board_for_java(self) -> List[List[int]]:
        """获取可发送给Java后端的棋盘格式"""
        return self.board.tolist()


if __name__ == "__main__":
    # 简单测试
    env = FiveInARowEnv()
    state = env.reset()
    print(f"State shape: {state.shape}")

    # 随机下几步
    import random

    for _ in range(10):
        legal = env.get_legal_actions()
        action = random.choice(legal)
        state, reward, done, info = env.step(action)
        if done:
            break

    env.render()
