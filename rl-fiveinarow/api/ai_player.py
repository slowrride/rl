"""
AI玩家 - 将训练好的智能体连接到游戏服务器
"""
import time
import numpy as np
from typing import Optional, List
import threading

import sys

sys.path.append('..')
from agents.base_agent import BaseAgent
from api.game_client import FiveInARowClient
from config import BOARD_SIZE


class AIPlayer:
    """
    AI玩家

    将训练好的智能体连接到Java后端进行在线对战
    """

    def __init__(self, agent: BaseAgent, username: str = "AI",
                 server_url: str = None, ws_url: str = None):
        """
        Args:
            agent: 训练好的智能体
            username: AI用户名
            server_url: 服务器地址
            ws_url: WebSocket地址
        """
        self.agent = agent
        self.username = username

        # 创建客户端
        self.client = FiveInARowClient(server_url, ws_url)

        # 设置回调
        self.client.on_game_start = self._on_game_start
        self.client.on_move_made = self._on_move_made
        self.client.on_game_over = self._on_game_over
        self.client.on_opponent_move = self._on_opponent_move

        # 状态
        self.running = False
        self.game_thread: Optional[threading.Thread] = None
        self.stats = {"wins": 0, "losses": 0, "draws": 0, "games": 0}

    def connect(self) -> bool:
        """连接服务器"""
        return self.client.connect(self.username)

    def disconnect(self):
        """断开连接"""
        self.running = False
        self.client.disconnect()

    # ==================== 游戏模式 ====================

    def create_and_wait(self, room_name: str = None, timeout: float = 300) -> bool:
        """
        创建房间并等待对手

        Args:
            room_name: 房间名称
            timeout: 等待超时（秒）

        Returns:
            是否成功开始游戏
        """
        self.client.create_room(room_name)
        self.running = True

        print(f"[{self.username}] Waiting for opponent...")

        if self.client.wait_for_game_start(timeout):
            self._game_loop()
            return True
        else:
            print(f"[{self.username}] Timeout waiting for opponent")
            return False

    def find_and_join(self, timeout: float = 30) -> bool:
        """
        寻找并加入可用房间

        Args:
            timeout: 搜索超时（秒）

        Returns:
            是否成功加入并开始游戏
        """
        start_time = time.time()

        while time.time() - start_time < timeout:
            rooms = self.client.get_available_rooms()

            if rooms:
                room = rooms[0]
                self.client.join_room(room["roomId"])
                print(f"[{self.username}] Joined room: {room['roomId']}")

                if self.client.wait_for_game_start(10):
                    self.running = True
                    self._game_loop()
                    return True

            time.sleep(1)

        print(f"[{self.username}] No available rooms found")
        return False

    def play_continuous(self, room_prefix: str = "AI Room"):
        """
        持续对战模式

        游戏结束后自动寻找新对手
        """
        self.running = True

        while self.running:
            # 尝试加入现有房间
            rooms = self.client.get_available_rooms()

            if rooms:
                room = rooms[0]
                self.client.join_room(room["roomId"])
                print(f"[{self.username}] Joined room: {room['roomId']}")

                if self.client.wait_for_game_start(10):
                    self._game_loop()
            else:
                # 创建新房间
                self.client.create_room(f"{room_prefix} #{self.stats['games'] + 1}")
                print(f"[{self.username}] Created room, waiting for opponent...")

                if self.client.wait_for_game_start(60):
                    self._game_loop()

            # 短暂休息
            time.sleep(2)

    def _game_loop(self):
        """游戏主循环"""
        print(f"[{self.username}] Game started! Color: {self.client.player_color}")

        while self.running and self.client.is_in_game():
            if self.client.is_my_turn:
                self._make_ai_move()
            else:
                time.sleep(0.05)

        print(f"[{self.username}] Game ended. Stats: {self.stats}")

    def _make_ai_move(self):
        """AI决策并落子"""
        state = self.client.get_board_state()
        legal_actions = self.client.get_legal_actions()

        if legal_actions:
            # 智能体选择动作
            action = self.agent.select_action(state, legal_actions, training=False)
            row = action // BOARD_SIZE
            col = action % BOARD_SIZE

            # 落子
            success = self.client.make_move(row, col)
            if success:
                print(f"[{self.username}] Move: ({row}, {col})")
            else:
                print(f"[{self.username}] Move failed!")

    # ==================== 回调函数 ====================

    def _on_game_start(self, room):
        """游戏开始回调"""
        print(f"[{self.username}] Game started!")

    def _on_move_made(self, room):
        """落子回调"""
        pass

    def _on_opponent_move(self, room):
        """对手落子回调"""
        print(f"[{self.username}] Opponent moved")

    def _on_game_over(self, winner):
        """游戏结束回调"""
        self.stats["games"] += 1

        if winner == self.username:
            self.stats["wins"] += 1
            print(f"[{self.username}] I won! 🎉")
        elif winner is None:
            self.stats["draws"] += 1
            print(f"[{self.username}] Draw!")
        else:
            self.stats["losses"] += 1
            print(f"[{self.username}] I lost... 😢")

    # ==================== 统计 ====================

    def get_stats(self) -> dict:
        """获取统计信息"""
        stats = self.stats.copy()
        if stats["games"] > 0:
            stats["win_rate"] = stats["wins"] / stats["games"]
        return stats

    def reset_stats(self):
        """重置统计"""
        self.stats = {"wins": 0, "losses": 0, "draws": 0, "games": 0}


class MultiAIPlayer:
    """
    多AI玩家管理器

    管理多个AI在同一服务器上对战
    """

    def __init__(self, agents: List[BaseAgent], server_url: str = None):
        """
        Args:
            agents: 智能体列表
            server_url: 服务器地址
        """
        self.ai_players = [
            AIPlayer(agent, f"AI_{i}", server_url)
            for i, agent in enumerate(agents)
        ]

    def connect_all(self):
        """连接所有AI"""
        for player in self.ai_players:
            player.connect()
            time.sleep(0.5)  # 避免同时连接

    def disconnect_all(self):
        """断开所有AI"""
        for player in self.ai_players:
            player.disconnect()

    def make_ai_battle(self, num_games: int = 10):
        """
        让AI之间对战

        Args:
            num_games: 对战局数
        """
        if len(self.ai_players) < 2:
            print("Need at least 2 AI players for battle!")
            return

        # 连接所有AI
        self.connect_all()

        for game in range(num_games):
            print(f"\n=== Game {game + 1}/{num_games} ===")

            # 第一个AI创建房间
            creator = self.ai_players[0]
            joiner = self.ai_players[1]

            # 异步创建和加入
            creator.client.create_room(f"AI Battle #{game + 1}")
            time.sleep(1)

            # 第二个AI加入
            rooms = creator.client.get_available_rooms()
            if rooms:
                joiner.client.join_room(rooms[0]["roomId"])

            # 等待游戏结束
            time.sleep(60)  # 简单等待

            # 打印统计
            print(f"Creator stats: {creator.get_stats()}")
            print(f"Joiner stats: {joiner.get_stats()}")

        self.disconnect_all()


# ==================== 使用示例 ====================

if __name__ == "__main__":
    from agents.dqn_agent import DQNAgent
    from agents.a2c_agent import A2CAgent
    from agents.random_agent import RandomAgent

    # 加载训练好的模型
    agent = DQNAgent()
    agent.load("models/dqn_final.pth")

    # 或者使用随机智能体测试
    # agent = RandomAgent()

    # 创建AI玩家
    ai_player = AIPlayer(agent, username="DQN_AI")

    # 连接服务器
    if ai_player.connect():
        print("Connected to server!")

        # 方式1: 创建房间等待对手
        # ai_player.create_and_wait("DQN's Room")

        # 方式2: 寻找并加入房间
        ai_player.find_and_join()

        # 方式3: 持续对战
        # ai_player.play_continuous()

        print(f"Final stats: {ai_player.get_stats()}")
        ai_player.disconnect()
    else:
        print("Failed to connect!")
