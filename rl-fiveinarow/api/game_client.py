"""
与Java后端对接的客户端
支持REST API和WebSocket通信
"""
import requests
import websocket
import json
import threading
import time
from typing import Optional, Dict, List, Callable
import numpy as np

import sys

sys.path.append('..')
from config import ServerConfig, BOARD_SIZE


class FiveInARowClient:
    """
    五子棋游戏客户端

    与Java Spring Boot后端通信:
    - REST API: 用户注册、获取房间列表等
    - WebSocket: 实时游戏通信
    """

    def __init__(self, server_url: str = None, ws_url: str = None):
        self.server_url = server_url or ServerConfig.BASE_URL
        self.ws_url = ws_url or ServerConfig.WS_URL

        # WebSocket
        self.ws: Optional[websocket.WebSocketApp] = None
        self.ws_connected = False
        self.ws_thread: Optional[threading.Thread] = None

        # 用户状态
        self.username: Optional[str] = None
        self.room_id: Optional[str] = None
        self.board: Optional[np.ndarray] = None
        self.player_color: Optional[str] = None
        self.is_my_turn: bool = False
        self.game_over: bool = False
        self.game_started: bool = False

        # 回调函数
        self.on_login_success: Optional[Callable] = None
        self.on_game_start: Optional[Callable] = None
        self.on_move_made: Optional[Callable] = None
        self.on_game_over: Optional[Callable] = None
        self.on_rooms_update: Optional[Callable] = None
        self.on_opponent_move: Optional[Callable] = None

        # 消息队列
        self.message_queue: List[dict] = []
        self.queue_lock = threading.Lock()

    # ==================== 连接管理 ====================

    def connect(self, username: str) -> bool:
        """
        连接服务器并登录

        Args:
            username: 用户名

        Returns:
            是否连接成功
        """
        self.username = username

        try:
            # 创建WebSocket连接
            self.ws = websocket.WebSocketApp(
                self.ws_url,
                on_open=self._on_ws_open,
                on_message=self._on_ws_message,
                on_error=self._on_ws_error,
                on_close=self._on_ws_close
            )

            # 启动WebSocket线程
            self.ws_thread = threading.Thread(target=self.ws.run_forever, daemon=True)
            self.ws_thread.start()

            # 等待连接建立
            for _ in range(20):  # 最多等待2秒
                if self.ws_connected:
                    break
                time.sleep(0.1)

            return self.ws_connected

        except Exception as e:
            print(f"[{self.username}] Connection error: {e}")
            return False

    def disconnect(self):
        """断开连接"""
        if self.ws:
            self.ws.close()
            self.ws = None
        self.ws_connected = False

    def _on_ws_open(self, ws):
        """WebSocket连接建立回调"""
        self.ws_connected = True
        print(f"[{self.username}] WebSocket connected")

        # 发送登录消息
        self._send_message({
            "type": "LOGIN",
            "content": self.username
        })

    def _on_ws_message(self, ws, message):
        """WebSocket消息回调"""
        try:
            msg = json.loads(message)
            msg_type = msg.get("type")

            # 将消息加入队列
            with self.queue_lock:
                self.message_queue.append(msg)

            # 处理消息
            self._handle_message(msg_type, msg)

        except Exception as e:
            print(f"[{self.username}] Message parsing error: {e}")

    def _on_ws_error(self, ws, error):
        """WebSocket错误回调"""
        print(f"[{self.username}] WebSocket error: {error}")

    def _on_ws_close(self, ws, close_status_code, close_msg):
        """WebSocket关闭回调"""
        self.ws_connected = False
        print(f"[{self.username}] WebSocket closed: {close_status_code} - {close_msg}")

    def _handle_message(self, msg_type: str, msg: dict):
        """处理服务器消息"""
        if msg_type == "LOGIN_SUCCESS":
            print(f"[{self.username}] Login successful")
            if self.on_login_success:
                self.on_login_success(msg.get("data"))

        elif msg_type == "ROOMS_UPDATE":
            rooms = msg.get("data", [])
            if self.on_rooms_update:
                self.on_rooms_update(rooms)

        elif msg_type == "ROOM_CREATED":
            room = msg.get("data", {})
            self.room_id = room.get("roomId")
            print(f"[{self.username}] Room created: {self.room_id}")

        elif msg_type == "ROOM_JOINED":
            room = msg.get("data", {})
            self.room_id = room.get("roomId")
            print(f"[{self.username}] Joined room: {self.room_id}")

        elif msg_type == "GAME_START":
            room = msg.get("data", {})
            self._init_game_state(room)
            self.game_started = True
            print(f"[{self.username}] Game started! You are {self.player_color}")
            if self.on_game_start:
                self.on_game_start(room)

        elif msg_type == "MOVE_MADE":
            room = msg.get("data", {})
            self._update_game_state(room)

            # 判断是否是对手落子
            last_player = room.get("lastMove", {}).get("player")
            if last_player and last_player != self.username:
                if self.on_opponent_move:
                    self.on_opponent_move(room)

            if self.on_move_made:
                self.on_move_made(room)

        elif msg_type == "GAME_OVER":
            self.game_over = True
            winner = msg.get("content")
            print(f"[{self.username}] Game over! Winner: {winner}")
            if self.on_game_over:
                self.on_game_over(winner)

        elif msg_type == "CHAT_MESSAGE":
            # 聊天消息，可以忽略或处理
            pass

    def _init_game_state(self, room: dict):
        """初始化游戏状态"""
        self.board = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int8)
        self.game_over = False
        self.game_started = True

        # 确定自己的颜色
        host = room.get("hostPlayer")
        guest = room.get("guestPlayer")

        if host == self.username:
            self.player_color = "BLACK"
            self.is_my_turn = True
        else:
            self.player_color = "WHITE"
            self.is_my_turn = False

    def _update_game_state(self, room: dict):
        """更新游戏状态"""
        board_data = room.get("board", [])
        if board_data:
            self.board = np.array(board_data, dtype=np.int8)

        current_player = room.get("currentPlayer")
        self.is_my_turn = (current_player == self.username)

    def _send_message(self, msg: dict):
        """发送WebSocket消息"""
        if self.ws and self.ws_connected:
            try:
                self.ws.send(json.dumps(msg))
            except Exception as e:
                print(f"[{self.username}] Send error: {e}")

    # ==================== 游戏操作 ====================

    def create_room(self, room_name: str = None):
        """创建房间"""
        room_name = room_name or f"{self.username}'s Room"
        self._send_message({
            "type": "CREATE_ROOM",
            "data": {"roomName": room_name}
        })

    def join_room(self, room_id: str):
        """加入房间"""
        self._send_message({
            "type": "JOIN_ROOM",
            "data": {"roomId": room_id}
        })

    def leave_room(self):
        """离开房间"""
        if self.room_id:
            self._send_message({
                "type": "LEAVE_ROOM",
                "data": {"roomId": self.room_id}
            })
            self.room_id = None
            self.game_started = False

    def make_move(self, row: int, col: int) -> bool:
        """
        落子

        Args:
            row: 行 (0-14)
            col: 列 (0-14)

        Returns:
            是否成功发送
        """
        if not self.is_my_turn:
            print(f"[{self.username}] Not your turn!")
            return False

        if self.room_id is None:
            print(f"[{self.username}] Not in a room!")
            return False

        self._send_message({
            "type": "MAKE_MOVE",
            "data": {
                "roomId": self.room_id,
                "row": row,
                "col": col
            }
        })
        return True

    def make_move_by_action(self, action: int) -> bool:
        """
        通过动作索引落子

        Args:
            action: 动作索引 (0-224)

        Returns:
            是否成功发送
        """
        row = action // BOARD_SIZE
        col = action % BOARD_SIZE
        return self.make_move(row, col)

    def get_rooms(self) -> List[dict]:
        """
        获取房间列表 (REST API)

        Returns:
            房间列表
        """
        try:
            resp = requests.get(f"{self.server_url}/api/rooms", timeout=5)
            return resp.json()
        except Exception as e:
            print(f"[{self.username}] Get rooms error: {e}")
            return []

    def get_available_rooms(self) -> List[dict]:
        """获取可加入的房间（状态为WAITING）"""
        rooms = self.get_rooms()
        return [r for r in rooms if r.get("gameStatus") == "WAITING"]

    def request_rooms_update(self):
        """请求房间列表更新"""
        self._send_message({"type": "GET_ROOMS"})

    # ==================== 状态获取 ====================

    def get_board_state(self) -> np.ndarray:
        """
        获取当前棋盘状态（用于智能体输入）

        Returns:
            shape=(3, 15, 15) 的numpy数组
        """
        if self.board is None:
            return np.zeros((3, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

        # 确定棋子编号
        my_piece = 1 if self.player_color == "BLACK" else 2
        opp_piece = 3 - my_piece

        # 构建观察
        obs = np.zeros((3, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
        obs[0] = (self.board == my_piece).astype(np.float32)
        obs[1] = (self.board == opp_piece).astype(np.float32)
        obs[2] = np.full((BOARD_SIZE, BOARD_SIZE),
                         1.0 if self.player_color == "BLACK" else 0.0,
                         dtype=np.float32)

        return obs

    def get_legal_actions(self) -> List[int]:
        """获取合法动作列表"""
        if self.board is None:
            return list(range(BOARD_SIZE * BOARD_SIZE))

        legal = []
        for i in range(BOARD_SIZE):
            for j in range(BOARD_SIZE):
                if self.board[i, j] == 0:
                    legal.append(i * BOARD_SIZE + j)
        return legal

    def is_in_game(self) -> bool:
        """是否在游戏中"""
        return self.game_started and not self.game_over

    def get_game_status(self) -> Dict:
        """获取游戏状态摘要"""
        return {
            "username": self.username,
            "room_id": self.room_id,
            "player_color": self.player_color,
            "is_my_turn": self.is_my_turn,
            "game_started": self.game_started,
            "game_over": self.game_over,
            "move_count": np.count_nonzero(self.board) if self.board is not None else 0
        }

    # ==================== 辅助方法 ====================

    def wait_for_game_start(self, timeout: float = 60.0) -> bool:
        """
        等待游戏开始

        Args:
            timeout: 超时时间（秒）

        Returns:
            是否成功开始
        """
        start_time = time.time()
        while not self.game_started and time.time() - start_time < timeout:
            time.sleep(0.1)
        return self.game_started

    def wait_for_my_turn(self, timeout: float = 60.0) -> bool:
        """
        等待轮到自己

        Returns:
            是否轮到自己
        """
        start_time = time.time()
        while not self.is_my_turn and not self.game_over and time.time() - start_time < timeout:
            time.sleep(0.05)
        return self.is_my_turn and not self.game_over

    def send_chat(self, message: str):
        """发送聊天消息"""
        self._send_message({
            "type": "CHAT",
            "content": message
        })
