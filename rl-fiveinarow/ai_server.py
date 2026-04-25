"""
AI 推理服务 - FastAPI
为五子棋 Java 后端提供 AI 落子接口
启动: python ai_server.py
"""
import os
import sys
import glob
import numpy as np
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# 添加项目根目录到 path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from config import BOARD_SIZE, MODEL_DIR

# === 请求/响应模型 ===

class MoveRequest(BaseModel):
    board: List[List[int]]  # 15x15, 0=空, 1=黑, 2=白
    current_player: int     # 1=黑(先手), 2=白(后手)
    agent_type: str         # dqn, dueling_dqn, ppo, a2c, improved_a2c, improved_pg, greedy, random
    model_path: Optional[str] = None  # 自定义模型路径

class MoveResponse(BaseModel):
    row: int
    col: int
    action: int
    agent_type: str
    thinking_time_ms: float

class AgentInfo(BaseModel):
    agent_type: str
    display_name: str
    description: str
    available_models: List[str]

# === 全局 Agent 缓存 ===
loaded_agents: Dict[str, object] = {}

def get_agent(agent_type: str, model_path: Optional[str] = None):
    """获取或创建 agent 实例（带缓存）"""
    cache_key = f"{agent_type}::{model_path}"
    if cache_key in loaded_agents:
        return loaded_agents[cache_key]

    if agent_type == "random":
        from agents.random_agent import RandomAgent
        agent = RandomAgent()
    elif agent_type == "greedy":
        from agents.greedy_agent import GreedyAgent
        agent = GreedyAgent()
    elif agent_type == "dqn":
        from agents.dqn_agent import DQNAgent
        agent = DQNAgent()
        has_model = _load_model(agent, agent_type, model_path)
        if not has_model:
            from agents.greedy_agent import GreedyAgent
            agent = GreedyAgent()
    elif agent_type == "dueling_dqn":
        from agents.dueling_dqn_agent import DuelingDQNAgent
        agent = DuelingDQNAgent()
        has_model = _load_model(agent, agent_type, model_path)
        if not has_model:
            from agents.greedy_agent import GreedyAgent
            agent = GreedyAgent()
    elif agent_type == "ppo":
        from agents.ppo_agent import PPOAgent
        agent = PPOAgent()
        has_model = _load_model(agent, agent_type, model_path)
        if not has_model:
            from agents.greedy_agent import GreedyAgent
            agent = GreedyAgent()
    elif agent_type == "a2c":
        from agents.a2c_agent import A2CAgent
        agent = A2CAgent()
        has_model = _load_model(agent, agent_type, model_path)
        if not has_model:
            from agents.greedy_agent import GreedyAgent
            agent = GreedyAgent()
    elif agent_type == "improved_a2c":
        from agents.improved_a2c_agent import ImprovedA2CAgent
        agent = ImprovedA2CAgent()
        has_model = _load_model(agent, agent_type, model_path)
        if not has_model:
            from agents.greedy_agent import GreedyAgent
            agent = GreedyAgent()
    elif agent_type == "improved_pg":
        from agents.improved_policy_gradient_agent import ImprovedPolicyGradientAgent
        agent = ImprovedPolicyGradientAgent()
        has_model = _load_model(agent, agent_type, model_path)
        if not has_model:
            from agents.greedy_agent import GreedyAgent
            agent = GreedyAgent()
    elif agent_type == "pg":
        from agents.policy_gradient_agent import PolicyGradientAgent
        agent = PolicyGradientAgent()
        has_model = _load_model(agent, agent_type, model_path)
        if not has_model:
            from agents.greedy_agent import GreedyAgent
            agent = GreedyAgent()
    else:
        raise ValueError(f"未知的 agent 类型: {agent_type}")

    # DQN 系列推理时确保 epsilon=0
    if hasattr(agent, 'epsilon'):
        agent.epsilon = 0.0

    loaded_agents[cache_key] = agent
    return agent


def _load_model(agent, agent_type: str, model_path: Optional[str] = None):
    """加载模型权重，如果没有模型则用Greedy策略作为回退"""
    if model_path:
        full_path = model_path if os.path.isabs(model_path) else os.path.join(BASE_DIR, model_path)
        if os.path.exists(full_path):
            agent.load(full_path)
            print(f"[AI Server] 加载模型: {full_path}")
            return True

    # 自动查找最新模型
    model_file = _find_latest_model(agent_type)
    if model_file:
        agent.load(model_file)
        print(f"[AI Server] 自动加载模型: {model_file}")
        return True
    else:
        print(f"[AI Server] 警告: 未找到 {agent_type} 的模型文件，将使用Greedy策略回退")
        return False


def _find_latest_model(agent_type: str) -> Optional[str]:
    """在 models/ 目录下查找最新的模型文件"""
    patterns = []
    if agent_type == "dqn":
        patterns = ["*dqn_final.pth", "*dqn_best.pth"]
    elif agent_type == "dueling_dqn":
        patterns = ["*dueling_dqn_final.pth", "*dueling_dqn_best.pth"]
    elif agent_type == "ppo":
        patterns = ["*ppo_final.pth", "*ppo_best.pth"]
    elif agent_type == "a2c":
        patterns = ["*a2c_final.pth", "*a2c_best.pth"]
    elif agent_type == "improved_a2c":
        patterns = ["*improved_a2c_final.pth", "*improved_a2c_best.pth"]
    elif agent_type == "improved_pg":
        patterns = ["*improved_pg_final.pth", "*improved_pg_best.pth"]
    elif agent_type == "pg":
        patterns = ["*pg_final.pth", "*pg_best.pth"]

    for pattern in patterns:
        files = glob.glob(os.path.join(MODEL_DIR, "**", pattern), recursive=True)
        if files:
            # 按修改时间排序，取最新的
            files.sort(key=os.path.getmtime, reverse=True)
            return files[0]
    return None


def board_to_observation(board: List[List[int]], current_player: int) -> np.ndarray:
    """将 Java 棋盘格式转换为 agent 的观察格式
    Java: board[15][15], 0=空, 1=黑, 2=白
    Agent: obs[3][15][15], channel0=我方棋子, channel1=对方棋子, channel2=是否黑棋
    """
    board_np = np.array(board, dtype=np.int8)
    my_piece = current_player  # 1=黑, 2=白
    opp_piece = 3 - my_piece

    obs = np.zeros((3, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    obs[0] = (board_np == my_piece).astype(np.float32)
    obs[1] = (board_np == opp_piece).astype(np.float32)
    obs[2] = np.full((BOARD_SIZE, BOARD_SIZE), 1.0 if current_player == 1 else 0.0, dtype=np.float32)

    return obs


def get_legal_actions(board: List[List[int]]) -> List[int]:
    """获取合法动作列表"""
    actions = []
    for i in range(BOARD_SIZE):
        for j in range(BOARD_SIZE):
            if board[i][j] == 0:
                actions.append(i * BOARD_SIZE + j)
    return actions


# === FastAPI 应用 ===

app = FastAPI(title="五子棋 AI 服务", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"service": "五子棋 AI 推理服务", "status": "running", "version": "1.0.0"}


@app.get("/api/agents", response_model=List[AgentInfo])
async def list_agents():
    """列出所有可用的 AI 智能体及其可用模型"""
    agents_info = [
        AgentInfo(agent_type="dueling_dqn", display_name="Dueling DQN",
                  description="Dueling DQN + 优先经验回放 + N步回报，最强策略网络",
                  available_models=_find_models_for("dueling_dqn")),
        AgentInfo(agent_type="ppo", display_name="PPO",
                  description="近端策略优化，稳定的策略梯度算法",
                  available_models=_find_models_for("ppo")),
        AgentInfo(agent_type="dqn", display_name="DQN",
                  description="Double DQN，经典值函数方法",
                  available_models=_find_models_for("dqn")),
        AgentInfo(agent_type="a2c", display_name="A2C",
                  description="优势演员评论家算法",
                  available_models=_find_models_for("a2c")),
        AgentInfo(agent_type="improved_a2c", display_name="Improved A2C",
                  description="改进版 A2C (GAE + 残差网络)",
                  available_models=_find_models_for("improved_a2c")),
        AgentInfo(agent_type="improved_pg", display_name="Improved PG",
                  description="改进版策略梯度 (GAE + N步回报)",
                  available_models=_find_models_for("improved_pg")),
        AgentInfo(agent_type="greedy", display_name="Greedy",
                  description="启发式贪心算法（无需模型）",
                  available_models=[]),
        AgentInfo(agent_type="random", display_name="Random",
                  description="随机落子基线（无需模型）",
                  available_models=[]),
    ]
    return agents_info


@app.post("/api/move", response_model=MoveResponse)
async def get_move(request: MoveRequest):
    """根据棋盘状态获取 AI 落子"""
    import time
    start_time = time.time()

    # 验证棋盘
    if len(request.board) != BOARD_SIZE or any(len(row) != BOARD_SIZE for row in request.board):
        raise HTTPException(status_code=400, detail=f"棋盘大小必须为 {BOARD_SIZE}x{BOARD_SIZE}")

    # 获取合法动作
    legal_actions = get_legal_actions(request.board)
    if not legal_actions:
        raise HTTPException(status_code=400, detail="棋盘已满，无法落子")

    try:
        # 获取 agent
        agent = get_agent(request.agent_type, request.model_path)

        # 转换棋盘格式
        obs = board_to_observation(request.board, request.current_player)

        # 推理
        action = agent.select_action(obs, legal_actions, training=False)

        # 验证动作合法性
        if action not in legal_actions:
            # 如果 agent 返回了非法动作，回退到随机选择
            print(f"[AI Server] 警告: agent 返回非法动作 {action}，回退到随机")
            action = int(np.random.choice(legal_actions))

        row = action // BOARD_SIZE
        col = action % BOARD_SIZE
        thinking_time = (time.time() - start_time) * 1000

        return MoveResponse(
            row=row,
            col=col,
            action=action,
            agent_type=request.agent_type,
            thinking_time_ms=round(thinking_time, 2)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI 推理失败: {str(e)}")


@app.post("/api/reset-cache")
async def reset_cache():
    """清除 agent 缓存，重新加载模型"""
    loaded_agents.clear()
    return {"message": "缓存已清除"}


def _find_models_for(agent_type: str) -> List[str]:
    """查找某个 agent 类型的所有可用模型"""
    patterns_map = {
        "dqn": ["*dqn_final.pth", "*dqn_best.pth"],
        "dueling_dqn": ["*dueling_dqn_final.pth", "*dueling_dqn_best.pth"],
        "ppo": ["*ppo_final.pth", "*ppo_best.pth"],
        "a2c": ["*a2c_final.pth", "*a2c_best.pth"],
        "improved_a2c": ["*improved_a2c_final.pth", "*improved_a2c_best.pth"],
        "improved_pg": ["*improved_pg_final.pth", "*improved_pg_best.pth"],
        "pg": ["*pg_final.pth", "*pg_best.pth"],
    }
    patterns = patterns_map.get(agent_type, [])
    models = []
    for pattern in patterns:
        files = glob.glob(os.path.join(MODEL_DIR, "**", pattern), recursive=True)
        for f in files:
            # 返回相对路径
            rel_path = os.path.relpath(f, BASE_DIR).replace("\\", "/")
            models.append(rel_path)
    return sorted(set(models))


if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("五子棋 AI 推理服务启动")
    print(f"地址: http://localhost:8000")
    print(f"API 文档: http://localhost:8000/docs")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000)
