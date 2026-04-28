"""
全局配置文件
"""
import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 棋盘配置
BOARD_SIZE = 15
NUM_ACTIONS = BOARD_SIZE * BOARD_SIZE  # 225


# 训练配置
class TrainConfig:
    # DQN参数
    DQN_LR = 3e-4
    DQN_GAMMA = 0.99
    DQN_EPSILON_START = 1.0
    DQN_EPSILON_END = 0.02
    DQN_EPSILON_DECAY = 0.9995
    DQN_BATCH_SIZE = 128
    DQN_MEMORY_SIZE = 100000
    DQN_TARGET_UPDATE = 250  # 每隔多少步更新target网络

    # Policy Gradient参数
    PG_LR = 3e-4
    PG_GAMMA = 0.99

    # A2C参数
    A2C_LR = 3e-4
    A2C_GAMMA = 0.99
    A2C_ENTROPY_COEF = 0.02


    # 训练轮次
    NUM_EPISODES = 10000
    EVAL_INTERVAL = 100
    SAVE_INTERVAL = 500


    # 自博弈
    SELF_PLAY_UPDATE_THRESHOLD = 0.55  # 胜率超过55%才更新对手

    # 对抗GreedyAgent的强化训练
    GREEDY_HARDENING_BUDGET_RATIO = 0.20
    GREEDY_HARDENING_BLOCK_GAMES = 200
    GREEDY_HARDENING_MAX_ROUNDS = 3
    GREEDY_HARDENING_RANDOM_DROP_TOLERANCE = 0.10
    GREEDY_MODEL_SELECTION_EVAL_GAMES = 20
    PPO_GREEDY_EARLY_STOP_MIN_BEST_WIN_RATE = 0.40
    PPO_GREEDY_EARLY_STOP_DROP_TOLERANCE = 0.20


# 服务器配置
class ServerConfig:
    HOST = "localhost"
    PORT = 8080
    BASE_URL = f"http://{HOST}:{PORT}"
    WS_URL = f"ws://{HOST}:{PORT}/ws/game"


# 模型保存路径
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)
