"""
自博弈训练引擎
"""
import numpy as np
from typing import Tuple, List, Optional, Dict, Callable
import random
from tqdm import tqdm

import sys

sys.path.append('..')
from env.fiveinarow_env import FiveInARowEnv, Player
from agents.base_agent import BaseAgent
from agents.random_agent import RandomAgent
from config import TrainConfig


class SelfPlayEngine:
    """
    自博弈训练引擎

    让智能体与指定对手进行对弈训练
    """

    def __init__(self, env: FiveInARowEnv, agent: BaseAgent,
                 opponent: Optional[BaseAgent] = None):
        """
        Args:
            env: 游戏环境
            agent: 正在训练的智能体
            opponent: 对手智能体 (None则使用随机策略)
        """
        self.env = env
        self.agent = agent
        self.opponent = opponent or RandomAgent()

    def _store_agent_transition(self, state: np.ndarray, action: int,
                                reward: float, next_state: np.ndarray,
                                done: bool):
        """兼容不同智能体的经验存储接口。"""
        try:
            self.agent.store_transition(state, action, reward, next_state, done)
        except TypeError:
            self.agent.store_transition(reward, done)

    @staticmethod
    def _clip_reward(reward: float) -> float:
        """限制单步回报范围，避免稠密奖励造成训练震荡。"""
        return float(np.clip(reward, -10.0, 10.0))

    def _count_immediate_winning_moves(self, player: Player) -> int:
        """统计指定棋手在当前棋盘下一步即可获胜的落点数。"""
        winning_moves = 0
        for action in self.env.get_legal_actions():
            row, col = self.env._action_to_pos(action)
            self.env.board[row, col] = player.value
            if self.env._check_win(row, col):
                winning_moves += 1
            self.env.board[row, col] = Player.EMPTY.value
        return winning_moves

    def play_game(self, training: bool = True,
                  agent_first: bool = True) -> Tuple[int, int, Dict]:
        """
        进行一局游戏

        Args:
            training: 是否为训练模式
            agent_first: 智能体是否执黑先行

        Returns:
            winner: 胜者 (1=agent胜, -1=opponent胜, 0=平局)
            moves: 总步数
            info: 额外信息
        """
        state = self.env.reset()
        done = False
        moves = 0

        # 确定执棋顺序
        agent_player = Player.BLACK if agent_first else Player.WHITE
        opponent_player = Player.WHITE if agent_first else Player.BLACK

        while not done:
            current_player = self.env.current_player
            legal_actions = self.env.get_legal_actions()

            if current_player != agent_player:
                # 如果智能体后手，先让对手走到智能体自己的决策点。
                action = self.opponent.select_action(state, legal_actions, training=False)
                state, _, done, info = self.env.step(action)
                moves += 1
                continue

            # 一个训练样本定义为：智能体落子 -> 对手应手 -> 下一次轮到智能体
            agent_state = state.copy()
            action = self.agent.select_action(agent_state, legal_actions, training)
            opponent_wins_before = self._count_immediate_winning_moves(opponent_player) if training else 0

            opponent_state, agent_reward, done, info = self.env.step(action)
            moves += 1

            transition_reward = agent_reward
            next_state = opponent_state

            if not done:
                opponent_wins_after = self._count_immediate_winning_moves(opponent_player) if training else 0
                if training:
                    if opponent_wins_before > 0 and opponent_wins_after == 0:
                        transition_reward += 2.0
                    elif opponent_wins_after > opponent_wins_before:
                        transition_reward -= 3.0
                    elif opponent_wins_after > 0:
                        transition_reward -= 2.0

                opponent_legal_actions = self.env.get_legal_actions()
                opponent_action = self.opponent.select_action(
                    opponent_state, opponent_legal_actions, training=False
                )
                next_state, opponent_reward, done, info = self.env.step(opponent_action)
                moves += 1
                transition_reward -= opponent_reward

            transition_reward = self._clip_reward(transition_reward)

            if training:
                self._store_agent_transition(
                    agent_state, action, transition_reward, next_state, done
                )
                if done:
                    self.agent.episode_end(transition_reward)

            state = next_state

        # 计算结果
        winner_name = info.get("winner")
        if winner_name == agent_player.name:
            winner = 1
        elif winner_name == opponent_player.name:
            winner = -1
        else:
            winner = 0

        return winner, moves, info

    def play_games(self, num_games: int, training: bool = True,
                   alternate: bool = True) -> Dict:
        """
        进行多局游戏

        Args:
            num_games: 游戏局数
            training: 是否训练模式
            alternate: 是否交替执黑

        Returns:
            统计信息字典
        """
        stats = {"wins": 0, "losses": 0, "draws": 0, "total_moves": 0}

        for i in range(num_games):
            agent_first = (i % 2 == 0) if alternate else True
            winner, moves, _ = self.play_game(training, agent_first)

            if winner == 1:
                stats["wins"] += 1
            elif winner == -1:
                stats["losses"] += 1
            else:
                stats["draws"] += 1
            stats["total_moves"] += moves

        stats["win_rate"] = stats["wins"] / num_games
        stats["avg_moves"] = stats["total_moves"] / num_games

        return stats

    def self_play_training(self, num_games: int = TrainConfig.NUM_EPISODES,
                           eval_interval: int = TrainConfig.EVAL_INTERVAL,
                           save_interval: int = TrainConfig.SAVE_INTERVAL,
                           save_path: str = None,
                           plot_interval: Optional[int] = None,
                           progress_callback: Optional[Callable[[Dict], None]] = None) -> Dict:
        """
        自博弈训练主循环

        Args:
            num_games: 训练局数
            eval_interval: 评估间隔
            save_interval: 保存间隔
            save_path: 模型保存路径

        Returns:
            训练统计信息
        """
        total_stats = {"wins": 0, "losses": 0, "draws": 0}
        interval_stats = {"wins": 0, "losses": 0, "draws": 0}
        losses = []
        history = []

        pbar = tqdm(range(1, num_games + 1), desc="Training")

        def build_snapshot(current_game: int) -> Dict:
            snapshot = {
                "wins": total_stats["wins"],
                "losses": total_stats["losses"],
                "draws": total_stats["draws"],
                "win_rate": total_stats["wins"] / current_game if current_game else 0.0,
                "avg_loss": float(np.mean(losses) if losses else 0),
                "history": list(history),
            }
            return snapshot

        def flush_interval(current_game: int, games_in_interval: int):
            if games_in_interval <= 0:
                return
            avg_loss = np.mean(losses[-games_in_interval:]) if losses else 0
            history.append({
                "game": current_game,
                "interval_games": games_in_interval,
                "interval_win_rate": interval_stats["wins"] / games_in_interval,
                "interval_loss_rate": interval_stats["losses"] / games_in_interval,
                "interval_draw_rate": interval_stats["draws"] / games_in_interval,
                "overall_win_rate": total_stats["wins"] / current_game,
                "avg_loss": float(avg_loss),
                "epsilon": float(getattr(self.agent, "epsilon", 0.0)),
            })
            if progress_callback and plot_interval and current_game % plot_interval == 0:
                progress_callback(build_snapshot(current_game))

        report_interval = min(100, num_games)

        for game in pbar:
            # 进行一局游戏
            winner, moves, _ = self.play_game(training=True, agent_first=(game % 2 == 0))

            # 训练
            loss = self.agent.train_step()
            if loss is not None and loss != 0:
                losses.append(loss)

            # 更新统计
            if winner == 1:
                total_stats["wins"] += 1
                interval_stats["wins"] += 1
            elif winner == -1:
                total_stats["losses"] += 1
                interval_stats["losses"] += 1
            else:
                total_stats["draws"] += 1
                interval_stats["draws"] += 1

            # 更新进度条
            pbar.set_postfix({
                "w": interval_stats["wins"],
                "l": interval_stats["losses"],
                "d": interval_stats["draws"],
                "ε": getattr(self.agent, 'epsilon', 0)
            })

            # 定期评估
            if game % report_interval == 0:
                flush_interval(game, report_interval)
                win_rate = interval_stats["wins"] / report_interval
                avg_loss = np.mean(losses[-report_interval:]) if losses else 0
                print(f"\nGame {game}/{num_games} | "
                      f"Win: {interval_stats['wins']} | "
                      f"Loss: {interval_stats['losses']} | "
                      f"Draw: {interval_stats['draws']} | "
                      f"Win Rate: {win_rate:.2%} | "
                      f"Avg Loss: {avg_loss:.4f}")
                interval_stats = {"wins": 0, "losses": 0, "draws": 0}

            # 定期保存模型
            if save_path and game % save_interval == 0:
                self.agent.save(f"{save_path}_game{game}.pth")

        remaining_games = num_games % report_interval
        if remaining_games:
            flush_interval(num_games, remaining_games)

        # 保存最终模型
        if save_path:
            self.agent.save(f"{save_path}_final.pth")

        # 计算总体统计
        total_stats["win_rate"] = total_stats["wins"] / num_games
        total_stats["avg_loss"] = np.mean(losses) if losses else 0
        total_stats["history"] = history
        if progress_callback:
            progress_callback(build_snapshot(num_games))

        return total_stats


class IterativeSelfPlay:
    """
    迭代式自博弈训练 (类似AlphaZero)

    不断用最新版本的智能体作为对手进行训练
    """

    def __init__(self, env: FiveInARowEnv, agent_class, agent_kwargs: dict,
                 save_dir: str = "models"):
        """
        Args:
            env: 游戏环境
            agent_class: 智能体类
            agent_kwargs: 智能体初始化参数
            save_dir: 模型保存目录
        """
        self.env = env
        self.agent_class = agent_class
        self.agent_kwargs = agent_kwargs
        self.save_dir = save_dir

        # 创建初始最佳智能体
        self.best_agent = agent_class(**agent_kwargs)
        self.iteration = 0

    def train_iteration(self, num_games: int = 1000,
                        eval_games: int = 100) -> Tuple[bool, float]:
        """
        进行一次训练迭代

        Args:
            num_games: 训练局数
            eval_games: 评估局数

        Returns:
            updated: 是否更新了最佳智能体
            win_rate: 新智能体对最佳智能体的胜率
        """
        self.iteration += 1
        print(f"\n{'=' * 50}")
        print(f"Iteration {self.iteration}")
        print(f"{'=' * 50}")

        # 创建新智能体进行训练
        new_agent = self.agent_class(**self.agent_kwargs)

        # 阶段1: 与随机对手训练
        print("\nPhase 1: Training against random opponent...")
        engine = SelfPlayEngine(self.env, new_agent, RandomAgent())
        engine.self_play_training(
            num_games=num_games // 2,
            save_interval=999999  # 不保存中间模型
        )

        # 阶段2: 与当前最佳智能体训练
        print("\nPhase 2: Training against best agent...")
        engine = SelfPlayEngine(self.env, new_agent, self.best_agent)
        engine.self_play_training(
            num_games=num_games // 2,
            save_interval=999999
        )

        # 评估新智能体
        print("\nEvaluating new agent...")
        win_rate = self._evaluate_agent(new_agent, eval_games)

        # 决定是否更新
        if win_rate > TrainConfig.SELF_PLAY_UPDATE_THRESHOLD:
            print(f"New agent wins {win_rate:.1%} > {TrainConfig.SELF_PLAY_UPDATE_THRESHOLD:.0%}, updating best agent!")
            self.best_agent = new_agent
            self.best_agent.save(f"{self.save_dir}/best_iter{self.iteration}.pth")
            return True, win_rate
        else:
            print(
                f"New agent wins {win_rate:.1%} <= {TrainConfig.SELF_PLAY_UPDATE_THRESHOLD:.0%}, keeping current best.")
            return False, win_rate

    def _evaluate_agent(self, new_agent: BaseAgent, num_games: int) -> float:
        """评估新智能体对最佳智能体的胜率"""
        engine = SelfPlayEngine(self.env, new_agent, self.best_agent)
        stats = engine.play_games(num_games, training=False, alternate=True)
        return stats["win_rate"]

    def train(self, num_iterations: int = 10, games_per_iteration: int = 1000,
              eval_games: int = 100):
        """
        完整训练流程

        Args:
            num_iterations: 迭代次数
            games_per_iteration: 每次迭代训练局数
            eval_games: 每次迭代评估局数
        """
        history = []

        for i in range(num_iterations):
            updated, win_rate = self.train_iteration(games_per_iteration, eval_games)
            history.append({
                "iteration": i + 1,
                "updated": updated,
                "win_rate": win_rate
            })

        # 保存最终最佳模型
        self.best_agent.save(f"{self.save_dir}/best_final.pth")

        return history
