"""
改进的训练器 - 支持课程学习和更灵活的训练策略
"""
import os
import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import numpy as np

import sys
sys.path.append('..')
from env.improved_reward_env import ImprovedRewardEnv
from agents.base_agent import BaseAgent
from agents.random_agent import RandomAgent
from agents.greedy_agent import GreedyAgent
from agents.dueling_dqn_agent import DuelingDQNAgent
from agents.ppo_agent import PPOAgent
from agents.improved_a2c_agent import ImprovedA2CAgent
from agents.improved_policy_gradient_agent import ImprovedPolicyGradientAgent
from training.evaluator import Evaluator
from training.plot_utils import save_json, save_metric_curves
from config import TrainConfig, BOARD_SIZE, MODEL_DIR


class ImprovedTrainer:
    """
    改进的训练器

    支持功能:
    1. 课程学习 (Curriculum Learning)
    2. 改进的奖励函数
    3. 迭代式自博弈
    4. 更详细的训练监控
    5. 模型选择和保存
    """

    def __init__(self, save_dir: str = None, use_improved_reward: bool = True,
                 plot_interval: int = 1000):
        """初始化训练器"""
        self.use_improved_reward = use_improved_reward
        self.plot_interval = plot_interval

        # 创建环境
        if use_improved_reward:
            self.env = ImprovedRewardEnv(BOARD_SIZE, use_intermediate_reward=True)
        else:
            from env.fiveinarow_env import FiveInARowEnv
            self.env = FiveInARowEnv(BOARD_SIZE)

        self.save_dir = save_dir or MODEL_DIR
        os.makedirs(self.save_dir, exist_ok=True)

        # 创建时间戳子目录
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(self.save_dir, self.timestamp)
        os.makedirs(self.run_dir, exist_ok=True)

        self.training_history = []

    def create_agent(self, agent_type: str, **kwargs) -> BaseAgent:
        """创建智能体"""
        agent_classes = {
            "dueling_dqn": DuelingDQNAgent,
            "ppo": PPOAgent,
            "a2c": ImprovedA2CAgent,
            "pg": ImprovedPolicyGradientAgent,
            "improved_a2c": ImprovedA2CAgent,
            "improved_pg": ImprovedPolicyGradientAgent,
            "random": RandomAgent,
            "greedy": GreedyAgent,
        }

        if agent_type not in agent_classes:
            raise ValueError(f"Unknown agent type: {agent_type}. "
                             f"Available: {list(agent_classes.keys())}")

        agent_class = agent_classes[agent_type]
        return agent_class(**kwargs)

    def curriculum_learning(self, agent_type: str,
                            total_games: int = 30000,
                            **agent_kwargs) -> Dict:
        """
        课程学习训练

        从简单到复杂逐步增加对手难度:
        1. 随机对手 (0-30%)
        2. 贪心对手 (30-60%)
        3. 早期自身模型 (60-85%)
        4. 最新自身模型 (85-100%)
        """
        print(f"\n{'=' * 60}")
        print(f"Curriculum Learning Training: {agent_type}")
        print(f"Total Games: {total_games}")
        print(f"Using Improved Reward: {self.use_improved_reward}")
        print(f"{'=' * 60}\n")

        # 创建主智能体
        agent = self.create_agent(agent_type, **agent_kwargs)

        # 课程阶段定义
        curriculum_stages = [
            ("random", int(total_games * 0.35), "Stage 1: Random Opponent"),
            ("greedy", int(total_games * 0.35), "Stage 2: Greedy Opponent"),
            ("self_early", int(total_games * 0.20), "Stage 3: Early Self"),
            ("self_latest", total_games - int(total_games * 0.35) - int(total_games * 0.35) - int(total_games * 0.20), "Stage 4: Latest Self"),
        ]

        # 用于自博弈的历史模型
        early_self_model = None
        training_points = []
        eval_points = []

        # 总体统计
        total_stats = {"wins": 0, "losses": 0, "draws": 0, "training_losses": []}
        all_rewards = []

        # 逐阶段训练
        games_completed = 0
        for stage_name, num_games, stage_desc in curriculum_stages:
            print(f"\n{'#' * 50}")
            print(f"# {stage_desc}")
            print(f"# Games: {num_games}")
            print(f"{'#' * 50}\n")

            # 创建对手
            if stage_name == "random":
                opponent = RandomAgent()
            elif stage_name == "greedy":
                opponent = GreedyAgent()
            elif stage_name == "self_early":
                # 使用30%进度时的模型
                if early_self_model is None:
                    opponent = GreedyAgent()  # fallback
                else:
                    opponent = self.create_agent(agent_type, **agent_kwargs)
                    opponent.load(early_self_model)
                    opponent.set_training(False)
            elif stage_name == "self_latest":
                # 使用最新的模型
                opponent = self.create_agent(agent_type, **agent_kwargs)
                opponent.load(os.path.join(self.run_dir, f"{agent_type}_current.pth"))
                opponent.set_training(False)

            # 执行训练
            from training.self_play import SelfPlayEngine
            engine = SelfPlayEngine(self.env, agent, opponent)

            def on_stage_progress(stage_history: List[Dict], stage_stats_snapshot: Dict, stage_losses: List[float]):
                decorated_points = []
                for point in stage_history:
                    decorated_point = dict(point)
                    decorated_point["stage"] = stage_name
                    decorated_points.append(decorated_point)

                partial_total_stats = {
                    "wins": total_stats["wins"] + stage_stats_snapshot["wins"],
                    "losses": total_stats["losses"] + stage_stats_snapshot["losses"],
                    "draws": total_stats["draws"] + stage_stats_snapshot["draws"],
                    "training_losses": total_stats["training_losses"] + stage_losses,
                }
                partial_result = {
                    "agent_type": agent_type,
                    "total_games": total_games,
                    "training_stats": partial_total_stats,
                    "training_points": training_points + decorated_points,
                    "eval_points": list(eval_points),
                    "use_improved_reward": self.use_improved_reward,
                }
                self._save_curriculum_artifacts(agent_type, partial_result)

            stage_stats, stage_rewards, stage_points = self._train_with_monitor(
                engine, num_games,
                prefix=f"[{stage_name}]",
                save_interval=500,
                game_offset=games_completed,
                plot_interval=self.plot_interval,
                progress_callback=on_stage_progress,
            )
            for point in stage_points:
                point["stage"] = stage_name
            training_points.extend(stage_points)

            # 更新统计
            total_stats["wins"] += stage_stats["wins"]
            total_stats["losses"] += stage_stats["losses"]
            total_stats["draws"] += stage_stats["draws"]
            total_stats["training_losses"].extend(stage_rewards)
            all_rewards.extend(stage_rewards)

            # 保存当前模型
            current_model_path = os.path.join(self.run_dir, f"{agent_type}_current.pth")
            agent.save(current_model_path)

            # 在第一阶段结束时保存early模型
            if stage_name == "random" and early_self_model is None:
                early_self_model = os.path.join(self.run_dir, f"{agent_type}_early.pth")
                agent.save(early_self_model)

            games_completed += num_games

            # 定期评估
            eval_points.append(self._evaluate_and_report(agent, games_completed, total_games))
            partial_result = {
                "agent_type": agent_type,
                "total_games": total_games,
                "training_stats": total_stats,
                "training_points": training_points,
                "eval_points": eval_points,
                "use_improved_reward": self.use_improved_reward,
            }
            self._save_curriculum_artifacts(agent_type, partial_result)

        # 训练完成后最终评估
        print(f"\n{'=' * 60}")
        print("Final Evaluation")
        print(f"{'=' * 60}\n")

        final_eval = self._final_evaluation(agent)

        # 保存最终模型
        agent.save(os.path.join(self.run_dir, f"{agent_type}_final.pth"))

        # 记录结果
        result = {
            "agent_type": agent_type,
            "total_games": total_games,
            "training_stats": total_stats,
            "training_points": training_points,
            "eval_points": eval_points,
            "final_eval": final_eval,
            "use_improved_reward": self.use_improved_reward,
        }

        self._save_curriculum_artifacts(agent_type, result)
        self.training_history.append(result)
        self._save_history()

        return result

    def iterative_self_play(self, agent_type: str = "ppo",
                            num_iterations: int = 20,
                            games_per_iteration: int = 2000,
                            eval_games: int = 200,
                            **agent_kwargs) -> Dict:
        """
        迭代式自博弈训练

        每次迭代:
        1. 用当前最佳模型训练新模型
        2. 评估新模型对最佳模型的胜率
        3. 如果胜率超过阈值，更新最佳模型
        """
        print(f"\n{'=' * 60}")
        print(f"Iterative Self-Play Training: {agent_type}")
        print(f"Iterations: {num_iterations}, Games per iteration: {games_per_iteration}")
        print(f"Evaluation games: {eval_games}")
        print(f"Using Improved Reward: {self.use_improved_reward}")
        print(f"{'=' * 60}\n")

        # 创建初始最佳模型
        best_agent = self.create_agent(agent_type, **agent_kwargs)

        # 首先用随机对手预训练
        print("\nPre-training with random opponent...")
        from training.self_play import SelfPlayEngine
        engine = SelfPlayEngine(self.env, best_agent, RandomAgent())
        engine.self_play_training(
            num_games=1000,
            save_interval=999999
        )

        best_agent.save(os.path.join(self.run_dir, f"{agent_type}_best.pth"))

        history = []
        for iteration in range(1, num_iterations + 1):
            print(f"\n{'#' * 50}")
            print(f"# Iteration {iteration}/{num_iterations}")
            print(f"{'#' * 50}\n")

            # 创建新智能体
            new_agent = self.create_agent(agent_type, **agent_kwargs)

            # 加载最佳模型的参数作为起点（warm start）
            try:
                new_agent.load(os.path.join(self.run_dir, f"{agent_type}_best.pth"))
            except:
                pass

            # 与最佳模型对战训练
            print("Training against best model...")
            engine = SelfPlayEngine(self.env, new_agent, best_agent)
            engine.self_play_training(
                num_games=games_per_iteration,
                save_interval=999999
            )

            # 评估新模型
            print("Evaluating new model...")
            evaluator = Evaluator(self.env)
            stats = evaluator.evaluate_against_agent(new_agent, best_agent, eval_games)

            win_rate = stats["win_rate"]
            print(f"New agent win rate: {win_rate:.2%}")

            # 决定是否更新
            update_threshold = 0.52  # 稍微降低阈值，更容易更新
            if win_rate > update_threshold:
                print(f"New agent wins {win_rate:.1%} > {update_threshold:.0%}, updating best agent!")
                best_agent = new_agent
                best_agent.save(os.path.join(self.run_dir, f"{agent_type}_best.pth"))
                updated = True
            else:
                print(f"New agent wins {win_rate:.1%} <= {update_threshold:.0%}, keeping current best.")
                updated = False

            history.append({
                "iteration": iteration,
                "win_rate": win_rate,
                "updated": updated
            })

        # 保存最终模型
        best_agent.save(os.path.join(self.run_dir, f"{agent_type}_final.pth"))

        # 最终评估
        print("\nFinal Evaluation:")
        final_eval = self._final_evaluation(best_agent)

        result = {
            "agent_type": agent_type,
            "num_iterations": num_iterations,
            "history": history,
            "final_eval": final_eval,
            "use_improved_reward": self.use_improved_reward,
        }

        self._save_iterative_artifacts(agent_type, result)
        self.training_history.append(result)
        self._save_history()

        return result

    def _train_with_monitor(self, engine, num_games: int,
                            prefix: str = "",
                            save_interval: int = 500,
                            game_offset: int = 0,
                            plot_interval: Optional[int] = None,
                            progress_callback=None) -> Tuple[Dict, List, List]:
        """
        带监控的训练

        Returns:
            stats: 统计信息
            losses: 损失列表
        """
        stats = {"wins": 0, "losses": 0, "draws": 0}
        losses = []
        history = []

        for game in range(1, num_games + 1):
            # 进行一局游戏
            winner, moves, _ = engine.play_game(training=True, agent_first=(game % 2 == 0))

            # 训练
            loss = engine.agent.train_step()
            if loss is not None and loss > 0:
                losses.append(loss)

            # 更新统计
            if winner == 1:
                stats["wins"] += 1
            elif winner == -1:
                stats["losses"] += 1
            else:
                stats["draws"] += 1

            # 打印进度
            if game % 100 == 0:
                win_rate = stats["wins"] / game
                avg_loss = np.mean(losses[-100:]) if losses else 0
                epsilon = getattr(engine.agent, 'epsilon', 0)
                history.append({
                    "game": game_offset + game,
                    "stage_game": game,
                    "win_rate": win_rate,
                    "loss_rate": stats["losses"] / game,
                    "draw_rate": stats["draws"] / game,
                    "avg_loss": float(avg_loss),
                    "epsilon": float(epsilon),
                })
                print(f"{prefix} Game {game}/{num_games} | "
                      f"Win Rate: {win_rate:.2%} | "
                      f"Avg Loss: {avg_loss:.4f} | "
                      f"ε: {epsilon:.3f}")
            if progress_callback and plot_interval and (game_offset + game) % plot_interval == 0:
                progress_callback(list(history), dict(stats), list(losses))

        if num_games % 100 != 0:
            epsilon = getattr(engine.agent, 'epsilon', 0)
            history.append({
                "game": game_offset + num_games,
                "stage_game": num_games,
                "win_rate": stats["wins"] / num_games,
                "loss_rate": stats["losses"] / num_games,
                "draw_rate": stats["draws"] / num_games,
                "avg_loss": float(np.mean(losses) if losses else 0),
                "epsilon": float(epsilon),
            })
        if progress_callback:
            progress_callback(list(history), dict(stats), list(losses))

        return stats, losses, history

    def _evaluate_and_report(self, agent: BaseAgent,
                             games_completed: int,
                             total_games: int):
        """评估并报告"""
        evaluator = Evaluator(self.env)

        # 评估对随机
        stats_random = evaluator.evaluate(agent, "random", num_games=50)
        print(f"\nvs Random: {stats_random['win_rate']:.2%} win rate")

        # 评估对贪心
        stats_greedy = evaluator.evaluate(agent, "greedy", num_games=50)
        print(f"vs Greedy: {stats_greedy['win_rate']:.2%} win rate")

        print(f"Progress: {games_completed}/{total_games} ({games_completed/total_games*100:.1f}%)")
        return {
            "game": games_completed,
            "vs_random_win_rate": stats_random["win_rate"],
            "vs_greedy_win_rate": stats_greedy["win_rate"],
            "progress_ratio": games_completed / total_games,
        }

    def _final_evaluation(self, agent: BaseAgent) -> Dict:
        """最终评估"""
        evaluator = Evaluator(self.env)

        results = {}
        opponents = ["random", "greedy"]
        for opp in opponents:
            stats = evaluator.evaluate(agent, opp, num_games=100)
            results[opp] = stats

        return results

    def _save_history(self):
        """保存训练历史"""
        history_path = os.path.join(self.run_dir, "training_history.json")

        serializable_history = []
        for record in self.training_history:
            serializable_record = {}
            for k, v in record.items():
                if isinstance(v, (int, float, str, bool)):
                    serializable_record[k] = v
                elif isinstance(v, dict):
                    serializable_record[k] = {kk: vv for kk, vv in v.items()
                                              if isinstance(vv, (int, float, str, bool))}
            serializable_history.append(serializable_record)

        with open(history_path, 'w') as f:
            json.dump(serializable_history, f, indent=2)

    def _save_curriculum_artifacts(self, agent_type: str, result: Dict):
        """保存课程学习训练曲线。"""
        save_json(os.path.join(self.run_dir, f"{agent_type}_curriculum_summary.json"), result)
        save_metric_curves(
            self.run_dir,
            f"{agent_type}_curriculum_training_curves",
            result.get("training_points", []),
            title=f"{agent_type.upper()} Curriculum Training",
            x_key="game",
            groups=[
                ("Training Win/Loss", [
                    ("win_rate", "win rate"),
                    ("loss_rate", "loss rate"),
                    ("draw_rate", "draw rate"),
                ]),
                ("Optimization", [
                    ("avg_loss", "avg loss"),
                    ("epsilon", "epsilon"),
                ]),
            ],
        )
        save_metric_curves(
            self.run_dir,
            f"{agent_type}_curriculum_eval_curves",
            result.get("eval_points", []),
            title=f"{agent_type.upper()} Curriculum Evaluation",
            x_key="game",
            groups=[
                ("Evaluation Win Rate", [
                    ("vs_random_win_rate", "vs random"),
                    ("vs_greedy_win_rate", "vs greedy"),
                ]),
                ("Progress", [
                    ("progress_ratio", "progress"),
                ]),
            ],
        )

    def _save_iterative_artifacts(self, agent_type: str, result: Dict):
        """保存迭代自博弈曲线。"""
        save_json(os.path.join(self.run_dir, f"{agent_type}_iterative_summary.json"), result)
        points = []
        for point in result.get("history", []):
            points.append({
                "iteration": point["iteration"],
                "win_rate": point["win_rate"],
                "updated": 1.0 if point["updated"] else 0.0,
            })
        save_metric_curves(
            self.run_dir,
            f"{agent_type}_iterative_curves",
            points,
            title=f"{agent_type.upper()} Iterative Self-Play",
            x_key="iteration",
            groups=[
                ("Iteration Performance", [
                    ("win_rate", "win rate vs best"),
                    ("updated", "updated best model"),
                ]),
            ],
        )


def main():
    """主函数 - 示例训练脚本"""
    trainer = ImprovedTrainer(use_improved_reward=True)

    # 选择训练策略
    print("\nAvailable training strategies:")
    print("1. Curriculum Learning")
    print("2. Iterative Self-Play")

    choice = input("Enter your choice (1 or 2): ")

    if choice == "1":
        # 课程学习
        result = trainer.curriculum_learning(
            agent_type="ppo",
            total_games=30000,
        )
    elif choice == "2":
        # 迭代自博弈
        result = trainer.iterative_self_play(
            agent_type="ppo",
            num_iterations=20,
            games_per_iteration=2000,
        )
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
