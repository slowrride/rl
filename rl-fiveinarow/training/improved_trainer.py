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

        curriculum_stages = self._build_curriculum_stages(agent_type, total_games)
        greedy_training_enabled = agent_type != "ppo"
        if not greedy_training_enabled:
            print("PPO curriculum: greedy removed from training opponents; greedy kept for evaluation only.\n")

        # 用于自博弈的历史模型
        early_self_model = None
        current_model_path = os.path.join(self.run_dir, f"{agent_type}_current.pth")
        best_vs_greedy_model_path = os.path.join(self.run_dir, f"{agent_type}_best_vs_greedy.pth")
        best_vs_greedy_info = self._init_best_vs_greedy_info(best_vs_greedy_model_path)
        greedy_hardening_games_used = 0
        greedy_hardening_budget = (
            int(total_games * TrainConfig.GREEDY_HARDENING_BUDGET_RATIO)
            if greedy_training_enabled else 0
        )
        training_points = []
        eval_points = []

        # 总体统计
        total_stats = {"wins": 0, "losses": 0, "draws": 0, "training_losses": []}
        all_rewards = []
        stopped_early = False
        early_stop_reason = None

        # 逐阶段训练
        games_completed = 0
        for stage in curriculum_stages:
            if games_completed >= total_games:
                break

            stage_name = stage["name"]
            num_games = min(stage["games"], total_games - games_completed)
            stage_desc = stage["description"]
            if num_games <= 0:
                break
            print(f"\n{'#' * 50}")
            print(f"# {stage_desc}")
            print(f"# Games: {num_games}")
            print(f"{'#' * 50}\n")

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

            stage_stats = {"wins": 0, "losses": 0, "draws": 0}
            stage_rewards: List[float] = []
            stage_points: List[Dict] = []
            stage_stats, stage_rewards, stage_points, stage_games_played = self._run_mixed_training_blocks(
                agent=agent,
                agent_type=agent_type,
                agent_kwargs=agent_kwargs,
                opponent_mix=stage["opponent_mix"],
                num_games=num_games,
                game_offset=games_completed,
                stage_name=stage_name,
                current_model_path=current_model_path,
                early_self_model=early_self_model,
                block_size=stage.get("block_size", 100),
                progress_callback=on_stage_progress,
                checkpoint_callback=lambda checkpoint_label, checkpoint_games_completed: self._evaluate_checkpoint_and_update_best(
                    agent=agent,
                    games_completed=checkpoint_games_completed,
                    total_games=total_games,
                    label=checkpoint_label,
                    best_vs_greedy_info=best_vs_greedy_info,
                ),
            )
            training_points.extend(stage_points)
            self._accumulate_stats(total_stats, stage_stats, stage_rewards)
            all_rewards.extend(stage_rewards)
            games_completed += stage_games_played

            # 在第一阶段结束时保存early模型
            if stage_name == "warmup_random" and early_self_model is None:
                early_self_model = os.path.join(self.run_dir, f"{agent_type}_early.pth")
                agent.save(early_self_model)

            # 定期评估
            stage_eval = self._evaluate_and_report(
                agent, games_completed, total_games, label=stage_name
            )
            eval_points.append(stage_eval)
            best_vs_greedy_info = self._update_best_vs_greedy_checkpoint(
                agent, stage_eval, best_vs_greedy_info, best_vs_greedy_model_path
            )

            target_greedy_win_rate = self._get_greedy_target(stage_eval["progress_ratio"])
            should_harden = (
                greedy_training_enabled
                and stage.get("allow_greedy_hardening", True)
                and stage_eval["vs_greedy_win_rate"] < target_greedy_win_rate
                and games_completed < total_games
                and greedy_hardening_games_used < greedy_hardening_budget
            )
            if should_harden:
                print(
                    f"\nGreedy hardening triggered: "
                    f"{stage_eval['vs_greedy_win_rate']:.2%} < target {target_greedy_win_rate:.2%}"
                )
                hardening_result = self._run_greedy_hardening(
                    agent=agent,
                    agent_type=agent_type,
                    agent_kwargs=agent_kwargs,
                    total_games=total_games,
                    games_completed=games_completed,
                    current_model_path=current_model_path,
                    early_self_model=early_self_model,
                    training_points=training_points,
                    eval_points=eval_points,
                    total_stats=total_stats,
                    greedy_hardening_games_used=greedy_hardening_games_used,
                    greedy_hardening_budget=greedy_hardening_budget,
                    baseline_random_win_rate=stage_eval["vs_random_win_rate"],
                    current_greedy_win_rate=stage_eval["vs_greedy_win_rate"],
                    target_greedy_win_rate=target_greedy_win_rate,
                    best_vs_greedy_info=best_vs_greedy_info,
                    best_vs_greedy_model_path=best_vs_greedy_model_path,
                )
                games_completed = hardening_result["games_completed"]
                greedy_hardening_games_used = hardening_result["greedy_hardening_games_used"]
                best_vs_greedy_info = hardening_result["best_vs_greedy_info"]

            if self._should_early_stop_ppo(agent_type, stage_name, stage_eval, best_vs_greedy_info):
                stopped_early = True
                early_stop_reason = (
                    f"{stage_name}: vs_greedy dropped to {stage_eval['vs_greedy_win_rate']:.2%} "
                    f"from best {best_vs_greedy_info['win_rate']:.2%}"
                )
                print(f"\n[PPOEarlyStop] {early_stop_reason}")
                if os.path.exists(best_vs_greedy_model_path):
                    agent.load(best_vs_greedy_model_path)
                    agent.set_training(False)
                    print("[PPOEarlyStop] Restored best_vs_greedy checkpoint for final evaluation.")
                partial_result = {
                    "agent_type": agent_type,
                    "total_games": total_games,
                    "training_stats": total_stats,
                    "training_points": training_points,
                    "eval_points": eval_points,
                    "best_vs_greedy": {
                        **best_vs_greedy_info,
                    },
                    "greedy_hardening_games": greedy_hardening_games_used,
                    "stopped_early": stopped_early,
                    "early_stop_reason": early_stop_reason,
                    "use_improved_reward": self.use_improved_reward,
                }
                self._save_curriculum_artifacts(agent_type, partial_result)
                break

            partial_result = {
                "agent_type": agent_type,
                "total_games": total_games,
                "training_stats": total_stats,
                "training_points": training_points,
                "eval_points": eval_points,
                "best_vs_greedy": {
                    **best_vs_greedy_info,
                },
                "greedy_hardening_games": greedy_hardening_games_used,
                "stopped_early": stopped_early,
                "early_stop_reason": early_stop_reason,
                "use_improved_reward": self.use_improved_reward,
            }
            self._save_curriculum_artifacts(agent_type, partial_result)

        # 训练完成后最终评估
        print(f"\n{'=' * 60}")
        print("Final Evaluation")
        print(f"{'=' * 60}\n")

        final_eval = self._final_evaluation(agent)
        best_vs_greedy_info = self._update_best_vs_greedy_checkpoint(
            agent,
            {
                "game": games_completed,
                "vs_random_win_rate": final_eval["random"]["win_rate"],
                "vs_greedy_win_rate": final_eval["greedy"]["win_rate"],
                "progress_ratio": 1.0,
                "label": "final_eval",
            },
            best_vs_greedy_info,
            best_vs_greedy_model_path,
        )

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
            "best_vs_greedy": {
                **best_vs_greedy_info,
            },
            "greedy_hardening_games": greedy_hardening_games_used,
            "stopped_early": stopped_early,
            "early_stop_reason": early_stop_reason,
            "use_improved_reward": self.use_improved_reward,
        }

        self._save_curriculum_artifacts(agent_type, result)
        self.training_history.append(result)
        self._save_history()

        return result

    @staticmethod
    def _build_curriculum_stages(agent_type: str, total_games: int) -> List[Dict]:
        """按算法返回课程学习阶段配置。"""
        if agent_type == "ppo":
            stage1 = int(total_games * 0.30)
            stage2 = int(total_games * 0.30)
            stage3 = int(total_games * 0.25)
            stage4 = total_games - stage1 - stage2 - stage3
            return [
                {
                    "name": "warmup_random",
                    "games": stage1,
                    "description": "Stage 1: Random Warmup",
                    "opponent_mix": [("random", 1.0)],
                    "block_size": 100,
                    "allow_greedy_hardening": False,
                },
                {
                    "name": "random_self_early_transition",
                    "games": stage2,
                    "description": "Stage 2: Random + Early Self",
                    "opponent_mix": [("random", 0.55), ("self_early", 0.45)],
                    "block_size": 50,
                    "allow_greedy_hardening": False,
                },
                {
                    "name": "self_play_growth",
                    "games": stage3,
                    "description": "Stage 3: Early Self + Latest Self",
                    "opponent_mix": [("self_early", 0.40), ("self_latest", 0.60)],
                    "block_size": 50,
                    "allow_greedy_hardening": False,
                },
                {
                    "name": "self_play_hardening",
                    "games": stage4,
                    "description": "Stage 4: Latest Self Focus",
                    "opponent_mix": [("self_latest", 1.0)],
                    "block_size": 50,
                    "allow_greedy_hardening": False,
                },
            ]

        # 默认课程：采用混合对手而不是硬切换，避免从random直接切到greedy导致策略整体崩塌。
        return [
            {
                "name": "warmup_random",
                "games": int(total_games * 0.25),
                "description": "Stage 1: Random Warmup",
                "opponent_mix": [("random", 1.0)],
                "block_size": 100,
                "allow_greedy_hardening": True,
            },
            {
                "name": "transition_random_greedy",
                "games": int(total_games * 0.25),
                "description": "Stage 2: Random/Greedy Transition",
                "opponent_mix": [("random", 0.7), ("greedy", 0.3)],
                "block_size": 50,
                "allow_greedy_hardening": True,
            },
            {
                "name": "tactical_greedy_self_early",
                "games": int(total_games * 0.25),
                "description": "Stage 3: Greedy + Early Self",
                "opponent_mix": [("greedy", 0.6), ("self_early", 0.4)],
                "block_size": 50,
                "allow_greedy_hardening": True,
            },
            {
                "name": "self_play_hardening",
                "games": total_games - int(total_games * 0.25) * 3,
                "description": "Stage 4: Greedy + Self Play",
                "opponent_mix": [("greedy", 0.2), ("self_early", 0.3), ("self_latest", 0.5)],
                "block_size": 50,
                "allow_greedy_hardening": True,
            },
        ]

    @staticmethod
    def _init_best_vs_greedy_info(model_path: str) -> Dict:
        return {
            "win_rate": -1.0,
            "vs_random_win_rate": -1.0,
            "game": 0,
            "label": None,
            "model_path": model_path,
        }

    @staticmethod
    def _accumulate_stats(total_stats: Dict, block_stats: Dict, block_rewards: List[float]):
        total_stats["wins"] += block_stats["wins"]
        total_stats["losses"] += block_stats["losses"]
        total_stats["draws"] += block_stats["draws"]
        total_stats["training_losses"].extend(block_rewards)

    def _run_mixed_training_blocks(self, agent: BaseAgent,
                                   agent_type: str,
                                   agent_kwargs: Dict,
                                   opponent_mix: List[Tuple[str, float]],
                                   num_games: int,
                                   game_offset: int,
                                   stage_name: str,
                                   current_model_path: str,
                                   early_self_model: Optional[str],
                                   block_size: int = 100,
                                   progress_callback=None,
                                   checkpoint_callback=None) -> Tuple[Dict, List[float], List[Dict], int]:
        """按对手混合配置执行若干训练块。"""
        stage_stats = {"wins": 0, "losses": 0, "draws": 0}
        stage_rewards: List[float] = []
        stage_points: List[Dict] = []
        games_played = 0

        for opponent_key, block_games in self._build_stage_blocks(num_games, opponent_mix, block_size=block_size):
            opponent = self._build_curriculum_opponent(
                agent_type=agent_type,
                opponent_key=opponent_key,
                agent_kwargs=agent_kwargs,
                early_self_model=early_self_model,
                current_model_path=current_model_path,
            )

            from training.self_play import SelfPlayEngine
            engine = SelfPlayEngine(self.env, agent, opponent)
            block_prefix = f"[{stage_name}:{opponent_key}]"
            block_stats, block_rewards, block_points = self._train_with_monitor(
                engine, block_games,
                prefix=block_prefix,
                save_interval=500,
                game_offset=game_offset + games_played,
                plot_interval=self.plot_interval,
                progress_callback=progress_callback,
            )

            for point in block_points:
                point["stage"] = stage_name
                point["opponent"] = opponent_key
            stage_points.extend(block_points)
            stage_stats["wins"] += block_stats["wins"]
            stage_stats["losses"] += block_stats["losses"]
            stage_stats["draws"] += block_stats["draws"]
            stage_rewards.extend(block_rewards)
            games_played += block_games
            agent.save(current_model_path)
            if checkpoint_callback:
                checkpoint_callback(
                    f"{stage_name}:{opponent_key}:checkpoint",
                    game_offset + games_played,
                )

        return stage_stats, stage_rewards, stage_points, games_played

    @staticmethod
    def _get_greedy_target(progress_ratio: float) -> float:
        """课程不同阶段对Greedy胜率的最低期望。"""
        if progress_ratio < 0.35:
            return 0.0
        if progress_ratio < 0.60:
            return 0.05
        if progress_ratio < 0.85:
            return 0.10
        return 0.20

    @staticmethod
    def _update_best_vs_greedy_checkpoint(agent: BaseAgent,
                                          eval_snapshot: Dict,
                                          current_best: Dict,
                                          save_path: str) -> Dict:
        greedy_win_rate = eval_snapshot["vs_greedy_win_rate"]
        random_win_rate = eval_snapshot["vs_random_win_rate"]
        is_better = (
            greedy_win_rate > current_best["win_rate"] or
            (
                np.isclose(greedy_win_rate, current_best["win_rate"]) and
                random_win_rate > current_best["vs_random_win_rate"]
            )
        )
        if is_better:
            agent.save(save_path)
            updated = {
                "win_rate": greedy_win_rate,
                "vs_random_win_rate": random_win_rate,
                "game": eval_snapshot["game"],
                "label": eval_snapshot["label"],
                "model_path": save_path,
            }
            save_json(save_path.replace(".pth", ".json"), updated)
            print(
                f"[ModelSelection] New best vs Greedy at game {updated['game']}: "
                f"vs_greedy={updated['win_rate']:.2%}, vs_random={updated['vs_random_win_rate']:.2%} "
                f"({updated['label']})"
            )
            return updated
        return current_best

    def _evaluate_checkpoint_and_update_best(self,
                                             agent: BaseAgent,
                                             games_completed: int,
                                             total_games: int,
                                             label: str,
                                             best_vs_greedy_info: Dict):
        evaluator = Evaluator(self.env)
        checkpoint_eval = {
            "game": games_completed,
            "vs_random_win_rate": evaluator.evaluate(
                agent, "random", num_games=TrainConfig.GREEDY_MODEL_SELECTION_EVAL_GAMES
            )["win_rate"],
            "vs_greedy_win_rate": evaluator.evaluate(
                agent, "greedy", num_games=TrainConfig.GREEDY_MODEL_SELECTION_EVAL_GAMES
            )["win_rate"],
            "progress_ratio": games_completed / total_games,
            "label": label,
        }
        updated = self._update_best_vs_greedy_checkpoint(
            agent, checkpoint_eval, best_vs_greedy_info, best_vs_greedy_info["model_path"]
        )
        best_vs_greedy_info.update(updated)

    @staticmethod
    def _should_early_stop_ppo(agent_type: str,
                               stage_name: str,
                               stage_eval: Dict,
                               best_vs_greedy_info: Dict) -> bool:
        if agent_type != "ppo":
            return False
        if stage_name not in {"self_play_growth", "self_play_hardening"}:
            return False
        if best_vs_greedy_info["win_rate"] < TrainConfig.PPO_GREEDY_EARLY_STOP_MIN_BEST_WIN_RATE:
            return False
        return (
            stage_eval["vs_greedy_win_rate"] <=
            best_vs_greedy_info["win_rate"] - TrainConfig.PPO_GREEDY_EARLY_STOP_DROP_TOLERANCE
        )

    def _run_greedy_hardening(self, agent: BaseAgent,
                              agent_type: str,
                              agent_kwargs: Dict,
                              total_games: int,
                              games_completed: int,
                              current_model_path: str,
                              early_self_model: Optional[str],
                              training_points: List[Dict],
                              eval_points: List[Dict],
                              total_stats: Dict,
                              greedy_hardening_games_used: int,
                              greedy_hardening_budget: int,
                              baseline_random_win_rate: float,
                              current_greedy_win_rate: float,
                              target_greedy_win_rate: float,
                              best_vs_greedy_info: Dict,
                              best_vs_greedy_model_path: str) -> Dict:
        """当对Greedy胜率过低时，插入额外强化训练块。"""
        round_index = 0
        while (
            current_greedy_win_rate < target_greedy_win_rate
            and games_completed < total_games
            and greedy_hardening_games_used < greedy_hardening_budget
            and round_index < TrainConfig.GREEDY_HARDENING_MAX_ROUNDS
        ):
            round_index += 1
            remaining_total_games = total_games - games_completed
            remaining_hardening_budget = greedy_hardening_budget - greedy_hardening_games_used
            hardening_games = min(
                TrainConfig.GREEDY_HARDENING_BLOCK_GAMES,
                remaining_total_games,
                remaining_hardening_budget,
            )
            if hardening_games <= 0:
                break

            stage_name = f"greedy_hardening_r{round_index}"
            hardening_mix = [("greedy", 0.45), ("random", 0.25), ("self_latest", 0.20), ("self_early", 0.10)]
            print(f"\n[GreedyHardening] Round {round_index} | Games: {hardening_games}")
            rollback_path = os.path.join(self.run_dir, f"{agent_type}_pre_{stage_name}.pth")
            agent.save(rollback_path)

            def on_hardening_progress(stage_history: List[Dict], stage_stats_snapshot: Dict, stage_losses: List[float]):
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
                    "training_stats": partial_total_stats,
                    "training_points": training_points + decorated_points,
                    "eval_points": list(eval_points),
                    "use_improved_reward": self.use_improved_reward,
                }
                self._save_curriculum_artifacts(agent_type, partial_result)

            hardening_stats, hardening_rewards, hardening_points, hardening_played = self._run_mixed_training_blocks(
                agent=agent,
                agent_type=agent_type,
                agent_kwargs=agent_kwargs,
                opponent_mix=hardening_mix,
                num_games=hardening_games,
                game_offset=games_completed,
                stage_name=stage_name,
                current_model_path=current_model_path,
                early_self_model=early_self_model,
                block_size=25,
                progress_callback=on_hardening_progress,
                checkpoint_callback=lambda checkpoint_label, checkpoint_games_completed: self._evaluate_checkpoint_and_update_best(
                    agent=agent,
                    games_completed=checkpoint_games_completed,
                    total_games=total_games,
                    label=checkpoint_label,
                    best_vs_greedy_info=best_vs_greedy_info,
                ),
            )
            training_points.extend(hardening_points)
            self._accumulate_stats(total_stats, hardening_stats, hardening_rewards)
            games_completed += hardening_played
            greedy_hardening_games_used += hardening_played

            hardening_eval = self._evaluate_and_report(
                agent, games_completed, total_games, label=stage_name
            )
            eval_points.append(hardening_eval)

            random_drop_too_large = (
                hardening_eval["vs_random_win_rate"] <
                baseline_random_win_rate - TrainConfig.GREEDY_HARDENING_RANDOM_DROP_TOLERANCE
            )
            greedy_not_improved = hardening_eval["vs_greedy_win_rate"] <= current_greedy_win_rate
            if random_drop_too_large and greedy_not_improved:
                print(
                    f"[GreedyHardening] Rolling back round {round_index}: "
                    f"vs_random {hardening_eval['vs_random_win_rate']:.2%} fell below "
                    f"{baseline_random_win_rate - TrainConfig.GREEDY_HARDENING_RANDOM_DROP_TOLERANCE:.2%} "
                    f"and vs_greedy did not improve."
                )
                agent.load(rollback_path)
                agent.set_training(True)
                agent.save(current_model_path)
                break

            baseline_random_win_rate = max(
                baseline_random_win_rate * 0.7 + hardening_eval["vs_random_win_rate"] * 0.3,
                hardening_eval["vs_random_win_rate"],
            )
            current_greedy_win_rate = hardening_eval["vs_greedy_win_rate"]
            best_vs_greedy_info = self._update_best_vs_greedy_checkpoint(
                agent, hardening_eval, best_vs_greedy_info, best_vs_greedy_model_path
            )

        return {
            "games_completed": games_completed,
            "greedy_hardening_games_used": greedy_hardening_games_used,
            "best_vs_greedy_info": best_vs_greedy_info,
        }

    @staticmethod
    def _build_stage_blocks(num_games: int,
                            opponent_mix: List[Tuple[str, float]],
                            block_size: int = 100) -> List[Tuple[str, int]]:
        """将阶段切成若干块，并按权重平滑分配对手。"""
        if num_games <= 0:
            return []
        if block_size <= 0:
            raise ValueError("block_size must be positive")

        total_weight = sum(weight for _, weight in opponent_mix)
        if total_weight <= 0:
            raise ValueError("opponent_mix must contain positive weights")

        normalized_mix = [(name, weight / total_weight) for name, weight in opponent_mix if weight > 0]
        if not normalized_mix:
            return []

        full_blocks = num_games // block_size
        remainder = num_games % block_size
        num_blocks = full_blocks + (1 if remainder else 0)

        block_counts = {name: 0 for name, _ in normalized_mix}

        # 若块数足够，先保证每个对手至少出现一次，避免课程训练退化为单一对手。
        seed_opponents = []
        if num_blocks >= len(normalized_mix):
            seed_opponents = [name for name, _ in normalized_mix]
            for opponent_name in seed_opponents:
                block_counts[opponent_name] += 1

        remaining_blocks = num_blocks - len(seed_opponents)
        if remaining_blocks > 0:
            quotas = {name: remaining_blocks * weight for name, weight in normalized_mix}
            for name in quotas:
                allocation = int(quotas[name])
                block_counts[name] += allocation
                quotas[name] -= allocation

            assigned_blocks = sum(block_counts.values())
            extra_blocks = num_blocks - assigned_blocks
            if extra_blocks > 0:
                for name, _ in sorted(normalized_mix, key=lambda item: quotas[item[0]], reverse=True):
                    if extra_blocks == 0:
                        break
                    block_counts[name] += 1
                    extra_blocks -= 1

        blocks: List[Tuple[str, int]] = []
        emitted = {name: 0 for name in block_counts}
        for block_index in range(num_blocks):
            block_games = block_size if block_index < full_blocks else remainder
            if block_games == 0:
                block_games = block_size
            opponent_name = max(
                normalized_mix,
                key=lambda item: (
                    block_counts[item[0]] - emitted[item[0]],
                    item[1] * (block_index + 1) - emitted[item[0]],
                ),
            )[0]
            emitted[opponent_name] += 1
            blocks.append((opponent_name, block_games))

        return blocks

    def _build_curriculum_opponent(self, agent_type: str,
                                   opponent_key: str,
                                   agent_kwargs: Dict,
                                   early_self_model: Optional[str],
                                   current_model_path: str) -> BaseAgent:
        """按课程阶段动态创建对手。"""
        if opponent_key == "random":
            return RandomAgent()
        if opponent_key == "greedy":
            return GreedyAgent()
        if opponent_key == "self_early":
            if not early_self_model or not os.path.exists(early_self_model):
                return GreedyAgent()
            opponent = self.create_agent(agent_type, **agent_kwargs)
            opponent.load(early_self_model)
            opponent.set_training(False)
            return opponent
        if opponent_key == "self_latest":
            if not os.path.exists(current_model_path):
                return GreedyAgent()
            opponent = self.create_agent(agent_type, **agent_kwargs)
            opponent.load(current_model_path)
            opponent.set_training(False)
            return opponent
        raise ValueError(f"Unknown curriculum opponent: {opponent_key}")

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
        report_interval = min(100, num_games)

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
            if game % report_interval == 0:
                win_rate = stats["wins"] / game
                avg_loss = np.mean(losses[-report_interval:]) if losses else 0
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

        if num_games % report_interval != 0:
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
                             total_games: int,
                             label: str = "stage"):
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
            "label": label,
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
