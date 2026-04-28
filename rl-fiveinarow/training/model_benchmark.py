"""
已训练模型基准评估工具。
"""
import glob
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Type

from agents.base_agent import BaseAgent
from agents.dqn_agent import DQNAgent
from agents.dueling_dqn_agent import DuelingDQNAgent
from agents.greedy_agent import GreedyAgent
from agents.policy_gradient_agent import PolicyGradientAgent
from agents.ppo_agent import PPOAgent
from agents.random_agent import RandomAgent
from env.fiveinarow_env import FiveInARowEnv
from env.improved_reward_env import ImprovedRewardEnv
from training.evaluator import Evaluator


@dataclass(frozen=True)
class AgentSpec:
    agent_type: str
    agent_class: Type[BaseAgent]
    checkpoint_patterns: Tuple[str, ...]


class TrainedAgentBenchmark:
    """自动发现并评估仓库中的已训练模型。"""

    AGENT_SPECS: Tuple[AgentSpec, ...] = (
        AgentSpec("dqn", DQNAgent, ("models/*/dqn_final.pth", "models/*/dqn_game*.pth")),
        AgentSpec("pg", PolicyGradientAgent, ("models/*/pg_final.pth", "models/*/pg_game*.pth")),
        AgentSpec("ppo", PPOAgent, ("models_ppo/*/ppo_final.pth", "models/*/ppo_final.pth")),
        AgentSpec("dueling_dqn", DuelingDQNAgent, ("models_dqn/*/dueling_dqn_final.pth",)),
    )

    def __init__(self, project_dir: str,
                 use_improved_reward: bool = False,
                 baseline_games: int = 30,
                 head_to_head_games: int = 20):
        self.project_dir = project_dir
        self.use_improved_reward = use_improved_reward
        self.baseline_games = baseline_games
        self.head_to_head_games = head_to_head_games
        self.env = self._build_env()
        self.evaluator = Evaluator(self.env)

    def _build_env(self):
        if self.use_improved_reward:
            return ImprovedRewardEnv()
        return FiveInARowEnv()

    @staticmethod
    def _checkpoint_rank(path: str) -> Tuple[int, int, float]:
        filename = os.path.basename(path)
        if "_final.pth" in filename:
            return 3, 0, os.path.getmtime(path)
        match = re.search(r"_game(\d+)\.pth$", filename)
        if match:
            return 2, int(match.group(1)), os.path.getmtime(path)
        if "_current.pth" in filename:
            return 1, 0, os.path.getmtime(path)
        return 0, 0, os.path.getmtime(path)

    def discover_models(self) -> Dict[str, str]:
        discovered = {}
        for spec in self.AGENT_SPECS:
            candidates: List[str] = []
            for pattern in spec.checkpoint_patterns:
                candidates.extend(glob.glob(os.path.join(self.project_dir, pattern)))
            if not candidates:
                continue
            discovered[spec.agent_type] = max(candidates, key=self._candidate_score)
        return discovered

    def _candidate_score(self, path: str) -> Tuple[float, float, float, int, int, float]:
        summary = self._load_summary_for_checkpoint(path)
        final_eval = summary.get("final_eval", {})
        eval_stats = summary.get("eval", {})
        random_wr = (
            final_eval.get("random", {}).get("win_rate")
            or eval_stats.get("random", {}).get("win_rate")
            or summary.get("win_rate")
            or 0.0
        )
        greedy_wr = (
            final_eval.get("greedy", {}).get("win_rate")
            or eval_stats.get("greedy", {}).get("win_rate")
            or 0.0
        )
        training_wr = summary.get("win_rate") or 0.0
        training_games = summary.get("total_games") or summary.get("num_games") or 0
        rank = self._checkpoint_rank(path)
        return greedy_wr, random_wr, training_wr, training_games, rank[0], rank[1]

    @staticmethod
    def _load_summary_for_checkpoint(path: str) -> Dict:
        run_dir = os.path.dirname(path)
        summary_candidates = sorted(glob.glob(os.path.join(run_dir, "*summary.json")))
        for summary_path in summary_candidates:
            try:
                with open(summary_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data
            except (OSError, json.JSONDecodeError):
                continue
        return {}

    def _load_agent(self, agent_type: str, path: str) -> BaseAgent:
        spec = next(spec for spec in self.AGENT_SPECS if spec.agent_type == agent_type)
        agent = spec.agent_class()
        agent.load(path)
        agent.set_training(False)
        return agent

    @staticmethod
    def _compact_stats(stats: Dict) -> Dict:
        return {
            "wins": stats["wins"],
            "losses": stats["losses"],
            "draws": stats["draws"],
            "win_rate": stats["win_rate"],
            "avg_moves": stats["avg_moves"],
        }

    def run(self, model_paths: Optional[Dict[str, str]] = None) -> Dict:
        model_paths = model_paths or self.discover_models()
        loaded_agents = {
            agent_type: self._load_agent(agent_type, path)
            for agent_type, path in model_paths.items()
        }

        baselines = {
            "random": RandomAgent(),
            "greedy": GreedyAgent(),
        }

        results = {
            "selected_models": model_paths,
            "baseline_games": self.baseline_games,
            "head_to_head_games": self.head_to_head_games,
            "reward_env": "improved" if self.use_improved_reward else "basic",
            "vs_baselines": {},
            "head_to_head": {},
            "summary": {},
        }

        for agent_name, agent in loaded_agents.items():
            results["vs_baselines"][agent_name] = {}
            for baseline_name, baseline in baselines.items():
                stats = self.evaluator.evaluate_against_agent(agent, baseline, self.baseline_games)
                results["vs_baselines"][agent_name][baseline_name] = self._compact_stats(stats)

        names = list(loaded_agents.keys())
        h2h_scores = {name: [] for name in names}
        for i, name1 in enumerate(names):
            for name2 in names[i + 1:]:
                stats = self.evaluator.evaluate_against_agent(
                    loaded_agents[name1], loaded_agents[name2], self.head_to_head_games
                )
                results["head_to_head"][f"{name1}_vs_{name2}"] = self._compact_stats(stats)
                h2h_scores[name1].append(stats["win_rate"])
                h2h_scores[name2].append(1.0 - stats["win_rate"] - stats["draw_rate"])

        for name in names:
            random_wr = results["vs_baselines"][name]["random"]["win_rate"]
            greedy_wr = results["vs_baselines"][name]["greedy"]["win_rate"]
            avg_h2h_wr = sum(h2h_scores[name]) / len(h2h_scores[name]) if h2h_scores[name] else 0.0
            results["summary"][name] = {
                "vs_random_win_rate": random_wr,
                "vs_greedy_win_rate": greedy_wr,
                "head_to_head_avg_win_rate": avg_h2h_wr,
            }

        return results

    @staticmethod
    def rank_agents(results: Dict) -> List[Tuple[str, Dict]]:
        return sorted(
            results.get("summary", {}).items(),
            key=lambda item: (
                item[1]["head_to_head_avg_win_rate"],
                item[1]["vs_random_win_rate"],
                item[1]["vs_greedy_win_rate"],
            ),
            reverse=True,
        )

    def save(self, results: Dict, output_path: str):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
