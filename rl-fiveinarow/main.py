"""
统一入口脚本
"""
import argparse
import json
import os

from config import BOARD_SIZE, MODEL_DIR
from env.fiveinarow_env import FiveInARowEnv
from env.improved_reward_env import ImprovedRewardEnv
from agents import (
    DQNAgent,
    PolicyGradientAgent,
    A2CAgent,
    DuelingDQNAgent,
    PPOAgent,
    ImprovedPolicyGradientAgent,
    ImprovedA2CAgent,
    RandomAgent,
    GreedyAgent,
)
from training import Trainer, ImprovedTrainer, Evaluator, TrainedAgentBenchmark, TacticalSuite
from api import AIPlayer


ORIGINAL_AGENTS = {"dqn", "pg", "a2c"}
IMPROVED_AGENTS = {"dueling_dqn", "ppo", "improved_pg", "improved_a2c"}
ALL_AGENTS = ORIGINAL_AGENTS | IMPROVED_AGENTS | {"random", "greedy"}


def build_env(use_improved_reward: bool):
    if use_improved_reward:
        return ImprovedRewardEnv(BOARD_SIZE, use_intermediate_reward=True)
    return FiveInARowEnv(BOARD_SIZE)


def build_agent(agent_type: str):
    builders = {
        "dqn": DQNAgent,
        "pg": PolicyGradientAgent,
        "a2c": A2CAgent,
        "dueling_dqn": DuelingDQNAgent,
        "ppo": PPOAgent,
        "improved_pg": ImprovedPolicyGradientAgent,
        "improved_a2c": ImprovedA2CAgent,
        "random": RandomAgent,
        "greedy": GreedyAgent,
    }
    return builders[agent_type]()


def normalize_improved_agent_type(agent_type: str) -> str:
    mapping = {
        "dueling_dqn": "dueling_dqn",
        "ppo": "ppo",
        "improved_pg": "improved_pg",
        "improved_a2c": "improved_a2c",
    }
    return mapping[agent_type]


def train_original_agent(args, agent_type: str, use_improved_reward: bool):
    trainer = Trainer(
        save_dir=args.save_dir,
        use_improved_reward=use_improved_reward,
        plot_interval=args.plot_interval,
    )
    if args.mode == "iterative":
        return trainer.train_iterative_self_play(
            agent_type=agent_type,
            num_iterations=args.iterations,
            games_per_iteration=max(1, args.num_games // max(1, args.iterations)),
        )
    return trainer.train_single_agent(
        agent_type=agent_type,
        num_games=args.num_games,
        opponent_type=args.opponent,
    )


def train_improved_agent(args, agent_type: str, use_improved_reward: bool):
    trainer = ImprovedTrainer(
        save_dir=args.save_dir,
        use_improved_reward=use_improved_reward,
        plot_interval=args.plot_interval,
    )
    normalized_type = normalize_improved_agent_type(agent_type)
    if args.mode == "iterative":
        return trainer.iterative_self_play(
            agent_type=normalized_type,
            num_iterations=args.iterations,
            games_per_iteration=args.games_per_iteration,
            eval_games=args.eval_games,
        )
    return trainer.curriculum_learning(
        agent_type=normalized_type,
        total_games=args.num_games,
    )


def train(args):
    use_improved_reward = args.reward == "improved"

    if args.agent == "all":
        for agent_type in ["dqn", "pg", "a2c", "dueling_dqn", "ppo", "improved_pg", "improved_a2c"]:
            print(f"\n{'#' * 60}")
            print(f"# Training {agent_type}")
            print(f"{'#' * 60}")
            if agent_type in ORIGINAL_AGENTS:
                train_original_agent(args, agent_type, use_improved_reward)
            else:
                train_improved_agent(args, agent_type, use_improved_reward)
        return

    if args.agent in ORIGINAL_AGENTS:
        train_original_agent(args, args.agent, use_improved_reward)
        return

    train_improved_agent(args, args.agent, use_improved_reward)


def evaluate(args):
    env = build_env(args.reward == "improved")
    evaluator = Evaluator(env)
    agent = build_agent(args.agent_type)

    if args.model_path:
        agent.load(args.model_path)
        agent.set_training(False)

    print(f"\nEvaluating {args.agent_type} against {args.opponent}...")
    stats = evaluator.evaluate(agent, args.opponent, args.num_games)

    print(f"\nResults ({args.num_games} games):")
    print(f"  Wins:   {stats['wins']} ({stats['win_rate']:.1%})")
    print(f"  Losses: {stats['losses']} ({stats['loss_rate']:.1%})")
    print(f"  Draws:  {stats['draws']} ({stats['draw_rate']:.1%})")
    print(f"  Avg moves: {stats['avg_moves']:.1f}")

    if args.detailed:
        detailed = evaluator.detailed_analysis(agent, args.opponent, args.num_games)
        print("\nDetailed Analysis:")
        print(f"  Avg moves to win: {detailed['avg_moves_to_win']:.1f}")
        print(f"  Avg moves to lose: {detailed['avg_moves_to_lose']:.1f}")
        print(f"  Early wins (≤30 moves): {detailed['early_wins']}")
        print(f"  Wins as black: {detailed['wins_as_black']}")
        print(f"  Wins as white: {detailed['wins_as_white']}")

        if args.opponent == "greedy":
            report = evaluator.matchup_report(agent, args.opponent, args.num_games)
            print("\nGreedy Matchup Report:")
            print(f"  Avg moves to lose as black: {report['avg_moves_to_lose_as_black']:.1f}")
            print(f"  Avg moves to lose as white: {report['avg_moves_to_lose_as_white']:.1f}")
            print(f"  Early loss rate (≤30 moves): {report['early_loss_rate']:.1%}")
            print(f"  Fast loss rate (≤15 moves): {report['fast_loss_rate']:.1%}")
            print(f"  Games with immediate threat: {report['games_with_immediate_threat_rate']:.1%}")
            print(f"  Losses after immediate threat: {report['losses_after_immediate_threat_rate']:.1%}")
            print(f"  Avg max immediate wins when losing: {report['avg_max_immediate_wins_when_losing']:.2f}")


def play_online(args):
    agent = build_agent(args.agent_type)

    if args.model_path and hasattr(agent, "load"):
        agent.load(args.model_path)

    ai_player = AIPlayer(
        agent,
        username=args.username,
        server_url=args.server,
        ws_url=args.ws_url,
    )

    if not ai_player.connect():
        print("Failed to connect to server!")
        return

    try:
        if args.mode == "create":
            ai_player.create_and_wait(args.room_name)
        elif args.mode == "join":
            ai_player.find_and_join()
        else:
            ai_player.play_continuous()

        print(f"\nFinal Stats: {ai_player.get_stats()}")
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    finally:
        ai_player.disconnect()


def compare(args):
    env = build_env(args.reward == "improved")
    evaluator = Evaluator(env)

    agents = {
        "random": RandomAgent(),
        "greedy": GreedyAgent(),
    }

    for agent_type in ["dqn", "pg", "a2c", "dueling_dqn", "ppo", "improved_pg", "improved_a2c"]:
        candidates = [
            os.path.join(args.model_dir, f"{agent_type}_final.pth"),
            os.path.join(args.model_dir, f"{agent_type}_best.pth"),
            os.path.join(args.model_dir, f"{agent_type}_current.pth"),
        ]
        for model_path in candidates:
            if os.path.exists(model_path):
                agent = build_agent(agent_type)
                agent.load(model_path)
                agent.set_training(False)
                agents[agent_type] = agent
                break

    results = evaluator.compare_multiple(agents, args.num_games)

    print("\n" + "=" * 60)
    print("Agent Comparison Results")
    print("=" * 60)
    for name1, opponents in results.items():
        for name2, stats in opponents.items():
            print(f"{name1} vs {name2}: {stats['win_rate']:.1%} win rate")


def benchmark(args):
    benchmarker = TrainedAgentBenchmark(
        project_dir=os.path.dirname(os.path.abspath(__file__)),
        use_improved_reward=(args.reward == "improved"),
        baseline_games=args.baseline_games,
        head_to_head_games=args.head_to_head_games,
    )
    results = benchmarker.run()
    ranking = benchmarker.rank_agents(results)

    if args.output:
        benchmarker.save(results, args.output)

    print("\n" + "=" * 60)
    print("Trained Agent Benchmark")
    print("=" * 60)
    for rank, (name, summary) in enumerate(ranking, start=1):
        print(
            f"{rank}. {name}: "
            f"H2H Avg={summary['head_to_head_avg_win_rate']:.1%}, "
            f"vs Random={summary['vs_random_win_rate']:.1%}, "
            f"vs Greedy={summary['vs_greedy_win_rate']:.1%}"
        )

    print("\nSelected models:")
    for agent_type, model_path in results["selected_models"].items():
        print(f"  {agent_type}: {model_path}")

    if not args.output:
        print("\nRaw JSON:")
        print(json.dumps(results, indent=2, ensure_ascii=False))


def tactics(args):
    agent = build_agent(args.agent_type)
    if args.model_path:
        agent.load(args.model_path)
        agent.set_training(False)

    suite = TacticalSuite(board_size=BOARD_SIZE, seed=args.seed)
    puzzle_types = ["win_in_one", "block_loss"]
    puzzles = suite.generate_puzzles(num_puzzles=args.num_puzzles, puzzle_types=puzzle_types)
    report = suite.evaluate_agent(agent, puzzles)
    report["generated_puzzles"] = len(puzzles)
    report["requested_puzzles"] = args.num_puzzles
    report["agent_type"] = args.agent_type
    report["model_path"] = args.model_path

    if args.output:
        suite.save_report(report, args.output)

    print("\n" + "=" * 60)
    print("Tactical Suite Report")
    print("=" * 60)
    print(f"Generated: {report['generated_puzzles']}/{report['requested_puzzles']}")
    print(f"Overall: {report['correct']}/{report['total']} ({report['accuracy']:.1%})")
    for puzzle_type, stats in report["by_type"].items():
        print(f"{puzzle_type}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.1%})")

    incorrect = [item for item in report["details"] if not item["correct"]][:5]
    if incorrect:
        print("\nSample misses:")
        for item in incorrect:
            print(
                f"  {item['puzzle_type']} | move={item['source_moves']} | "
                f"picked={item['action']} | solutions={item['solutions']}"
            )


def main():
    parser = argparse.ArgumentParser(description="Five In A Row RL Toolkit")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    train_parser = subparsers.add_parser("train", help="Train agents")
    train_parser.add_argument(
        "--agent",
        type=str,
        default="dqn",
        choices=["dqn", "pg", "a2c", "dueling_dqn", "ppo", "improved_pg", "improved_a2c", "all"],
        help="Agent type to train",
    )
    train_parser.add_argument(
        "--opponent",
        type=str,
        default="random",
        choices=["random", "greedy"],
        help="Opponent type for original algorithms",
    )
    train_parser.add_argument(
        "--mode",
        type=str,
        default="normal",
        choices=["normal", "curriculum", "iterative"],
        help="Training mode",
    )
    train_parser.add_argument("--num-games", type=int, default=10000, help="Training games")
    train_parser.add_argument("--iterations", type=int, default=10, help="Iterative training iterations")
    train_parser.add_argument("--games-per-iteration", type=int, default=2000, help="Games per iteration")
    train_parser.add_argument("--eval-games", type=int, default=200, help="Evaluation games per iteration")
    train_parser.add_argument("--save-dir", type=str, default=MODEL_DIR, help="Model save directory")
    train_parser.add_argument("--plot-interval", type=int, default=1000, help="Refresh png/json every N games")
    train_parser.add_argument(
        "--reward",
        type=str,
        default="improved",
        choices=["basic", "improved"],
        help="Reward function variant",
    )

    eval_parser = subparsers.add_parser("eval", help="Evaluate agents")
    eval_parser.add_argument("--agent-type", type=str, default="dqn", choices=sorted(ALL_AGENTS))
    eval_parser.add_argument("--model-path", type=str, default=None, help="Path to model file")
    eval_parser.add_argument("--opponent", type=str, default="random", choices=["random", "greedy"])
    eval_parser.add_argument("--num-games", type=int, default=100)
    eval_parser.add_argument("--detailed", action="store_true", help="Show detailed analysis")
    eval_parser.add_argument(
        "--reward",
        type=str,
        default="basic",
        choices=["basic", "improved"],
        help="Environment reward variant used for evaluation",
    )

    online_parser = subparsers.add_parser("play", help="Play online")
    online_parser.add_argument("--agent-type", type=str, default="dqn", choices=sorted(ALL_AGENTS))
    online_parser.add_argument("--model-path", type=str, default=None)
    online_parser.add_argument("--username", type=str, default="AI")
    online_parser.add_argument("--server", type=str, default="http://localhost:8080")
    online_parser.add_argument("--ws-url", type=str, default="ws://localhost:8080/ws/game")
    online_parser.add_argument("--mode", type=str, default="create", choices=["create", "join", "continuous"])
    online_parser.add_argument("--room-name", type=str, default="AI Room")

    compare_parser = subparsers.add_parser("compare", help="Compare agents")
    compare_parser.add_argument("--model-dir", type=str, default=MODEL_DIR)
    compare_parser.add_argument("--num-games", type=int, default=50)
    compare_parser.add_argument(
        "--reward",
        type=str,
        default="basic",
        choices=["basic", "improved"],
        help="Environment reward variant used for comparison",
    )

    benchmark_parser = subparsers.add_parser("benchmark", help="Benchmark trained checkpoints in the repo")
    benchmark_parser.add_argument("--baseline-games", type=int, default=30)
    benchmark_parser.add_argument("--head-to-head-games", type=int, default=20)
    benchmark_parser.add_argument(
        "--reward",
        type=str,
        default="basic",
        choices=["basic", "improved"],
        help="Environment reward variant used for benchmarking",
    )
    benchmark_parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_compare", "trained_agent_benchmark.json"),
        help="Optional JSON output path",
    )

    tactics_parser = subparsers.add_parser("tactics", help="Run tactical puzzle evaluation")
    tactics_parser.add_argument("--agent-type", type=str, default="ppo", choices=sorted(ALL_AGENTS))
    tactics_parser.add_argument("--model-path", type=str, default=None, help="Path to model file")
    tactics_parser.add_argument("--num-puzzles", type=int, default=40, help="Requested number of tactical puzzles")
    tactics_parser.add_argument("--seed", type=int, default=0, help="Random seed for puzzle generation")
    tactics_parser.add_argument("--output", type=str, default=None, help="Optional JSON report output path")

    args = parser.parse_args()

    if args.command == "train":
        train(args)
    elif args.command == "eval":
        evaluate(args)
    elif args.command == "play":
        play_online(args)
    elif args.command == "compare":
        compare(args)
    elif args.command == "benchmark":
        benchmark(args)
    elif args.command == "tactics":
        tactics(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
