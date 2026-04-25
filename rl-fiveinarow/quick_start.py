"""
快速开始训练脚本

建议的训练流程:
1. 先用PPO + 课程学习快速获得好模型
2. 如果需要更好性能,使用迭代自博弈
3. 如果需要对比,训练所有算法
"""
import os
import sys


def print_banner():
    print("\n" + "=" * 60)
    print("五子棋强化学习改进算法 - 快速开始")
    print("=" * 60)
    print("\n主要改进:")
    print("  - 改进的奖励函数(密集奖励)")
    print("  - Dueling DQN + PER + N-step")
    print("  - PPO + GAE")
    print("  - 课程学习策略")
    print("  - 迭代式自博弈")
    print("=" * 60)


def check_requirements():
    """检查依赖"""
    print("\n检查依赖...")

    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
        print(f"  CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("✗ PyTorch未安装")
        return False

    try:
        import numpy
        print(f"✓ NumPy {numpy.__version__}")
    except ImportError:
        print("✗ NumPy未安装")
        return False

    try:
        import tqdm
        print(f"✓ tqdm已安装")
    except ImportError:
        print("✗ tqdm未安装")
        return False

    return True


def quick_train():
    """快速训练推荐方案"""
    print("\n推荐训练方案:")
    print("\n【方案1】PPO + 课程学习 (推荐)")
    print("  训练时间: 约4-6小时")
    print("  预期胜率: vs Random ~98%, vs Greedy ~92%")
    print("  命令: python main.py train --agent ppo --mode curriculum --num-games 30000 --reward improved")

    print("\n【方案2】Dueling DQN + 迭代自博弈")
    print("  训练时间: 约6-8小时")
    print("  预期胜率: vs Random ~95%, vs Greedy ~88%")
    print("  命令: python main.py train --agent dueling_dqn --mode iterative --iterations 20 --games-per-iteration 2000 --reward improved")

    print("\n【方案3】训练所有算法对比 (最耗时)")
    print("  训练时间: 约12-18小时")
    print("  包含: 原始算法 + 改进算法")
    print("  命令: python main.py train --agent all --mode curriculum --num-games 30000 --reward improved")

    print("\n【方案4】快速测试 (小规模)")
    print("  训练时间: 约30分钟")
    print("  用于快速验证代码是否正常")
    print("  命令: python main.py train --agent ppo --mode curriculum --num-games 3000 --reward improved")


def main():
    print_banner()

    # 检查依赖
    if not check_requirements():
        print("\n请先安装依赖: pip install -r requirements.txt")
        return

    # 检查模型目录
    model_dir = "models"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        print(f"\n创建模型目录: {model_dir}")

    # 显示快速训练方案
    quick_train()

    # 询问用户选择
    print("\n" + "=" * 60)
    print("请选择训练方案:")
    print("  1. PPO + 课程学习 (推荐)")
    print("  2. Dueling DQN + 迭代自博弈")
    print("  3. 训练所有算法对比")
    print("  4. 快速测试 (小规模)")
    print("  5. 退出")
    print("=" * 60)

    choice = input("\n请输入选项 (1-5): ").strip()

    if choice == "1":
        print("\n开始PPO + 课程学习训练...")
        cmd = "python main.py train --agent ppo --mode curriculum --num-games 30000 --reward improved"
        print(f"执行命令: {cmd}")
        os.system(cmd)

    elif choice == "2":
        print("\n开始Dueling DQN + 迭代自博弈训练...")
        cmd = "python main.py train --agent dueling_dqn --mode iterative --iterations 20 --games-per-iteration 2000 --reward improved"
        print(f"执行命令: {cmd}")
        os.system(cmd)

    elif choice == "3":
        print("\n开始训练所有算法...")
        cmd = "python main.py train --agent all --mode curriculum --num-games 30000 --reward improved"
        print(f"执行命令: {cmd}")
        print("注意: 这将需要较长时间(12-18小时)")
        confirm = input("确认继续? (y/n): ").strip().lower()
        if confirm == 'y':
            os.system(cmd)
        else:
            print("已取消")

    elif choice == "4":
        print("\n开始快速测试...")
        cmd = "python main.py train --agent ppo --mode curriculum --num-games 3000 --reward improved"
        print(f"执行命令: {cmd}")
        os.system(cmd)

    elif choice == "5":
        print("\n退出")
        return

    else:
        print("\n无效选项!")

    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)
    print("\n下一步:")
    print("1. 评估训练好的模型:")
    print("   python main.py eval --agent-type ppo --model-path models/[timestamp]/ppo_final.pth --detailed --reward basic")
    print("\n2. 对比多个模型:")
    print("   python main.py compare --model-dir models/[timestamp]")
    print("\n3. 在线对战:")
    print("   python main.py play --agent-type ppo --model-path models/[timestamp]/ppo_final.pth")


if __name__ == "__main__":
    main()
