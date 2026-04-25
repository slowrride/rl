# 五子棋在线对战 + 强化学习训练项目

本仓库包含两个子项目：

- `FiveInARow`：Spring Boot 在线五子棋前后端，负责大厅、房间、对战、排行榜、AI 对战页面。
- `rl-fiveinarow`：Python 强化学习与推理服务，负责训练智能体、评估模型，并通过 FastAPI 给 Java 后端提供 AI 落子接口。

这两个项目可以独立运行，也可以联动运行。

## 目录结构

```text
rl/
├── FiveInARow/        # Java 后端 + Thymeleaf 前端 + WebSocket
└── rl-fiveinarow/     # Python 训练、评估、推理服务
```

## 整体架构

### `FiveInARow`

- 技术栈：Spring Boot 3.2.5、Thymeleaf、WebSocket、Spring Data JPA、MySQL
- 默认端口：`8080`
- 页面入口：
  - `/`：大厅首页
  - `/game`：普通对战页面
  - `/ai-battle`：AI 对战页面
  - `/leaderboard`：排行榜
- WebSocket：
  - `ws://localhost:8080/ws/game`

### `rl-fiveinarow`

- 技术栈：Python、PyTorch、FastAPI、NumPy、Matplotlib
- 默认端口：`8000`
- 主要能力：
  - 训练原始算法：`DQN`、`PG`、`A2C`
  - 训练改进算法：`Dueling DQN`、`PPO`、`Improved PG`、`Improved A2C`
  - 评估模型
  - 给 Java 后端提供 AI 落子推理服务

### Java 与 Python 如何接入

1. Java 后端在 [application.properties](/Users/wangxinyu/Developer/rl/FiveInARow/src/main/resources/application.properties:16) 里读取：
   - `AI_SERVICE_URL`
   - `AI_SERVICE_ENABLED`
2. Java 的 [AiService.java](/Users/wangxinyu/Developer/rl/FiveInARow/src/main/java/com/wxy/fiveinarow/service/AiService.java:117) 调用 Python：
   - `GET /api/agents`
   - `POST /api/move`
3. Python 的 [ai_server.py](/Users/wangxinyu/Developer/rl/rl-fiveinarow/ai_server.py:241) 接收棋盘状态并返回落子坐标。
4. 如果请求的模型不存在，Python 会自动回退到 `GreedyAgent`，见 [ai_server.py](/Users/wangxinyu/Developer/rl/rl-fiveinarow/ai_server.py:117)。

## 环境要求

### Java 项目

- JDK 17
- Maven 3.9+
- MySQL 8

### Python 项目

- Python 3.10+
- 建议使用虚拟环境 `.venv`

## 快速启动

### 1. 启动 Java 后端

先启动 MySQL：

```bash
cd FiveInARow
docker compose up -d mysql
```

再启动 Spring Boot：

```bash
cd FiveInARow
./mvnw clean package

SPRING_DATASOURCE_URL='jdbc:mysql://localhost:3306/fiveinarow?useSSL=false&serverTimezone=UTC&allowPublicKeyRetrieval=true' \
SPRING_DATASOURCE_USERNAME='fiveinarow' \
SPRING_DATASOURCE_PASSWORD='fiveinarow123' \
AI_SERVICE_ENABLED='false' \
java -jar target/FiveInARow-0.0.1-SNAPSHOT.jar
```

访问：

```text
http://localhost:8080
```

### 2. 启动 Python AI 推理服务

```bash
cd rl-fiveinarow
.venv/bin/python ai_server.py
```

服务地址：

```text
http://localhost:8000
```

### 3. 联动运行

开启 AI 服务后，把 Java 后端的 `AI_SERVICE_ENABLED` 设为 `true`：

```bash
cd FiveInARow

SPRING_DATASOURCE_URL='jdbc:mysql://localhost:3306/fiveinarow?useSSL=false&serverTimezone=UTC&allowPublicKeyRetrieval=true' \
SPRING_DATASOURCE_USERNAME='fiveinarow' \
SPRING_DATASOURCE_PASSWORD='fiveinarow123' \
AI_SERVICE_ENABLED='true' \
AI_SERVICE_URL='http://localhost:8000' \
java -jar target/FiveInARow-0.0.1-SNAPSHOT.jar
```

然后访问：

```text
http://localhost:8080/ai-battle
```

## 先做一次轻量测试

### 语法级检查

```bash
cd rl-fiveinarow
.venv/bin/python -m py_compile main.py training/*.py agents/*.py env/*.py api/*.py
```

### 小规模冒烟训练

原始算法最小训练：

```bash
cd rl-fiveinarow
.venv/bin/python main.py train --agent dqn --mode normal --opponent random --num-games 200 --reward improved --plot-interval 100
```

改进算法最小训练：

```bash
cd rl-fiveinarow
.venv/bin/python main.py train --agent ppo --mode curriculum --num-games 400 --reward improved --plot-interval 100
```

## 如何开始正式训练

训练入口统一使用：

```bash
cd rl-fiveinarow
.venv/bin/python main.py train ...
```

### 正式训练原始算法

#### DQN

```bash
.venv/bin/python main.py train --agent dqn --mode normal --opponent random --num-games 20000 --reward improved --plot-interval 1000
```

#### PG

```bash
.venv/bin/python main.py train --agent pg --mode normal --opponent random --num-games 20000 --reward improved --plot-interval 1000
```

#### A2C

```bash
.venv/bin/python main.py train --agent a2c --mode normal --opponent random --num-games 20000 --reward improved --plot-interval 1000
```

### 正式训练改进算法

#### PPO + 课程学习

```bash
.venv/bin/python main.py train --agent ppo --mode curriculum --num-games 30000 --reward improved --plot-interval 1000
```

#### Dueling DQN + 迭代自博弈

```bash
.venv/bin/python main.py train --agent dueling_dqn --mode iterative --iterations 20 --games-per-iteration 2000 --eval-games 200 --reward improved --plot-interval 1000
```

#### Improved PG

```bash
.venv/bin/python main.py train --agent improved_pg --mode curriculum --num-games 30000 --reward improved --plot-interval 1000
```

#### Improved A2C

```bash
.venv/bin/python main.py train --agent improved_a2c --mode curriculum --num-games 30000 --reward improved --plot-interval 1000
```

### 一次训练全部算法

```bash
.venv/bin/python main.py train --agent all --mode curriculum --num-games 30000 --reward improved --plot-interval 1000
```

## 训练参数说明

训练主命令：

```bash
.venv/bin/python main.py train --agent ... --mode ...
```

常用参数：

- `--agent`
  - 训练哪种智能体
  - 可选：`dqn`、`pg`、`a2c`、`dueling_dqn`、`ppo`、`improved_pg`、`improved_a2c`、`all`
- `--mode`
  - 训练模式
  - `normal`：普通训练，适合原始算法
  - `curriculum`：课程学习，先打弱对手再打强对手
  - `iterative`：迭代自博弈，适合改进算法
- `--opponent`
  - 原始算法训练时的对手
  - 可选：`random`、`greedy`
- `--num-games`
  - 总训练局数
  - `normal` 和 `curriculum` 模式主要使用这个参数
- `--iterations`
  - 迭代自博弈总轮数
- `--games-per-iteration`
  - 每轮迭代训练多少局
- `--eval-games`
  - 每轮迭代结束后评估多少局
- `--reward`
  - 环境奖励版本
  - `basic`：基础稀疏奖励
  - `improved`：改进奖励，包含中间奖励，通常更适合训练
- `--plot-interval`
  - 每隔多少局刷新一次训练曲线的 `png/json`
  - 默认 `1000`
  - 如果你想看得更细，可以设成 `500`
- `--save-dir`
  - 训练产物根目录，默认是 `rl-fiveinarow/models`

## 如何评估模型

### 单模型评估

```bash
cd rl-fiveinarow
.venv/bin/python main.py eval --agent-type ppo --model-path models/20260425_xxxxxx/ppo_final.pth --opponent random --num-games 100 --detailed
```

### 模型对比

```bash
cd rl-fiveinarow
.venv/bin/python main.py compare --model-dir models/20260425_xxxxxx --num-games 50
```

## 生成的模型和曲线怎么看

每次训练都会在 `models/<timestamp>/` 下生成一个时间戳目录，例如：

```text
rl-fiveinarow/models/20260425_084347/
```

里面常见的文件有：

- `ppo_final.pth`：最终模型
- `ppo_current.pth`：当前阶段模型
- `ppo_early.pth`：课程学习早期模型
- `ppo_curriculum_training_curves.png`：训练曲线图
- `ppo_curriculum_eval_curves.png`：评估曲线图
- `ppo_curriculum_summary.json`：训练摘要
- `training_history.json`：本次训练记录

### 如何查看模型文件

查看某次训练目录：

```bash
cd rl-fiveinarow
ls -lah models
ls -lah models/20260425_084347
```

查看有哪些模型：

```bash
find models -name '*.pth' | sort
```

### 如何查看训练曲线

直接打开时间戳目录下的：

- `*_training_curves.png`
- `*_eval_curves.png`
- `*_iterative_curves.png`

如果你想看原始数据，对应还有：

- `*.json`

### Java 后端如何发现模型

Python 推理服务会在 [ai_server.py](/Users/wangxinyu/Developer/rl/rl-fiveinarow/ai_server.py:137) 里自动扫描：

```text
rl-fiveinarow/models/**/*.pth
```

并按修改时间选择最新模型。  
也就是说，正常训练后不需要你手工拷贝模型，只要 AI 服务读得到 `models/` 目录即可。

## 常见问题

### 1. 没有模型时 AI 对战为什么还能下棋

因为 Python 服务会自动回退到 `GreedyAgent`。

### 2. `--plot-interval 500` 会不会太频繁

通常不会太夸张。  
真正重的是评估，不是写 `png/json`。默认推荐：

- 长时间正式训练：`1000`
- 想观察更细的训练变化：`500`

### 3. 为什么训练目录里会同时出现多个 `.pth`

因为课程学习和迭代自博弈会保存不同阶段的模型，例如：

- `*_early.pth`
- `*_current.pth`
- `*_best.pth`
- `*_final.pth`

其中通常优先看：

- `*_final.pth`
- `*_best.pth`

## 推荐训练顺序

建议按这个顺序推进：

1. 先做小规模冒烟训练，确认命令、依赖、模型目录都正常。
2. 先训练原始算法，建立基线。
3. 再训练 `PPO` 和 `Dueling DQN`。
4. 用 `main.py eval` 和 `main.py compare` 对比效果。
5. 最后把效果最好的模型接到 `FiveInARow` 的 `/ai-battle` 页面。

## 关键文件

### Java

- [application.properties](/Users/wangxinyu/Developer/rl/FiveInARow/src/main/resources/application.properties:1)
- [AiService.java](/Users/wangxinyu/Developer/rl/FiveInARow/src/main/java/com/wxy/fiveinarow/service/AiService.java:21)
- [GameController.java](/Users/wangxinyu/Developer/rl/FiveInARow/src/main/java/com/wxy/fiveinarow/controller/GameController.java:37)
- [ai-battle.html](/Users/wangxinyu/Developer/rl/FiveInARow/src/main/resources/templates/ai-battle.html:1)

### Python

- [main.py](/Users/wangxinyu/Developer/rl/rl-fiveinarow/main.py:1)
- [ai_server.py](/Users/wangxinyu/Developer/rl/rl-fiveinarow/ai_server.py:1)
- [training/self_play.py](/Users/wangxinyu/Developer/rl/rl-fiveinarow/training/self_play.py:18)
- [training/trainer.py](/Users/wangxinyu/Developer/rl/rl-fiveinarow/training/trainer.py:26)
- [training/improved_trainer.py](/Users/wangxinyu/Developer/rl/rl-fiveinarow/training/improved_trainer.py:24)
- [training/plot_utils.py](/Users/wangxinyu/Developer/rl/rl-fiveinarow/training/plot_utils.py:1)

## 一键启动脚本示例

下面是建议写法，目的是让你本地一条命令就能把服务拉起来。  
这里只放示例，你可以直接按下面内容保存成脚本。

### `start_backend.sh`

用途：

- 启动 MySQL
- 启动 Java 后端
- 默认关闭 AI 服务

```bash
#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR/FiveInARow"

docker compose up -d mysql

SPRING_DATASOURCE_URL='jdbc:mysql://localhost:3306/fiveinarow?useSSL=false&serverTimezone=UTC&allowPublicKeyRetrieval=true' \
SPRING_DATASOURCE_USERNAME='fiveinarow' \
SPRING_DATASOURCE_PASSWORD='fiveinarow123' \
AI_SERVICE_ENABLED='false' \
java -jar target/FiveInARow-0.0.1-SNAPSHOT.jar
```

### `start_ai_server.sh`

用途：

- 启动 Python AI 推理服务

```bash
#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR/rl-fiveinarow"

.venv/bin/python ai_server.py
```

### `start_all.sh`

用途：

- 启动 MySQL
- 后台启动 Python AI 服务
- 启动 Java 后端并启用 AI 接入

```bash
#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

cd "$ROOT_DIR/FiveInARow"
docker compose up -d mysql

cd "$ROOT_DIR/rl-fiveinarow"
nohup .venv/bin/python ai_server.py > ai_server.log 2>&1 &

cd "$ROOT_DIR/FiveInARow"
SPRING_DATASOURCE_URL='jdbc:mysql://localhost:3306/fiveinarow?useSSL=false&serverTimezone=UTC&allowPublicKeyRetrieval=true' \
SPRING_DATASOURCE_USERNAME='fiveinarow' \
SPRING_DATASOURCE_PASSWORD='fiveinarow123' \
AI_SERVICE_ENABLED='true' \
AI_SERVICE_URL='http://localhost:8000' \
java -jar target/FiveInARow-0.0.1-SNAPSHOT.jar
```

使用前建议：

- 先确保 `FiveInARow/target/FiveInARow-0.0.1-SNAPSHOT.jar` 已经打包完成
- 先确保 `rl-fiveinarow/.venv` 已创建且依赖安装完成

给脚本可执行权限：

```bash
chmod +x start_backend.sh start_ai_server.sh start_all.sh
```

## 训练结果整理成论文表格

训练完成后，你最常会用到的是时间戳目录下这些文件：

- `*_summary.json`
- `*_training_curves.json`
- `*_eval_curves.json`
- `*_iterative_summary.json`
- `*_final.pth`

例如：

```text
rl-fiveinarow/models/20260425_084347/
├── ppo_final.pth
├── ppo_curriculum_summary.json
├── ppo_curriculum_training_curves.json
└── ppo_curriculum_eval_curves.json
```

### 论文里最常见的表格字段

通常建议整理成这些列：

- 算法名
- 训练模式
- 总训练局数
- vs Random 胜率
- vs Greedy 胜率
- 最终平均 loss
- 模型路径

### 从 `summary.json` 提取核心指标

原始算法的摘要文件一般是：

- `dqn_training_summary.json`
- `pg_training_summary.json`
- `a2c_training_summary.json`

改进算法的摘要文件一般是：

- `ppo_curriculum_summary.json`
- `dueling_dqn_iterative_summary.json`
- `improved_pg_curriculum_summary.json`
- `improved_a2c_curriculum_summary.json`

### 直接导出成论文用 CSV

在仓库根目录下执行：

```bash
cd /Users/wangxinyu/Developer/rl
python3 - <<'PY'
import csv
import json
from pathlib import Path

models_dir = Path("rl-fiveinarow/models")
rows = []

for summary in models_dir.glob("**/*summary.json"):
    try:
        data = json.loads(summary.read_text(encoding="utf-8"))
    except Exception:
        continue

    agent_type = data.get("agent_type", "")
    total_games = data.get("total_games", data.get("num_games", ""))
    final_eval = data.get("final_eval", {})

    random_wr = ""
    greedy_wr = ""
    if isinstance(final_eval, dict):
        if "random" in final_eval and isinstance(final_eval["random"], dict):
            random_wr = final_eval["random"].get("win_rate", "")
        if "greedy" in final_eval and isinstance(final_eval["greedy"], dict):
            greedy_wr = final_eval["greedy"].get("win_rate", "")

    avg_loss = ""
    if "avg_loss" in data:
        avg_loss = data.get("avg_loss", "")
    elif isinstance(data.get("training_stats"), dict):
        losses = data["training_stats"].get("training_losses", [])
        if losses:
            avg_loss = sum(losses) / len(losses)

    mode = ""
    name = summary.name
    if "curriculum" in name:
        mode = "curriculum"
    elif "iterative" in name:
        mode = "iterative"
    elif "training" in name:
        mode = "normal"

    rows.append({
        "agent_type": agent_type,
        "mode": mode,
        "total_games": total_games,
        "vs_random_win_rate": random_wr,
        "vs_greedy_win_rate": greedy_wr,
        "avg_loss": avg_loss,
        "summary_file": str(summary),
    })

rows.sort(key=lambda x: (x["agent_type"], x["mode"], x["summary_file"]))

output = Path("thesis_results.csv")
with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "agent_type",
            "mode",
            "total_games",
            "vs_random_win_rate",
            "vs_greedy_win_rate",
            "avg_loss",
            "summary_file",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"导出完成: {output}")
PY
```

导出后会得到：

```text
thesis_results.csv
```

你可以直接用 Excel、Numbers 或论文表格工具打开。

### 论文表格示例

```text
| 算法 | 模式 | 训练局数 | vs Random 胜率 | vs Greedy 胜率 | 平均 Loss |
|------|------|----------|----------------|----------------|-----------|
| DQN | normal | 20000 | 0.63 | 0.08 | 0.214 |
| PG | normal | 20000 | 0.60 | 0.05 | 0.187 |
| A2C | normal | 20000 | 0.66 | 0.12 | 0.165 |
| PPO | curriculum | 30000 | 0.88 | 0.81 | 0.094 |
| Dueling DQN | iterative | 40000 | 0.91 | 0.84 | 0.072 |
```

### 如果你要更严格的论文结果

更稳妥的做法不是直接拿训练摘要，而是对每个最终模型再跑一次统一评估：

```bash
cd /Users/wangxinyu/Developer/rl/rl-fiveinarow
.venv/bin/python main.py eval --agent-type ppo --model-path models/20260425_xxxxxx/ppo_final.pth --opponent random --num-games 200 --detailed
.venv/bin/python main.py eval --agent-type ppo --model-path models/20260425_xxxxxx/ppo_final.pth --opponent greedy --num-games 200 --detailed
```

理由：

- 训练摘要更偏“训练过程记录”
- 统一评估更适合论文最终对比表

如果后面你要，我还可以继续补一版真正可执行的：

- `scripts/start_all.sh`
- `scripts/export_thesis_results.py`

这样 README 里就不只是示例，而是可以直接执行的脚本入口。
