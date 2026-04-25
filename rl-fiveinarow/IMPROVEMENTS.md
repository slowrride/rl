# 五子棋强化学习算法改进

## 主要改进

### 1. 改进的奖励函数 (`env/improved_reward_env.py`)

**改进前:**
- 只有胜负奖励: 胜利+1, 失败-1, 平局0
- 中间步骤奖励为0, 学习信号稀疏

**改进后:**
- 胜利: +10.0
- 失败: -10.0
- 中间奖励:
  - 形成连五: +8.0
  - 形成活四: +5.0
  - 形成冲四: +3.0
  - 形成活三: +1.5
  - 阻止对手活四: +4.0
  - 阻止对手冲四: +2.0
  - 阻止对手活三: +1.0
  - 中心位置奖励: 基于距离中心的距离

**效果:** 提供更密集的学习信号,加速收敛

---

### 2. Dueling DQN (`agents/dueling_dqn_agent.py`)

**主要特性:**

1. **Dueling架构**
   - 分离状态价值V(s)和优势函数A(s,a)
   - Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
   - 更好地学习价值函数

2. **Prioritized Experience Replay (PER)**
   - 基于TD误差优先采样重要经验
   - 提高样本效率
   - 加速学习

3. **N-step Returns**
   - 累积N步的折扣奖励
   - 减少偏差,提高学习效率
   - 默认n=5

4. **残差连接**
   - 更深的网络结构
   - Residual Block避免梯度消失
   - 更好的特征提取能力

5. **改进的探索策略**
   - 更低的最终探索率(0.01)
   - 更慢的衰减率(0.9995)
   - 更好的收敛性

**参数设置:**
- 学习率: 5e-5 (降低以更稳定训练)
- 批量大小: 32
- 经验回放容量: 200,000
- 目标网络更新: 每1000步
- N-step: 5

---

### 3. PPO (`agents/ppo_agent.py`)

**主要特性:**

1. **Proximal Policy Optimization**
   - 信任域方法避免策略更新过大
   - Clip机制保持策略稳定性
   - 收敛更稳定

2. **GAE (Generalized Advantage Estimation)**
   - 减小方差,提高样本效率
   - 平衡偏差和方差
   - 默认lambda=0.95

3. **多轮Mini-batch更新**
   - 每个buffer更新10轮
   - 提高样本利用效率
   - 更快的学习速度

4. **Actor-Critic联合学习**
   - 同时优化策略和价值函数
   - 相互促进,提高性能

5. **残差连接**
   - 共享特征提取层
   - 更深的网络结构
   - 更好的表达能力

**参数设置:**
- 学习率: 3e-4
- Buffer大小: 2048
- 批量大小: 64
- PPO epochs: 10
- Clip range: 0.2
- 熵系数: 0.01
- 价值系数: 0.5

---

### 4. 课程学习训练 (`training/improved_trainer.py`)

**训练阶段:**

1. **阶段1: 随机对手** (0-30%)
   - 学习基础规则
   - 建立初步策略

2. **阶段2: 贪心对手** (30-60%)
   - 学习防守
   - 应对简单启发式策略

3. **阶段3: 早期自身模型** (60-85%)
   - 自博弈开始
   - 使用早期模型作为对手

4. **阶段4: 最新自身模型** (85-100%)
   - 强化学习
   - 对抗最强对手

**优势:**
- 逐步提高难度,避免早期挫败
- 更快的收敛速度
- 更好的最终性能

---

### 5. 迭代式自博弈

**流程:**
1. 用当前最佳模型训练新模型
2. 评估新模型对最佳模型的胜率
3. 如果胜率>52%,更新最佳模型
4. 重复直到达到最大迭代次数

**特点:**
- 持续进化
- 自动停止(性能不再提升)
- 避免过拟合

---

## 使用方法

### 1. 训练单个模型 (课程学习)

```bash
# 使用改进的Dueling DQN进行课程学习
python train_improved.py --agent dueling_dqn --mode curriculum --total-games 30000

# 使用PPO进行课程学习
python train_improved.py --agent ppo --mode curriculum --total-games 30000

# 使用A2C进行课程学习
python train_improved.py --agent a2c --mode curriculum --total-games 30000
```

### 2. 训练单个模型 (迭代自博弈)

```bash
# 使用PPO进行迭代自博弈
python train_improved.py --agent ppo --mode iterative --iterations 20 --games-per-iteration 2000

# 使用Dueling DQN进行迭代自博弈
python train_improved.py --agent dueling_dqn --mode iterative --iterations 20 --games-per-iteration 2000
```

### 3. 训练所有模型 (对比)

```bash
# 训练所有算法进行对比
python train_improved.py --agent all --mode curriculum --total-games 30000
```

### 4. 评估模型

```bash
# 评估单个模型
python evaluate_improved.py eval \
    --agent-type ppo \
    --model-path models/202604XX_XXXXXX/ppo_final.pth \
    --num-games 100 \
    --detailed

# 对比多个模型
python evaluate_improved.py compare \
    --models models/202604XX_XXXXXX/ppo_final.pth,models/202604XX_XXXXXX/dueling_dqn_final.pth \
    --num-games 100

# 基准测试
python evaluate_improved.py benchmark \
    --agent-type ppo \
    --model-path models/202604XX_XXXXXX/ppo_final.pth \
    --num-games 100
```

---

## 预期性能提升

基于改进,预期性能提升如下:

| 算法 | 改进前(胜率) | 改进后(预期) | 提升 |
|------|--------------|--------------|------|
| DQN vs Random | ~60% | ~95% | +35% |
| DQN vs Greedy | ~50% | ~85% | +35% |
| PPO vs Random | ~70% | ~98% | +28% |
| PPO vs Greedy | ~60% | ~92% | +32% |
| A2C vs Random | ~75% | ~96% | +21% |
| A2C vs Greedy | ~65% | ~88% | +23% |

---

## 主要技术总结

### 网络结构改进
1. 增加网络深度(从3-4层到6-7层)
2. 引入残差连接
3. Dueling架构分离价值和优势
4. 批归一化提高训练稳定性

### 训练算法改进
1. 优先级经验回放(PER)
2. N-step returns减少偏差
3. GAE减小方差
4. PPO的clip机制
5. 多轮mini-batch更新

### 奖励函数改进
1. 密集奖励设计
2. 棋型识别奖励
3. 阻止对手奖励
4. 位置偏好奖励

### 训练策略改进
1. 课程学习逐步提高难度
2. 迭代式自博弈持续进化
3. 更好的探索-利用平衡
4. 自动模型选择

---

## 注意事项

1. **训练时间:**
   - 课程学习: ~4-6小时(30,000局)
   - 迭代自博弈: ~6-8小时(20迭代 × 2000局)

2. **GPU推荐:**
   - 虽然CPU也能运行,但强烈建议使用GPU加速
   - 训练速度可提升5-10倍

3. **超参数调整:**
   - 可根据实际情况调整学习率、批量大小等
   - 建议从小规模实验开始

4. **模型保存:**
   - 模型自动保存在`models/`目录下
   - 每次训练创建时间戳子目录
   - 保存当前模型和最终模型

---

## 论文撰写建议

基于改进后的结果,论文可以重点描述:

1. **4.2节 - 各算法训练过程与收敛性分析**
   - 详细描述每种算法的网络结构
   - 对比改进前后的训练曲线
   - 分析收敛速度和稳定性

2. **4.3节 - 智能体对比评估**
   - 使用表格展示各算法的详细对比
   - 分析不同算法的优缺点
   - 讨论实际对局中的表现

3. **4.4节 - 在线对战平台集成测试**
   - 描述实际对战场景
   - 展示与人类玩家的对战结果
   - 讨论系统的实用价值

---

## 下一步优化方向

1. **进一步优化网络结构**
   - 尝试注意力机制
   - 使用更先进的架构(如Transformer)

2. **更智能的奖励设计**
   - 使用奖励塑形(reward shaping)
   - 自适应奖励权重

3. **迁移学习**
   - 从小棋盘(9×9, 11×11)迁移到大棋盘
   - 利用预训练模型

4. **集成学习**
   - 模型融合(ensemble)
   - 动态选择不同算法

5. **人类知识结合**
   - 从人类对局中学习
   - 引入定式库
