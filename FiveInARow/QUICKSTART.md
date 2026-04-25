# 快速启动指南

## 环境准备

### 1. 安装MySQL

- 下载并安装 MySQL 8.0+
- 启动 MySQL 服务
- 记住 root 用户密码

### 2. 创建数据库

```bash
# 登录MySQL
mysql -u root -p

# 执行初始化脚本
source d:/java/codes/FiveInARow/init.sql

# 或者手动创建
CREATE DATABASE fiveinarow CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

### 3. 配置数据库连接

编辑 `src/main/resources/application.properties`：

```properties
# 修改为你的MySQL密码
spring.datasource.password=你的密码
```

## 启动项目

### 方法1：使用Maven命令（推荐）

```bash
# 进入项目目录
cd d:/java/codes/FiveInARow

# 清理并编译
mvnw clean install

# 启动项目
mvnw spring-boot:run
```

### 方法2：使用IDE

1. 打开 IDEA/Eclipse
2. 导入 Maven 项目
3. 等待依赖下载完成
4. 运行 `FiveInARowApplication.java`

### 方法3：打包后运行

```bash
# 打包
mvnw clean package

# 运行jar包
java -jar target/FiveInARow-0.0.1-SNAPSHOT.jar
```

## 测试游戏

1. 打开浏览器，访问：`http://localhost:8080`

2. **打开第一个标签页**：
   - 输入用户名：`player1`
   - 点击"进入游戏"
   - 点击"创建房间"

3. **打开第二个标签页**（新的浏览器窗口或隐私模式）：
   - 输入用户名：`player2`
   - 点击"进入游戏"
   - 在房间列表中找到 player1 创建的房间
   - 点击"加入"

4. 开始对战！

## 常见问题

### Q1: 启动时报错 "Access denied for user 'root'"

**A**: 检查 `application.properties` 中的数据库密码是否正确。

### Q2: 无法连接到数据库

**A**: 
- 确认 MySQL 服务已启动
- 检查数据库名称是否为 `fiveinarow`
- 检查用户名和密码是否正确

### Q3: 前端页面无法加载

**A**: 
- 确认后端已成功启动
- 检查控制台是否有错误信息
- 尝试清除浏览器缓存

### Q4: 无法加入房间

**A**: 
- 确认两个用户使用了不同的用户名
- 确认房间状态为"等待中"
- 尝试刷新页面重新加载房间列表

### Q5: 棋盘显示不正常

**A**: 
- 清除浏览器缓存
- 使用 Chrome、Firefox 或 Edge 等现代浏览器
- 按 F12 打开开发者工具查看控制台错误

## 开发模式调试

### 查看日志

```bash
# 查看实时日志
mvnw spring-boot:run

# 或查看日志文件
tail -f logs/spring.log
```

### 数据库查询

```sql
-- 查看所有用户
SELECT * FROM users ORDER BY rating DESC;

-- 查看游戏历史
SELECT * FROM game_history ORDER BY started_at DESC LIMIT 10;

-- 查看用户统计
SELECT username, total_games, wins, losses, win_rate, rating 
FROM users 
WHERE username = 'player1';
```

## 下一步

- [ ] 查看完整文档：README.md
- [ ] 访问排行榜：http://localhost:8080/leaderboard
- [ ] 查看API文档：参考 README.md 中的 API接口 部分
- [ ] 开始开发新功能

## 技术支持

如有问题，请检查：
1. 控制台日志输出
2. 浏览器开发者工具（F12）
3. 数据库连接状态
4. 网络连接状态

祝游戏愉快！🎮
