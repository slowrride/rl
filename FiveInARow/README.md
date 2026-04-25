# 五子棋在线对战游戏

一个基于Spring Boot的在线五子棋对战游戏，支持实时对战、房间创建、聊天、排行榜等功能。

## 功能特性

- ✅ 用户注册/登录（数据库存储）
- ✅ 创建游戏房间（支持自定义房间名）
- ✅ 加入房间对战
- ✅ 实时五子棋对战（15×15棋盘）
- ✅ 胜负判断（五子连珠）
- ✅ 实时聊天
- ✅ 在线用户列表
- ✅ 积分系统
- ✅ 游戏历史记录
- ✅ 排行榜（积分、胜率、胜场）
- ✅ 用户统计（战绩、胜率、排名）
- ✅ 房间列表刷新功能
- ✅ 优化页面刷新逻辑（不会误删房间）

## 技术栈

- 后端：Spring Boot 3.2.5
- 数据库：MySQL 8.0+
- ORM：Spring Data JPA + Hibernate
- 前端：HTML5 + CSS3 + JavaScript
- 实时通信：WebSocket
- 模板引擎：Thymeleaf
- 构建工具：Maven

## 快速开始

### 前置要求

- JDK 17 或更高版本
- Maven 3.6 或更高版本
- MySQL 8.0 或更高版本

### 数据库配置

1. 创建数据库：
```sql
CREATE DATABASE fiveinarow CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

2. 修改 `application.properties` 中的数据库配置：
```properties
spring.datasource.url=jdbc:mysql://localhost:3306/fiveinarow?useSSL=false&serverTimezone=UTC&allowPublicKeyRetrieval=true
spring.datasource.username=root
spring.datasource.password=your_password
```

### 运行项目

1. 进入项目目录：
```bash
cd d:/java/codes/FiveInARow
```

2. 使用Maven编译并运行：
```bash
mvnw clean install
mvnw spring-boot:run
```

或者在Windows上：
```cmd
mvnw.cmd clean install
mvnw.cmd spring-boot:run
```

3. 打开浏览器访问：
```
http://localhost:8080
```

## 使用说明

### 1. 进入游戏

- 在登录页面输入用户名
- 点击"进入游戏"按钮

### 2. 创建房间

- 点击"创建房间"按钮
- 输入房间名称（可选，不输入则使用默认名称）
- 点击"创建"按钮
- 系统会创建一个新房间并加入
- 等待其他玩家加入

### 3. 加入房间

- 在房间列表中查看所有可加入的房间
- 点击"刷新房间"按钮更新房间列表
- 找到状态为"等待中"的房间
- 点击"加入"按钮
- 系统会自动跳转到游戏页面

### 4. 开始对战

- 黑棋先行
- 点击棋盘空白处落子
- 五子连成一线即获胜
- 获胜方获得25积分，失败方扣除20积分

### 5. 查看排行榜

- 点击页面右上角的"排行榜"按钮
- 查看积分、胜率、胜场排行

### 6. 聊天功能

- 在游戏页面右侧聊天框输入消息
- 点击"发送"或按回车键发送
- 与对手实时交流

## 数据库表结构

### users 表
- `id`: 用户ID（主键）
- `username`: 用户名（唯一）
- `password`: 密码
- `total_games`: 总场次
- `wins`: 胜场
- `losses`: 负场
- `draws`: 平场
- `win_rate`: 胜率
- `rating`: 积分
- `rank`: 排名
- `created_at`: 创建时间
- `last_login`: 最后登录时间

### game_history 表
- `id`: 游戏记录ID（主键）
- `room_id`: 房间ID
- `host_player`: 房主玩家
- `guest_player`: 客人玩家
- `winner`: 获胜者
- `game_status`: 游戏状态
- `total_moves`: 总步数
- `game_duration`: 游戏时长（秒）
- `started_at`: 开始时间
- `ended_at`: 结束时间

## 项目结构

```
FiveInARow/
├── src/
│   ├── main/
│   │   ├── java/com/wxy/fiveinarow/
│   │   │   ├── config/          # WebSocket配置
│   │   │   ├── controller/      # 控制器
│   │   │   ├── entity/          # JPA实体
│   │   │   ├── handler/         # WebSocket处理器
│   │   │   ├── model/           # 业务模型
│   │   │   ├── repository/      # 数据访问层
│   │   │   ├── service/         # 业务逻辑层
│   │   │   └── FiveInARowApplication.java
│   │   └── resources/
│   │       ├── templates/       # HTML模板
│   │       └── application.properties
│   └── test/
├── pom.xml
└── README.md
```

## 游戏规则

1. 棋盘大小：15×15
2. 黑棋先行
3. 双方轮流下棋
4. 在横、竖、斜任意方向上五子连成一线即获胜
5. 游戏结束时，获胜方积分增加25分，失败方积分减少20分（最低1000分）
6. 胜率 = 胜场 / 总场次 × 100%

## API接口

### 游戏相关

- `GET /` - 游戏大厅
- `GET /game` - 游戏页面
- `GET /leaderboard` - 排行榜
- `GET /api/rooms` - 获取所有房间
- `GET /api/users` - 获取在线用户
- `GET /api/room/{roomId}` - 获取指定房间信息
- `GET /api/leaderboard` - 获取排行榜数据
- `GET /api/game-history/{username}` - 获取用户游戏历史

### 用户相关

- `POST /api/register` - 用户注册
- 接收JSON：`{"username": "用户名", "password": "密码"}`

### WebSocket

- 连接地址：`ws://localhost:8080/ws/game`
- 消息格式：JSON

## WebSocket通信协议

客户端发送的消息类型：
- `LOGIN`: 用户登录
- `CREATE_ROOM`: 创建房间
- `JOIN_ROOM`: 加入房间
- `LEAVE_ROOM`: 离开房间
- `MAKE_MOVE`: 下棋
- `GET_ROOMS`: 获取房间列表
- `GET_ONLINE_USERS`: 获取在线用户
- `GET_ROOM_INFO`: 获取房间信息
- `CHAT`: 发送聊天消息

服务器发送的消息类型：
- `LOGIN_SUCCESS`: 登录成功
- `ROOM_CREATED`: 房间创建
- `ROOM_JOINED`: 玩家加入房间
- `ROOM_LEFT`: 玩家离开房间
- `MOVE_MADE`: 棋步落成
- `GAME_OVER`: 游戏结束
- `ROOMS_UPDATE`: 房间列表更新
- `USER_JOIN`: 用户上线
- `USER_LEAVE`: 用户下线
- `CHAT_MESSAGE`: 聊天消息
- `GAME_START`: 游戏开始
- `ROOM_INFO`: 房间信息

## 已修复的问题

### v1.2 更新（当前版本）

1. ✅ 添加自定义房间名功能 - 创建房间时可以输入房间名称
2. ✅ 添加房间刷新按钮 - 手动更新房间列表
3. ✅ 优化房间列表显示 - 显示房间名称、房主、状态等详细信息
4. ✅ 修复页面刷新导致房间删除问题 - 添加5秒重连保护机制
5. ✅ 改进WebSocket连接管理 - 支持用户重连而不丢失房间状态

### v1.1 更新

1. ✅ 修复棋盘显示问题 - 现在正确显示15×15棋盘
2. ✅ 修复加入房间问题 - 玩家可以正确加入已有房间
3. ✅ 修复房间信息显示问题 - 房间号、游戏状态、当前回合正常显示
4. ✅ 添加MySQL数据库支持 - 用户信息和游戏历史持久化
5. ✅ 添加排行榜功能 - 支持积分、胜率、胜场三种排行
6. ✅ 添加游戏历史记录 - 记录每局游戏的详细信息

## 开发说明

### 扩展功能建议

- 实现观战模式
- 添加悔棋功能
- 实现好友系统
- 添加用户认证（JWT）
- 实现好友对战邀请
- 添加游戏回放功能
- 实现AI对战模式
- 支持自定义棋盘大小
- 添加游戏大厅实时人数显示
- 实现音效和动画效果

## 云服务器部署指南

本指南将帮助您将五子棋游戏部署到云服务器，使其可以通过公网IP访问。

### 前置要求

- 云服务器（腾讯云、阿里云、华为云等）
- 服务器已安装 JDK 17
- 服务器已安装 Maven 3.6+
- 服务器已安装 MySQL 8.0+
- 域名（可选，没有域名可以直接使用公网IP）

### 部署步骤

#### 1. 准备服务器环境

##### 安装JDK 17（Ubuntu/Debian）

```bash
# 添加OpenJDK仓库
sudo apt update
sudo apt install -y openjdk-17-jdk

# 验证安装
java -version
```

##### 安装JDK 17（CentOS/RHEL）

```bash
# 安装OpenJDK 17
sudo yum install -y java-17-openjdk-devel

# 验证安装
java -version
```

##### 安装MySQL 8.0（Ubuntu/Debian）

```bash
# 安装MySQL
sudo apt update
sudo apt install -y mysql-server

# 启动MySQL服务
sudo systemctl start mysql
sudo systemctl enable mysql

# 安全配置
sudo mysql_secure_installation
```

##### 安装MySQL 8.0（CentOS/RHEL）

```bash
# 安装MySQL仓库
sudo yum localinstall https://dev.mysql.com/get/mysql80-community-release-el7-3.noarch.rpm

# 安装MySQL
sudo yum install -y mysql-server

# 启动MySQL服务
sudo systemctl start mysqld
sudo systemctl enable mysqld
```

##### 安装Maven

```bash
# 下载Maven
wget https://dlcdn.apache.org/maven/maven-3/3.9.5/binaries/apache-maven-3.9.5-bin.tar.gz

# 解压
sudo tar -xzf apache-maven-3.9.5-bin.tar.gz -C /opt/

# 配置环境变量
echo 'export PATH=$PATH:/opt/apache-maven-3.9.5/bin' | sudo tee -a /etc/profile.d/maven.sh
source /etc/profile.d/maven.sh

# 验证安装
mvn -version
```

#### 2. 配置数据库

##### 登录MySQL

```bash
sudo mysql -u root -p
```

##### 创建数据库和用户

```sql
-- 创建数据库
CREATE DATABASE fiveinarow CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

-- 创建用户并授权（将password替换为你的密码）
CREATE USER 'fiveinarow'@'%' IDENTIFIED BY 'your_secure_password';

-- 授权
GRANT ALL PRIVILEGES ON fiveinarow.* TO 'fiveinarow'@'%';

-- 刷新权限
FLUSH PRIVILEGES;

-- 退出MySQL
EXIT;
```

#### 3. 修改应用配置

##### 修改 `application.properties`

```properties
# 服务器监听所有网络接口
server.address=0.0.0.0
server.port=8080

# 数据库配置
spring.datasource.url=jdbc:mysql://localhost:3306/fiveinarow?useSSL=false&serverTimezone=Asia/Shanghai&allowPublicKeyRetrieval=true
spring.datasource.username=fiveinarow
spring.datasource.password=your_secure_password

# JPA配置
spring.jpa.hibernate.ddl-auto=update
spring.jpa.show-sql=false
spring.jpa.properties.hibernate.dialect=org.hibernate.dialect.MySQLDialect

# 日志配置
logging.level.org.hibernate.SQL=INFO
```

#### 4. 修改WebSocket配置

##### 修改 WebSocket 监听地址

在 `WebSocketConfig.java` 中，确保 WebSocket 配置允许所有来源的连接（如果是生产环境，建议限制为特定域名）：

```java
@Override
public void registerWebSocketHandlers(WebSocketHandlerRegistry registry) {
    registry.addHandler(gameWebSocketHandler, "/ws/game")
            .setAllowedOrigins("*"); // 生产环境建议改为具体域名
}
```

#### 5. 打包应用

在本地或服务器上打包应用：

```bash
# 在项目根目录执行
mvn clean package -DskipTests

# 打包后的文件位于: target/FiveInARow-1.0.0.jar
```

#### 6. 上传应用到服务器

使用SCP或SFTP上传jar包到服务器：

```bash
# 本地执行（将your_server_ip替换为服务器IP）
scp target/FiveInARow-1.0.0.jar root@your_server_ip:/opt/app/
```

或使用工具如：
- WinSCP（Windows）
- FileZilla
- rsync

#### 7. 配置防火墙

##### 开放端口（Ubuntu/Debian - UFW）

```bash
# 允许SSH
sudo ufw allow 22/tcp

# 允许HTTP和HTTPS
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp

# 允许应用端口
sudo ufw allow 8080/tcp

# 启用防火墙
sudo ufw enable
```

##### 开放端口（CentOS/RHEL - firewalld）

```bash
# 允许SSH
sudo firewall-cmd --permanent --add-service=ssh

# 允许HTTP和HTTPS
sudo firewall-cmd --permanent --add-service=http
sudo firewall-cmd --permanent --add-service=https

# 允许应用端口
sudo firewall-cmd --permanent --add-port=8080/tcp

# 重载防火墙配置
sudo firewall-cmd --reload
```

#### 8. 在云服务器安全组开放端口

如果使用的是云服务器，还需要在云服务提供商的控制台配置安全组规则：

**腾讯云示例：**
1. 登录腾讯云控制台
2. 找到您的云服务器实例
3. 点击"安全组" → "配置安全组"
4. 添加入站规则：
   - 端口：8080
   - 协议：TCP
   - 来源：0.0.0.0/0
   - 策略：允许

**阿里云示例：**
1. 登录阿里云控制台
2. 进入 ECS 控制台
3. 找到实例 → 更多 → 网络和安全组 → 安全组配置
4. 添加安全组规则：
   - 端口范围：8080/8080
   - 授权对象：0.0.0.0/0

#### 9. 启动应用

##### 方式一：直接使用java命令启动（测试）

```bash
# 进入应用目录
cd /opt/app

# 启动应用
nohup java -jar FiveInARow-1.0.0.jar > app.log 2>&1 &

# 查看日志
tail -f app.log
```

##### 方式二：使用Systemd管理（推荐，生产环境）

创建systemd服务文件：

```bash
sudo nano /etc/systemd/system/fiveinarow.service
```

添加以下内容：

```ini
[Unit]
Description=Five In A Row Game
After=syslog.target network.target

[Service]
Type=simple
User=root
WorkingDirectory=/opt/app
ExecStart=/usr/bin/java -jar /opt/app/FiveInARow-1.0.0.jar
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

启动和管理服务：

```bash
# 重载systemd配置
sudo systemctl daemon-reload

# 启动服务
sudo systemctl start fiveinarow

# 设置开机自启
sudo systemctl enable fiveinarow

# 查看服务状态
sudo systemctl status fiveinarow

# 查看日志
sudo journalctl -u fiveinarow -f

# 重启服务
sudo systemctl restart fiveinarow

# 停止服务
sudo systemctl stop fiveinarow
```

#### 10. 访问应用

##### 使用公网IP访问

在浏览器中访问：

```
http://your_server_public_ip:8080
```

将 `your_server_public_ip` 替换为您的服务器公网IP。

##### 使用域名访问（推荐）

如果配置了域名，还需要配置DNS解析：

1. 在域名提供商控制台添加A记录：
   - 主机记录：`@` 或 `www`
   - 记录值：您的服务器公网IP
   - TTL：600秒

2. 访问应用：

```
http://your-domain.com:8080
```

##### 配置Nginx反向代理（推荐）

使用Nginx作为反向代理，可以通过80端口访问：

安装Nginx：

```bash
sudo apt install -y nginx  # Ubuntu/Debian
# 或
sudo yum install -y nginx  # CentOS/RHEL
```

配置Nginx：

```bash
sudo nano /etc/nginx/conf.d/fiveinarow.conf
```

添加配置：

```nginx
server {
    listen 80;
    server_name your-domain.com;  # 或使用IP地址

    location / {
        proxy_pass http://localhost:8080;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # WebSocket特定配置
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
    }

    location /ws/game {
        proxy_pass http://localhost:8080/ws/game;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }
}
```

重启Nginx：

```bash
sudo nginx -t  # 测试配置
sudo systemctl restart nginx
```

现在可以通过 `http://your-domain.com`（不需要端口号）访问应用。

#### 11. 配置SSL证书（HTTPS，强烈推荐）

##### 使用Let's Encrypt免费证书

安装Certbot：

```bash
sudo apt install -y certbot python3-certbot-nginx
```

申请证书并自动配置Nginx：

```bash
sudo certbot --nginx -d your-domain.com
```

Certbot会自动修改Nginx配置并配置SSL。

访问应用：

```
https://your-domain.com
```

证书会自动续期。

#### 12. 监控和日志

##### 查看应用日志

```bash
# systemd服务日志
sudo journalctl -u fiveinarow -f

# 或查看应用日志文件
tail -f /opt/app/app.log
```

##### 监控服务状态

```bash
# 查看服务状态
sudo systemctl status fiveinarow

# 查看端口监听
sudo netstat -tlnp | grep 8080
```

### 性能优化建议

1. **使用JVM参数优化内存：**

```bash
java -Xms512m -Xmx1024m -jar FiveInARow-1.0.0.jar
```

2. **配置数据库连接池：** 在 `application.properties` 中调整连接池大小

3. **使用负载均衡：** 如果用户量大，可以使用Nginx做负载均衡

4. **启用Gzip压缩：** 在Nginx中启用

### 故障排查

##### 应用无法启动

```bash
# 查看详细错误日志
sudo journalctl -u fiveinarow -n 50

# 检查端口是否被占用
sudo netstat -tlnp | grep 8080
```

##### 数据库连接失败

```bash
# 测试数据库连接
mysql -h localhost -u fiveinarow -p
```

##### 防火墙阻止连接

```bash
# 检查防火墙状态
sudo ufw status  # Ubuntu
sudo firewall-cmd --list-all  # CentOS
```

### 安全建议

1. **使用强密码**：数据库密码和服务器密码要足够复杂
2. **限制数据库访问**：只允许localhost访问数据库，不要开放3306端口到公网
3. **定期更新**：及时更新系统和软件包
4. **配置SSL**：生产环境必须使用HTTPS
5. **限制WebSocket来源**：修改WebSocket配置，只允许特定域名连接

## 注意事项

- 确保MySQL数据库已启动
- 修改数据库密码后需要重启应用
- WebSocket连接需要保持稳定
- 建议使用现代浏览器（Chrome、Firefox、Edge等）
- 游戏数据会持久化到数据库，重启不会丢失

## 许可证

MIT License
