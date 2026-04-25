# Docker 启动指南

## 前置要求

- Docker Desktop (Windows/Mac) 或 Docker Engine (Linux)
- Docker Compose

## 快速启动

### 1. 使用 Docker Compose（推荐）

一键启动MySQL和应用：

```bash
# 进入项目目录
cd d:/java/codes/FiveInARow

# 启动所有服务
docker-compose up -d

# 查看日志
docker-compose logs -f app

# 停止服务
docker-compose down
```

### 2. 使用 Docker 命令

#### 启动 MySQL

```bash
docker run -d \
  --name fiveinarow-mysql \
  -e MYSQL_ROOT_PASSWORD=root123456 \
  -e MYSQL_DATABASE=fiveinarow \
  -e MYSQL_USER=fiveinarow \
  -e MYSQL_PASSWORD=fiveinarow123 \
  -p 3306:3306 \
  -v $(pwd)/init.sql:/docker-entrypoint-initdb.d/init.sql \
  mysql:8.0 \
  --character-set-server=utf8mb4 \
  --collation-server=utf8mb4_unicode_ci
```

#### 构建并启动应用

```bash
# 构建镜像
docker build -t fiveinarow:latest .

# 运行容器
docker run -d \
  --name fiveinarow-app \
  -p 8080:8080 \
  -e SPRING_DATASOURCE_URL=jdbc:mysql://host.docker.internal:3306/fiveinarow?useSSL=false&serverTimezone=UTC&allowPublicKeyRetrieval=true \
  -e SPRING_DATASOURCE_USERNAME=fiveinarow \
  -e SPRING_DATASOURCE_PASSWORD=fiveinarow123 \
  fiveinarow:latest

# 查看日志
docker logs -f fiveinarow-app
```

## 环境变量

可以在 `docker-compose.yml` 中配置以下环境变量：

```yaml
environment:
  # 数据库配置
  SPRING_DATASOURCE_URL: jdbc:mysql://mysql:3306/fiveinarow?useSSL=false&serverTimezone=UTC&allowPublicKeyRetrieval=true
  SPRING_DATASOURCE_USERNAME: fiveinarow
  SPRING_DATASOURCE_PASSWORD: fiveinarow123
  SPRING_DATASOURCE_DRIVER_CLASS_NAME: com.mysql.cj.jdbc.Driver
  
  # 应用配置
  SERVER_PORT: 8080
```

## 常用命令

### 查看运行状态

```bash
docker-compose ps
```

### 查看日志

```bash
# 查看所有服务日志
docker-compose logs

# 查看应用日志
docker-compose logs app

# 实时查看日志
docker-compose logs -f app
```

### 进入容器

```bash
# 进入应用容器
docker-compose exec app bash

# 进入MySQL容器
docker-compose exec mysql bash
```

### 重启服务

```bash
# 重启所有服务
docker-compose restart

# 重启单个服务
docker-compose restart app
```

### 停止并删除

```bash
# 停止服务
docker-compose stop

# 停止并删除容器
docker-compose down

# 停止并删除容器和数据卷
docker-compose down -v
```

## 数据持久化

MySQL 数据存储在 Docker 数据卷中：

```bash
# 查看数据卷
docker volume ls

# 备份数据
docker exec fiveinarow-mysql mysqldump -u root -proot123456 fiveinarow > backup.sql

# 恢复数据
docker exec -i fiveinarow-mysql mysql -u root -proot123456 fiveinarow < backup.sql
```

## 故障排除

### 1. 容器启动失败

```bash
# 查看详细日志
docker-compose logs --tail=100 app

# 检查容器状态
docker-compose ps
```

### 2. 数据库连接失败

```bash
# 检查MySQL是否就绪
docker-compose exec mysql mysqladmin ping -h localhost -u root -proot123456

# 测试连接
docker-compose exec mysql mysql -u root -proot123456 -e "SHOW DATABASES;"
```

### 3. 端口冲突

修改 `docker-compose.yml` 中的端口映射：

```yaml
ports:
  - "8081:8080"  # 使用8081端口
```

### 4. 清理并重新开始

```bash
# 停止并删除所有容器和数据
docker-compose down -v

# 重新构建镜像
docker-compose build --no-cache

# 启动服务
docker-compose up -d
```

## 性能优化

### 限制资源使用

在 `docker-compose.yml` 中添加：

```yaml
services:
  app:
    deploy:
      resources:
        limits:
          cpus: '2'
          memory: 1G
        reservations:
          cpus: '1'
          memory: 512M
```

### 使用多阶段构建

Dockerfile 已经使用了多阶段构建，生成的镜像更小、更高效。

## 生产部署建议

1. **使用环境变量管理配置**：
   ```bash
   docker-compose -f docker-compose.yml -f docker-compose.prod.yml up -d
   ```

2. **配置健康检查**：
   ```yaml
   healthcheck:
     test: ["CMD", "curl", "-f", "http://localhost:8080/actuator/health"]
     interval: 30s
     timeout: 10s
     retries: 3
   ```

3. **使用反向代理**：
   配置 Nginx 作为反向代理

4. **配置日志收集**：
   使用 ELK 或其他日志收集工具

## 更多资源

- [Docker 官方文档](https://docs.docker.com/)
- [Docker Compose 文档](https://docs.docker.com/compose/)
- [Spring Boot Docker 支持](https://docs.spring.io/spring-boot/docs/current/reference/html/docker.html)

祝你使用愉快！🐳
