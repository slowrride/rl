-- 五子棋游戏数据库初始化脚本

DROP DATABASE IF EXISTS fiveinarow;
-- 创建数据库
CREATE DATABASE IF NOT EXISTS fiveinarow CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE fiveinarow;

-- 用户表
CREATE TABLE IF NOT EXISTS users (
    id BIGINT AUTO_INCREMENT PRIMARY KEY COMMENT '用户ID',
    username VARCHAR(50) NOT NULL UNIQUE COMMENT '用户名',
    password VARCHAR(255) NOT NULL COMMENT '密码',
    total_games INT DEFAULT 0 COMMENT '总场次',
    wins INT DEFAULT 0 COMMENT '胜场',
    losses INT DEFAULT 0 COMMENT '负场',
    draws INT DEFAULT 0 COMMENT '平场',
    win_rate DECIMAL(5,2) DEFAULT 0.00 COMMENT '胜率',
    rating INT DEFAULT 1000 COMMENT '积分',
    user_rank INT DEFAULT 0 COMMENT '排名',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    last_login TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '最后登录时间',
    INDEX idx_username (username),
    INDEX idx_rating (rating),
    INDEX idx_win_rate (win_rate),
    INDEX idx_wins (wins)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='用户表';

-- 游戏历史表
CREATE TABLE IF NOT EXISTS game_history (
    id BIGINT AUTO_INCREMENT PRIMARY KEY COMMENT '游戏记录ID',
    room_id VARCHAR(100) NOT NULL COMMENT '房间ID',
    host_player VARCHAR(50) NOT NULL COMMENT '房主玩家',
    guest_player VARCHAR(50) COMMENT '客人玩家',
    winner VARCHAR(50) COMMENT '获胜者',
    game_status VARCHAR(20) NOT NULL COMMENT '游戏状态',
    total_moves INT DEFAULT 0 COMMENT '总步数',
    game_duration BIGINT COMMENT '游戏时长(秒)',
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '开始时间',
    ended_at TIMESTAMP NULL COMMENT '结束时间',
    INDEX idx_room_id (room_id),
    INDEX idx_host_player (host_player),
    INDEX idx_guest_player (guest_player),
    INDEX idx_winner (winner),
    INDEX idx_started_at (started_at),
    FOREIGN KEY (host_player) REFERENCES users(username) ON DELETE CASCADE,
    FOREIGN KEY (guest_player) REFERENCES users(username) ON DELETE SET NULL,
    FOREIGN KEY (winner) REFERENCES users(username) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='游戏历史表';

-- 插入测试用户（密码都是 '123456'，实际使用时应该使用加密密码）
INSERT INTO users (username, password, total_games, wins, losses, draws, win_rate, rating) VALUES
('admin', '$2a$10$N.zmdr9k7uOCQb376NoUnuTJ8iAt6Z5EHsM8lE9lBOsl7iAt6Z5EH', 0, 0, 0, 0, 0.00, 1000),
('player1', '$2a$10$N.zmdr9k7uOCQb376NoUnuTJ8iAt6Z5EHsM8lE9lBOsl7iAt6Z5EH', 0, 0, 0, 0, 0.00, 1000),
('player2', '$2a$10$N.zmdr9k7uOCQb376NoUnuTJ8iAt6Z5EHsM8lE9lBOsl7iAt6Z5EH', 0, 0, 0, 0, 0.00, 1000)
ON DUPLICATE KEY UPDATE username=username;



