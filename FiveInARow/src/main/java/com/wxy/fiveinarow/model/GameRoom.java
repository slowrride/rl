package com.wxy.fiveinarow.model;

import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.util.HashMap;
import java.util.Map;

@Data
@NoArgsConstructor
@AllArgsConstructor
public class GameRoom {
    private String roomId;
    private String roomName;
    private String hostPlayer;
    private String guestPlayer;
    private int[][] board;
    private String currentPlayer;
    private String gameStatus;
    private String winner;
    private int boardSize;
    private Map<String, String> playerColors;

    // === AI 对战相关字段 ===
    private boolean aiMode;           // 是否为 AI 对战房间
    private String aiAgentType;       // AI 算法类型 (dqn, ppo, etc.)
    private String aiModelPath;       // AI 模型路径 (可选)
    private String aiDisplayName;     // AI 显示名称
    private boolean aiVsAi;           // 是否为 AI vs AI 模式
    private String ai1AgentType;      // AI1 算法类型 (AI vs AI 模式)
    private String ai1ModelPath;      // AI1 模型路径
    private String ai1DisplayName;    // AI1 显示名称
    private String ai2AgentType;      // AI2 算法类型 (AI vs AI 模式)
    private String ai2ModelPath;      // AI2 模型路径
    private String ai2DisplayName;    // AI2 显示名称
    private int aiMoveDelayMs;        // AI 落子延迟(毫秒)，用于观战体验

    public GameRoom(String roomId, String roomName, String hostPlayer) {
        this.roomId = roomId;
        this.roomName = roomName;
        this.hostPlayer = hostPlayer;
        this.guestPlayer = null;
        this.boardSize = 15;
        this.board = new int[boardSize][boardSize];
        this.currentPlayer = hostPlayer;
        this.gameStatus = "WAITING";
        this.winner = null;
        this.playerColors = new HashMap<>();
        if (hostPlayer != null) {
            this.playerColors.put(hostPlayer, "BLACK");
        }
        this.aiMode = false;
        this.aiVsAi = false;
        this.aiMoveDelayMs = 500;
    }

    /**
     * 创建人机对战房间
     */
    public static GameRoom createAiRoom(String roomId, String roomName, String hostPlayer,
                                        String aiAgentType, String aiModelPath, String aiDisplayName) {
        GameRoom room = new GameRoom(roomId, roomName, hostPlayer);
        room.aiMode = true;
        room.aiAgentType = aiAgentType;
        room.aiModelPath = aiModelPath;
        room.aiDisplayName = aiDisplayName != null ? aiDisplayName : aiAgentType.toUpperCase() + " AI";
        room.guestPlayer = "AI:" + room.aiDisplayName;
        room.playerColors.put(room.guestPlayer, "WHITE");
        room.gameStatus = "PLAYING";
        return room;
    }

    /**
     * 创建 AI vs AI 观战房间
     */
    public static GameRoom createAiVsAiRoom(String roomId, String roomName,
                                            String ai1Type, String ai1Model, String ai1Name,
                                            String ai2Type, String ai2Model, String ai2Name,
                                            int moveDelayMs) {
        // 先设置 AI 名字，避免构造器中 hostPlayer=null 导致 playerColors 出现 null key
        String ai1DisplayName = ai1Name != null ? ai1Name : ai1Type.toUpperCase() + " AI";
        String ai2DisplayName = ai2Name != null ? ai2Name : ai2Type.toUpperCase() + " AI";
        String hostName = buildAiVsAiPlayerId(ai1DisplayName, "BLACK");
        String guestName = buildAiVsAiPlayerId(ai2DisplayName, "WHITE");

        GameRoom room = new GameRoom(roomId, roomName, hostName);
        room.aiMode = true;
        room.aiVsAi = true;
        room.ai1AgentType = ai1Type;
        room.ai1ModelPath = ai1Model;
        room.ai1DisplayName = ai1DisplayName;
        room.ai2AgentType = ai2Type;
        room.ai2ModelPath = ai2Model;
        room.ai2DisplayName = ai2DisplayName;
        room.aiMoveDelayMs = moveDelayMs > 0 ? moveDelayMs : 500;

        // AI1 = 黑棋(先手), AI2 = 白棋(后手)
        room.guestPlayer = guestName;
        room.playerColors.put(guestName, "WHITE");
        room.gameStatus = "PLAYING";
        room.currentPlayer = hostName;
        return room;
    }

    private static String buildAiVsAiPlayerId(String displayName, String side) {
        return "AI:" + displayName + "::" + side;
    }

    public boolean joinRoom(String playerName) {
        if (aiMode && !aiVsAi) {
            // 人机对战模式，只有房主是人类玩家，AI 已自动加入
            return false;
        }
        if (guestPlayer == null && !playerName.equals(hostPlayer)) {
            guestPlayer = playerName;
            playerColors.put(playerName, "WHITE");
            gameStatus = "PLAYING";
            return true;
        }
        return false;
    }

    public boolean makeMove(int row, int col, String player) {
        if (!gameStatus.equals("PLAYING")) {
            return false;
        }
        if (!player.equals(currentPlayer)) {
            return false;
        }
        if (row < 0 || row >= boardSize || col < 0 || col >= boardSize) {
            return false;
        }
        if (board[row][col] != 0) {
            return false;
        }

        board[row][col] = player.equals(hostPlayer) ? 1 : 2;
        currentPlayer = currentPlayer.equals(hostPlayer) ? guestPlayer : hostPlayer;

        if (checkWin(row, col)) {
            gameStatus = "FINISHED";
            winner = player;
        } else if (isBoardFull()) {
            gameStatus = "FINISHED";
        }

        return true;
    }

    /**
     * 获取当前应该落子的 AI 信息
     * @return 如果当前轮到 AI，返回 {agentType, modelPath, displayName}；否则返回 null
     */
    public Map<String, String> getCurrentAiInfo() {
        if (!aiMode) return null;

        if (aiVsAi) {
            // AI vs AI 模式：两人都是 AI
            if (currentPlayer.equals(hostPlayer)) {
                Map<String, String> info = new HashMap<>();
                info.put("agentType", ai1AgentType);
                info.put("modelPath", ai1ModelPath != null ? ai1ModelPath : "");
                info.put("displayName", ai1DisplayName);
                return info;
            } else if (currentPlayer.equals(guestPlayer)) {
                Map<String, String> info = new HashMap<>();
                info.put("agentType", ai2AgentType);
                info.put("modelPath", ai2ModelPath != null ? ai2ModelPath : "");
                info.put("displayName", ai2DisplayName);
                return info;
            }
        } else {
            // 人机对战模式：guestPlayer 是 AI
            if (currentPlayer.equals(guestPlayer)) {
                Map<String, String> info = new HashMap<>();
                info.put("agentType", aiAgentType);
                info.put("modelPath", aiModelPath != null ? aiModelPath : "");
                info.put("displayName", aiDisplayName);
                return info;
            }
        }
        return null;
    }

    /**
     * 判断指定玩家是否是 AI
     */
    public boolean isAiPlayer(String playerName) {
        if (playerName == null) return false;
        return playerName.startsWith("AI:");
    }

    /**
     * 判断当前是否轮到 AI
     */
    public boolean isAiTurn() {
        return getCurrentAiInfo() != null;
    }

    /**
     * 获取当前落子的颜色编号 (1=黑, 2=白)
     */
    public int getCurrentPieceColor() {
        return currentPlayer.equals(hostPlayer) ? 1 : 2;
    }

    private boolean checkWin(int row, int col) {
        int piece = board[row][col];
        if (piece == 0) return false;

        int[][] directions = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

        for (int[] dir : directions) {
            int count = 1;
            for (int i = 1; i < 5; i++) {
                int newRow = row + dir[0] * i;
                int newCol = col + dir[1] * i;
                if (newRow >= 0 && newRow < boardSize && newCol >= 0 && newCol < boardSize
                    && board[newRow][newCol] == piece) {
                    count++;
                } else {
                    break;
                }
            }
            for (int i = 1; i < 5; i++) {
                int newRow = row - dir[0] * i;
                int newCol = col - dir[1] * i;
                if (newRow >= 0 && newRow < boardSize && newCol >= 0 && newCol < boardSize
                    && board[newRow][newCol] == piece) {
                    count++;
                } else {
                    break;
                }
            }
            if (count >= 5) return true;
        }
        return false;
    }

    private boolean isBoardFull() {
        for (int i = 0; i < boardSize; i++) {
            for (int j = 0; j < boardSize; j++) {
                if (board[i][j] == 0) return false;
            }
        }
        return true;
    }
}
