package com.wxy.fiveinarow.service;

import com.wxy.fiveinarow.entity.UserEntity;
import com.wxy.fiveinarow.model.GameRoom;
import com.wxy.fiveinarow.model.User;
import com.wxy.fiveinarow.repository.UserRepository;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

@Service
public class GameService {
    private final Map<String, User> onlineUsers = new ConcurrentHashMap<>();
    private final Map<String, GameRoom> rooms = new ConcurrentHashMap<>();
    private final Map<String, String> userRoomMap = new ConcurrentHashMap<>();
    
    @Autowired
    private UserRepository userRepository;
    
    @Autowired
    private GameHistoryService gameHistoryService;

    @Autowired
    private AiService aiService;

    public User createOrLoginUser(String username, String sessionId) {
        UserEntity userEntity = userRepository.findByUsername(username).orElse(null);
        
        final UserEntity finalUserEntity;
        if (userEntity == null) {
            UserEntity newUser = new UserEntity();
            newUser.setUsername(username);
            newUser.setPassword(""); // 简化版本，不需要密码
            newUser.setTotalGames(0);
            newUser.setWins(0);
            newUser.setLosses(0);
            newUser.setDraws(0);
            newUser.setWinRate(0.0);
            newUser.setRating(1000);
            newUser.setUserRank(0);
            finalUserEntity = userRepository.save(newUser);
        } else {
            finalUserEntity = userEntity;
        }
        
        User user = onlineUsers.computeIfAbsent(username, k -> {
            User newUser = new User();
            newUser.setUsername(k);
            newUser.setSessionId(sessionId);
            newUser.setWins(finalUserEntity.getWins());
            newUser.setLosses(finalUserEntity.getLosses());
            newUser.setDraws(finalUserEntity.getDraws());
            newUser.setRating(finalUserEntity.getRating());
            return newUser;
        });
        
        user.setSessionId(sessionId);
        return user;
    }

    public void logoutUser(String username) {
        String roomId = userRoomMap.get(username);
        if (roomId != null) {
            leaveRoom(username, roomId);
        }
        onlineUsers.remove(username);
    }

    public GameRoom createRoom(String hostUsername, String roomName) {
        String roomId = "room_" + System.currentTimeMillis();
        GameRoom room = new GameRoom(roomId, roomName, hostUsername);
        rooms.put(roomId, room);
        userRoomMap.put(hostUsername, roomId);

        gameHistoryService.createGameRecord(roomId, hostUsername, null);

        return room;
    }

    /**
     * 创建人机对战房间
     */
    public GameRoom createAiRoom(String hostUsername, String roomName,
                                  String aiAgentType, String aiModelPath, String aiDisplayName) {
        String roomId = "room_" + System.currentTimeMillis();
        GameRoom room = GameRoom.createAiRoom(roomId, roomName, hostUsername,
                aiAgentType, aiModelPath, aiDisplayName);
        rooms.put(roomId, room);
        userRoomMap.put(hostUsername, roomId);

        // AI 不是真实用户，guestPlayer 传 null 避免外键约束冲突
        gameHistoryService.createGameRecord(roomId, hostUsername, null);

        return room;
    }

    /**
     * 创建 AI vs AI 观战房间
     */
    public GameRoom createAiVsAiRoom(String roomName,
                                      String ai1Type, String ai1Model, String ai1Name,
                                      String ai2Type, String ai2Model, String ai2Name,
                                      int moveDelayMs) {
        String roomId = "room_" + System.currentTimeMillis();
        GameRoom room = GameRoom.createAiVsAiRoom(roomId, roomName,
                ai1Type, ai1Model, ai1Name,
                ai2Type, ai2Model, ai2Name,
                moveDelayMs);
        rooms.put(roomId, room);
        // AI vs AI 没有人类玩家加入 userRoomMap

        // AI vs AI 模式双方都是 AI，不创建数据库记录（外键约束要求玩家必须是真实用户）
        // 如果需要记录，可以后续为 AI 玩家创建虚拟用户

        return room;
    }

    public GameRoom joinRoom(String roomId, String playerName) {
        GameRoom room = rooms.get(roomId);
        if (room != null && room.joinRoom(playerName)) {
            userRoomMap.put(playerName, roomId);

            // 更新game_history记录
            List<com.wxy.fiveinarow.entity.GameHistory> histories =
                gameHistoryService.getGameHistoryByRoomId(roomId);
            if (!histories.isEmpty()) {
                com.wxy.fiveinarow.entity.GameHistory history = histories.get(histories.size() - 1);
                history.setGuestPlayer(playerName);
                history.setGameStatus("PLAYING");
                gameHistoryService.saveGameHistory(history);
            }

            return room;
        }
        return null;
    }

    public boolean leaveRoom(String playerName, String roomId) {
        GameRoom room = rooms.get(roomId);
        if (room != null) {
            if (playerName.equals(room.getHostPlayer())) {
                gameHistoryService.endGame(roomId, room.getGuestPlayer(), 0);
                rooms.remove(roomId);
                userRoomMap.remove(room.getHostPlayer());
                if (room.getGuestPlayer() != null && !room.isAiPlayer(room.getGuestPlayer())) {
                    userRoomMap.remove(room.getGuestPlayer());
                }
                return true;
            } else if (playerName.equals(room.getGuestPlayer())) {
                room.setGuestPlayer(null);
                if ("PLAYING".equals(room.getGameStatus())) {
                    room.setGameStatus("FINISHED");
                    room.setWinner(room.getHostPlayer());
                    
                    int totalMoves = countTotalMoves(room.getBoard());
                    gameHistoryService.endGame(roomId, room.getHostPlayer(), totalMoves);
                }
                userRoomMap.remove(playerName);
                return true;
            }
        }
        return false;
    }

    private int countTotalMoves(int[][] board) {
        int count = 0;
        for (int[] row : board) {
            for (int cell : row) {
                if (cell != 0) count++;
            }
        }
        return count;
    }

    public GameRoom getRoom(String roomId) {
        return rooms.get(roomId);
    }

    public List<GameRoom> getAllRooms() {
        return new ArrayList<>(rooms.values());
    }

    public GameRoom getUserRoom(String username) {
        String roomId = userRoomMap.get(username);
        return roomId != null ? rooms.get(roomId) : null;
    }

    public boolean makeMove(String roomId, int row, int col, String player) {
        GameRoom room = rooms.get(roomId);
        if (room != null) {
            boolean success = room.makeMove(row, col, player);
            if (success && "FINISHED".equals(room.getGameStatus())) {
                updatePlayerStats(room);
            }
            return success;
        }
        return false;
    }

    /**
     * 执行 AI 落子
     * @return AI 落子信息 {row, col, agentType, thinkingTimeMs}，如果失败返回 null
     */
    public Map<String, Object> executeAiMove(String roomId) {
        GameRoom room = rooms.get(roomId);
        if (room == null || !room.isAiTurn()) {
            return null;
        }

        Map<String, String> aiInfo = room.getCurrentAiInfo();
        if (aiInfo == null) return null;

        try {
            int currentPlayerPiece = room.getCurrentPieceColor();
            Map<String, Object> aiMove = aiService.requestAiMove(
                    room.getBoard(),
                    currentPlayerPiece,
                    aiInfo.get("agentType"),
                    aiInfo.get("modelPath")
            );

            int row = (int) aiMove.get("row");
            int col = (int) aiMove.get("col");
            String aiPlayerName = room.getCurrentPlayer();

            boolean success = room.makeMove(row, col, aiPlayerName);
            if (success) {
                if ("FINISHED".equals(room.getGameStatus())) {
                    updatePlayerStats(room);
                }
                Map<String, Object> result = new HashMap<>();
                result.put("row", row);
                result.put("col", col);
                result.put("agentType", aiInfo.get("agentType"));
                result.put("displayName", aiInfo.get("displayName"));
                result.put("thinkingTimeMs", aiMove.get("thinking_time_ms"));
                return result;
            }
        } catch (Exception e) {
            System.err.println("AI 落子失败: " + e.getMessage());
        }
        return null;
    }

    private void updatePlayerStats(GameRoom room) {
        if ("FINISHED".equals(room.getGameStatus()) && room.getWinner() != null) {
            int totalMoves = countTotalMoves(room.getBoard());
            gameHistoryService.endGame(room.getRoomId(), room.getWinner(), totalMoves);
        }
    }

    public User getUser(String username) {
        return onlineUsers.get(username);
    }

    public List<User> getOnlineUsers() {
        return new ArrayList<>(onlineUsers.values());
    }
}
