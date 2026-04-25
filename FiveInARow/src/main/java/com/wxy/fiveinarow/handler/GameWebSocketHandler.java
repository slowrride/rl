package com.wxy.fiveinarow.handler;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.wxy.fiveinarow.model.GameRoom;
import com.wxy.fiveinarow.model.Message;
import com.wxy.fiveinarow.service.AiService;
import com.wxy.fiveinarow.service.GameService;
import org.springframework.stereotype.Component;
import org.springframework.web.socket.CloseStatus;
import org.springframework.web.socket.TextMessage;
import org.springframework.web.socket.WebSocketSession;
import org.springframework.web.socket.handler.TextWebSocketHandler;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

@Component
public class GameWebSocketHandler extends TextWebSocketHandler {

    private final GameService gameService;
    private final AiService aiService;
    private final ObjectMapper objectMapper;
    private final Map<WebSocketSession, String> sessionUserMap = new ConcurrentHashMap<>();
    private final Map<String, WebSocketSession> userSessionMap = new ConcurrentHashMap<>();
    private final Map<String, String> lastUserSessionId = new ConcurrentHashMap<>();

    public GameWebSocketHandler(GameService gameService, AiService aiService) {
        this.gameService = gameService;
        this.aiService = aiService;
        this.objectMapper = new ObjectMapper();
    }

    public GameService getGameService() {
        return gameService;
    }

    @Override
    public void afterConnectionEstablished(WebSocketSession session) throws Exception {
        System.out.println("WebSocket连接建立: " + session.getId());
    }

    @Override
    protected void handleTextMessage(WebSocketSession session, TextMessage message) throws Exception {
        String payload = message.getPayload();
        Message msg = objectMapper.readValue(payload, Message.class);

        switch (msg.getType()) {
            case "LOGIN":
                handleLogin(session, msg);
                break;
            case "CREATE_ROOM":
                handleCreateRoom(session, msg);
                break;
            case "CREATE_AI_ROOM":
                handleCreateAiRoom(session, msg);
                break;
            case "CREATE_AI_VS_AI_ROOM":
                handleCreateAiVsAiRoom(session, msg);
                break;
            case "JOIN_ROOM":
                handleJoinRoom(session, msg);
                break;
            case "LEAVE_ROOM":
                handleLeaveRoom(session, msg);
                break;
            case "MAKE_MOVE":
                handleMakeMove(session, msg);
                break;
            case "GET_ROOMS":
                handleGetRooms(session);
                break;
            case "GET_ONLINE_USERS":
                handleGetOnlineUsers(session);
                break;
            case "GET_ROOM_INFO":
                handleGetRoomInfo(session, msg);
                break;
            case "CHAT":
                handleChat(session, msg);
                break;
            case "GET_AI_AGENTS":
                handleGetAiAgents(session);
                break;
            default:
                System.out.println("未知的消息类型: " + msg.getType());
        }
    }

    private void handleLogin(WebSocketSession session, Message msg) {
        String username = msg.getContent();
        String currentSessionId = session.getId();
        String lastSessionId = lastUserSessionId.get(username);

        if (lastSessionId != null && !lastSessionId.equals(currentSessionId)) {
            System.out.println("用户 " + username + " 重新连接，旧sessionId: " + lastSessionId + ", 新sessionId: " + currentSessionId);
        } else {
            System.out.println("用户 " + username + " 登录, sessionId: " + currentSessionId);
        }

        sessionUserMap.put(session, username);
        userSessionMap.put(username, session);
        lastUserSessionId.put(username, currentSessionId);

        var user = gameService.createOrLoginUser(username, session.getId());
        broadcastToAll(new Message("USER_JOIN", username, null, user));

        List<GameRoom> rooms = gameService.getAllRooms();
        sendToSession(session, new Message("LOGIN_SUCCESS", username, null, user));
        sendToSession(session, new Message("ROOMS_UPDATE", "", null, rooms));

        // 发送 AI 可用状态
        boolean aiAvailable = aiService.isAiAvailable();
        Map<String, Object> aiStatus = new HashMap<>();
        aiStatus.put("available", aiAvailable);
        sendToSession(session, new Message("AI_STATUS", "", null, aiStatus));
    }

    private void handleCreateRoom(WebSocketSession session, Message msg) {
        String username = sessionUserMap.get(session);
        if (username == null) return;

        Map<String, Object> data = (Map<String, Object>) msg.getData();
        String roomName = data != null ? (String) data.get("roomName") : null;

        if (roomName == null || roomName.trim().isEmpty()) {
            roomName = username + "的房间";
        }

        System.out.println("用户 " + username + " 创建房间: " + roomName);
        GameRoom room = gameService.createRoom(username, roomName);
        broadcastToAll(new Message("ROOM_CREATED", "", null, room));
    }

    /**
     * 创建人机对战房间
     */
    private void handleCreateAiRoom(WebSocketSession session, Message msg) {
        String username = sessionUserMap.get(session);
        if (username == null) return;

        Map<String, Object> data = (Map<String, Object>) msg.getData();
        String roomName = data != null ? (String) data.get("roomName") : null;
        String aiAgentType = (String) data.get("aiAgentType");
        String aiModelPath = data != null ? (String) data.get("aiModelPath") : null;
        String aiDisplayName = data != null ? (String) data.get("aiDisplayName") : null;

        if (roomName == null || roomName.trim().isEmpty()) {
            roomName = username + " vs " + (aiDisplayName != null ? aiDisplayName : aiAgentType);
        }

        System.out.println("用户 " + username + " 创建AI对战房间: " + roomName + " (AI: " + aiAgentType + ")");
        GameRoom room = gameService.createAiRoom(username, roomName, aiAgentType, aiModelPath, aiDisplayName);
        broadcastToAll(new Message("ROOM_CREATED", "", null, room));

        // 人机对战直接开始，发送 GAME_START
        sendToSession(session, new Message("GAME_START", "", null, room));
    }

    /**
     * 创建 AI vs AI 观战房间
     */
    private void handleCreateAiVsAiRoom(WebSocketSession session, Message msg) {
        String username = sessionUserMap.get(session);
        if (username == null) return;

        Map<String, Object> data = (Map<String, Object>) msg.getData();
        String roomName = data != null ? (String) data.get("roomName") : null;
        String ai1Type = (String) data.get("ai1AgentType");
        String ai1Model = data != null ? (String) data.get("ai1ModelPath") : null;
        String ai1Name = data != null ? (String) data.get("ai1DisplayName") : null;
        String ai2Type = (String) data.get("ai2AgentType");
        String ai2Model = data != null ? (String) data.get("ai2ModelPath") : null;
        String ai2Name = data != null ? (String) data.get("ai2DisplayName") : null;
        int moveDelay = data != null && data.get("moveDelayMs") != null ?
                ((Number) data.get("moveDelayMs")).intValue() : 500;

        if (roomName == null || roomName.trim().isEmpty()) {
            String name1 = ai1Name != null ? ai1Name : ai1Type;
            String name2 = ai2Name != null ? ai2Name : ai2Type;
            roomName = name1 + " vs " + name2;
        }

        System.out.println("创建AI vs AI房间: " + roomName + " (" + ai1Type + " vs " + ai2Type + ")");
        GameRoom room = gameService.createAiVsAiRoom(roomName,
                ai1Type, ai1Model, ai1Name,
                ai2Type, ai2Model, ai2Name,
                moveDelay);

        broadcastToAll(new Message("ROOM_CREATED", "", null, room));

        // 将创建者加入观战（但不参与游戏）
        userSessionMap.put(room.getRoomId() + "_watcher_" + username, session);
        sendToSession(session, new Message("GAME_START", "", null, room));

        // 立即触发第一手 AI 落子
        triggerAiMove(room.getRoomId());
    }

    private void handleJoinRoom(WebSocketSession session, Message msg) {
        String username = sessionUserMap.get(session);
        if (username == null) {
            System.out.println("ERROR: username is null in handleJoinRoom");
            return;
        }

        Map<String, Object> data = (Map<String, Object>) msg.getData();
        String roomId = (String) data.get("roomId");

        System.out.println("用户 " + username + " 尝试加入房间 " + roomId);
        GameRoom room = gameService.joinRoom(roomId, username);
        if (room != null) {
            System.out.println("用户 " + username + " 成功加入房间 " + roomId);
            broadcastToAll(new Message("ROOM_JOINED", username, null, room));
            sendToRoom(roomId, new Message("GAME_START", "", null, room));
        } else {
            System.out.println("用户 " + username + " 加入房间 " + roomId + " 失败");
        }
    }

    private void handleLeaveRoom(WebSocketSession session, Message msg) {
        String username = sessionUserMap.get(session);
        if (username == null) return;

        Map<String, Object> data = (Map<String, Object>) msg.getData();
        String roomId = (String) data.get("roomId");

        boolean success = gameService.leaveRoom(username, roomId);
        if (success) {
            broadcastToAll(new Message("ROOM_LEFT", username, null, roomId));
        }
    }

    private void handleMakeMove(WebSocketSession session, Message msg) {
        String username = sessionUserMap.get(session);
        if (username == null) return;

        Map<String, Object> data = (Map<String, Object>) msg.getData();
        String roomId = (String) data.get("roomId");
        Integer row = ((Number) data.get("row")).intValue();
        Integer col = ((Number) data.get("col")).intValue();

        boolean success = gameService.makeMove(roomId, row, col, username);
        if (success) {
            GameRoom room = gameService.getRoom(roomId);
            sendToRoom(roomId, new Message("MOVE_MADE", username, null, room));

            if ("FINISHED".equals(room.getGameStatus())) {
                broadcastToAll(new Message("GAME_OVER", room.getWinner(), null, room));
            } else if (room.isAiTurn()) {
                // 人类落子后，轮到 AI
                triggerAiMove(roomId);
            }
        }
    }

    /**
     * 触发 AI 落子（异步延迟执行）
     */
    private void triggerAiMove(String roomId) {
        GameRoom room = gameService.getRoom(roomId);
        if (room == null || !room.isAiTurn()) return;

        // 人机对战模式下减少延迟（仅 AI vs AI 需要观赏延迟）
        int delay = room.isAiVsAi() ? room.getAiMoveDelayMs() : 100;

        new Thread(() -> {
            try {
                Thread.sleep(delay);
                GameRoom currentRoom = gameService.getRoom(roomId);
                if (currentRoom == null || !"PLAYING".equals(currentRoom.getGameStatus())) return;
                if (!currentRoom.isAiTurn()) return;

                Map<String, Object> aiResult = gameService.executeAiMove(roomId);
                if (aiResult != null) {
                    GameRoom updatedRoom = gameService.getRoom(roomId);
                    sendToRoom(roomId, new Message("MOVE_MADE", "AI", null, updatedRoom));

                    if ("FINISHED".equals(updatedRoom.getGameStatus())) {
                        broadcastToAll(new Message("GAME_OVER", updatedRoom.getWinner(), null, updatedRoom));
                    } else if (updatedRoom.isAiTurn()) {
                        // AI vs AI 模式继续下一手
                        triggerAiMove(roomId);
                    }
                } else {
                    System.err.println("AI 落子失败，roomId: " + roomId);
                    // AI 失败时通知前端，不要让游戏卡住
                    GameRoom failedRoom = gameService.getRoom(roomId);
                    if (failedRoom != null) {
                        sendToRoom(roomId, new Message("AI_MOVE_FAILED", "", null, null));
                    }
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } catch (Exception e) {
                System.err.println("AI 落子异常: " + e.getMessage());
                GameRoom failedRoom = gameService.getRoom(roomId);
                if (failedRoom != null) {
                    sendToRoom(roomId, new Message("AI_MOVE_FAILED", "", null, null));
                }
            }
        }).start();
    }

    private void handleGetRooms(WebSocketSession session) {
        List<GameRoom> rooms = gameService.getAllRooms();
        sendToSession(session, new Message("ROOMS_UPDATE", "", null, rooms));
    }

    private void handleGetOnlineUsers(WebSocketSession session) {
        List<com.wxy.fiveinarow.model.User> users = gameService.getOnlineUsers();
        sendToSession(session, new Message("ONLINE_USERS", "", null, users));
    }

    private void handleChat(WebSocketSession session, Message msg) {
        String username = sessionUserMap.get(session);
        if (username == null) return;

        Map<String, Object> chatData = new HashMap<>();
        chatData.put("sender", username);
        chatData.put("message", msg.getContent());
        chatData.put("timestamp", System.currentTimeMillis());

        GameRoom room = gameService.getUserRoom(username);
        if (room != null) {
            sendToRoom(room.getRoomId(), new Message("CHAT_MESSAGE", username, null, chatData));
        }
    }

    private void handleGetRoomInfo(WebSocketSession session, Message msg) {
        Map<String, Object> data = (Map<String, Object>) msg.getData();
        String roomId = (String) data.get("roomId");
        
        GameRoom room = gameService.getRoom(roomId);
        if (room != null) {
            sendToSession(session, new Message("ROOM_INFO", "", null, room));
        }
    }

    /**
     * 获取可用的 AI 列表
     */
    private void handleGetAiAgents(WebSocketSession session) {
        List<Map<String, Object>> agents = aiService.getAvailableAgents();
        boolean available = aiService.isAiAvailable();
        Map<String, Object> data = new HashMap<>();
        data.put("available", available);
        data.put("agents", agents);
        sendToSession(session, new Message("AI_AGENTS_LIST", "", null, data));
    }

    @Override
    public void afterConnectionClosed(WebSocketSession session, CloseStatus status) throws Exception {
        String username = sessionUserMap.remove(session);
        if (username != null) {
            String currentSessionId = session.getId();
            String lastSessionId = lastUserSessionId.get(username);

            System.out.println("WebSocket连接关闭: " + currentSessionId + ", 用户: " + username + ", lastSessionId: " + lastSessionId);

            if (currentSessionId.equals(lastSessionId)) {
                System.out.println("这是用户的最后一个session，等待可能的重新连接...");
                userSessionMap.remove(username);

                new Thread(() -> {
                    try {
                        Thread.sleep(5000);
                        String currentLastSession = lastUserSessionId.get(username);
                        if (currentLastSession == null || currentLastSession.equals(currentSessionId)) {
                            lastUserSessionId.remove(username);
                            gameService.logoutUser(username);
                            System.out.println("用户 " + username + " 超时未重连，执行登出");
                            broadcastToAll(new Message("USER_LEAVE", username, null, username));
                        } else {
                            System.out.println("用户 " + username + " 已重新连接，不执行登出");
                        }
                    } catch (InterruptedException e) {
                        e.printStackTrace();
                    }
                }).start();
            } else {
                System.out.println("旧session关闭，用户仍在线 (当前session: " + lastSessionId + ")");
            }
        } else {
            System.out.println("WebSocket连接关闭: " + session.getId());
        }
    }

    private void sendToSession(WebSocketSession session, Message message) {
        try {
            if (session.isOpen()) {
                session.sendMessage(new TextMessage(objectMapper.writeValueAsString(message)));
            }
        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    private void sendToRoom(String roomId, Message message) {
        GameRoom room = gameService.getRoom(roomId);
        if (room != null) {
            // 发给人类玩家
            if (!room.isAiPlayer(room.getHostPlayer())) {
                WebSocketSession hostSession = userSessionMap.get(room.getHostPlayer());
                if (hostSession != null) sendToSession(hostSession, message);
            }
            if (room.getGuestPlayer() != null && !room.isAiPlayer(room.getGuestPlayer())) {
                WebSocketSession guestSession = userSessionMap.get(room.getGuestPlayer());
                if (guestSession != null) sendToSession(guestSession, message);
            }
            // AI vs AI 模式：发给所有旁观者
            if (room.isAiVsAi()) {
                // 广播给所有连接（简单实现）
                broadcastToAll(message);
            }
        }
    }

    private void broadcastToAll(Message message) {
        String json = null;
        try {
            json = objectMapper.writeValueAsString(message);
        } catch (Exception e) {
            e.printStackTrace();
            return;
        }

        for (WebSocketSession session : sessionUserMap.keySet()) {
            try {
                if (session.isOpen()) {
                    session.sendMessage(new TextMessage(json));
                }
            } catch (Exception e) {
                e.printStackTrace();
            }
        }
    }
}
