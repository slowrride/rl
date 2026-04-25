package com.wxy.fiveinarow.controller;

import com.wxy.fiveinarow.entity.UserEntity;
import com.wxy.fiveinarow.entity.GameHistory;
import com.wxy.fiveinarow.handler.GameWebSocketHandler;
import com.wxy.fiveinarow.model.GameRoom;
import com.wxy.fiveinarow.model.User;
import com.wxy.fiveinarow.service.AiService;
import com.wxy.fiveinarow.service.GameService;
import com.wxy.fiveinarow.service.UserService;
import com.wxy.fiveinarow.service.GameHistoryService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.*;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Controller
public class GameController {

    @Autowired
    private GameWebSocketHandler webSocketHandler;
    
    @Autowired
    private UserService userService;
    
    @Autowired
    private GameHistoryService gameHistoryService;

    @Autowired
    private AiService aiService;

    @GetMapping("/")
    public String index() {
        return "index";
    }

    @GetMapping("/game")
    public String game() {
        return "game";
    }

    @GetMapping("/ai-battle")
    public String aiBattle() {
        return "ai-battle";
    }
    
    @GetMapping("/leaderboard")
    public String leaderboard(Model model) {
        model.addAttribute("usersByRating", userService.getLeaderboardByRating());
        model.addAttribute("usersByWinRate", userService.getLeaderboardByWinRate());
        model.addAttribute("usersByWins", userService.getLeaderboardByWins());
        return "leaderboard";
    }
    
    @GetMapping("/api/rooms")
    @ResponseBody
    public List<GameRoom> getRooms() {
        return webSocketHandler.getGameService().getAllRooms();
    }

    @GetMapping("/api/users")
    @ResponseBody
    public List<User> getOnlineUsers() {
        return webSocketHandler.getGameService().getOnlineUsers();
    }
    
    @GetMapping("/api/leaderboard")
    @ResponseBody
    public Map<String, List<UserEntity>> getLeaderboard() {
        Map<String, List<UserEntity>> result = new HashMap<>();
        result.put("byRating", userService.getLeaderboardByRating());
        result.put("byWinRate", userService.getLeaderboardByWinRate());
        result.put("byWins", userService.getLeaderboardByWins());
        return result;
    }
    
    @GetMapping("/api/game-history/{username}")
    @ResponseBody
    public List<GameHistory> getGameHistory(@PathVariable String username) {
        return gameHistoryService.getUserGameHistory(username);
    }

    @GetMapping("/api/room/{roomId}")
    @ResponseBody
    public GameRoom getRoom(@PathVariable String roomId) {
        return webSocketHandler.getGameService().getRoom(roomId);
    }

    /**
     * 获取可用的 AI 智能体列表
     */
    @GetMapping("/api/ai/agents")
    @ResponseBody
    public ResponseEntity<?> getAiAgents() {
        List<Map<String, Object>> agents = aiService.getAvailableAgents();
        boolean available = aiService.isAiAvailable();
        Map<String, Object> result = new HashMap<>();
        result.put("available", available);
        result.put("agents", agents);
        return ResponseEntity.ok(result);
    }
    
    @PostMapping("/api/register")
    @ResponseBody
    public ResponseEntity<?> register(@RequestBody Map<String, String> request) {
        try {
            String username = request.get("username");
            String password = request.get("password");
            
            if (username == null || password == null || username.trim().isEmpty() || password.trim().isEmpty()) {
                return ResponseEntity.badRequest().body("用户名和密码不能为空");
            }
            
            UserEntity user = userService.register(username, password);
            return ResponseEntity.ok(user);
        } catch (Exception e) {
            return ResponseEntity.badRequest().body(e.getMessage());
        }
    }
}
