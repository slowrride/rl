package com.wxy.fiveinarow.service;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.*;

/**
 * AI 服务 - 调用 Python FastAPI 推理服务
 */
@Service
public class AiService {

    @Value("${ai.service.url:http://localhost:8000}")
    private String aiServiceUrl;

    @Value("${ai.service.enabled:true}")
    private boolean aiEnabled;

    private final HttpClient httpClient;
    private final ObjectMapper objectMapper;

    // 缓存可用的 AI 列表
    private List<Map<String, Object>> cachedAgents = null;
    private long cacheTime = 0;
    private static final long CACHE_TTL = 60000; // 1分钟缓存

    public AiService() {
        this.httpClient = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(5))
                .build();
        this.objectMapper = new ObjectMapper();
    }

    /**
     * 检查 AI 服务是否可用
     */
    public boolean isAiAvailable() {
        if (!aiEnabled) return false;
        try {
            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(aiServiceUrl + "/"))
                    .timeout(Duration.ofSeconds(3))
                    .GET()
                    .build();
            HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
            return response.statusCode() == 200;
        } catch (Exception e) {
            return false;
        }
    }

    /**
     * 获取可用的 AI 列表
     */
    public List<Map<String, Object>> getAvailableAgents() {
        if (cachedAgents != null && System.currentTimeMillis() - cacheTime < CACHE_TTL) {
            return cachedAgents;
        }
        try {
            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(aiServiceUrl + "/api/agents"))
                    .timeout(Duration.ofSeconds(5))
                    .GET()
                    .build();
            HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());
            if (response.statusCode() == 200) {
                JsonNode root = objectMapper.readTree(response.body());
                List<Map<String, Object>> agents = new ArrayList<>();
                for (JsonNode agent : root) {
                    Map<String, Object> info = new HashMap<>();
                    info.put("agent_type", agent.get("agent_type").asText());
                    info.put("display_name", agent.get("display_name").asText());
                    info.put("description", agent.get("description").asText());
                    List<String> models = new ArrayList<>();
                    for (JsonNode m : agent.get("available_models")) {
                        models.add(m.asText());
                    }
                    info.put("available_models", models);
                    agents.add(info);
                }
                cachedAgents = agents;
                cacheTime = System.currentTimeMillis();
                return agents;
            }
        } catch (Exception e) {
            System.err.println("获取 AI 列表失败: " + e.getMessage());
        }
        // 返回默认列表
        List<Map<String, Object>> defaults = new ArrayList<>();
        addDefaultAgent(defaults, "dueling_dqn", "Dueling DQN", "Dueling DQN + 优先经验回放");
        addDefaultAgent(defaults, "ppo", "PPO", "近端策略优化");
        addDefaultAgent(defaults, "dqn", "DQN", "Double DQN");
        addDefaultAgent(defaults, "greedy", "Greedy", "启发式贪心");
        addDefaultAgent(defaults, "random", "Random", "随机落子");
        return defaults;
    }

    private void addDefaultAgent(List<Map<String, Object>> list, String type, String name, String desc) {
        Map<String, Object> info = new HashMap<>();
        info.put("agent_type", type);
        info.put("display_name", name);
        info.put("description", desc);
        info.put("available_models", Collections.emptyList());
        list.add(info);
    }

    /**
     * 请求 AI 落子
     * @param board 当前棋盘 (15x15, 0=空, 1=黑, 2=白)
     * @param currentPlayer 当前玩家 (1=黑/先手, 2=白/后手)
     * @param agentType AI 类型
     * @param modelPath 可选的模型路径
     * @return {row, col, action, thinking_time_ms}
     */
    public Map<String, Object> requestAiMove(int[][] board, int currentPlayer, String agentType, String modelPath) {
        try {
            // 构造请求 JSON
            ObjectNode requestBody = objectMapper.createObjectNode();
            ArrayNode boardArray = objectMapper.createArrayNode();
            for (int[] row : board) {
                ArrayNode rowArray = objectMapper.createArrayNode();
                for (int cell : row) {
                    rowArray.add(cell);
                }
                boardArray.add(rowArray);
            }
            requestBody.set("board", boardArray);
            requestBody.put("current_player", currentPlayer);
            requestBody.put("agent_type", agentType);
            if (modelPath != null && !modelPath.isEmpty()) {
                requestBody.put("model_path", modelPath);
            }

            String jsonBody = objectMapper.writeValueAsString(requestBody);

            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(aiServiceUrl + "/api/move"))
                    .timeout(Duration.ofSeconds(30))
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(jsonBody))
                    .build();

            HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());

            if (response.statusCode() == 200) {
                JsonNode result = objectMapper.readTree(response.body());
                Map<String, Object> move = new HashMap<>();
                move.put("row", result.get("row").asInt());
                move.put("col", result.get("col").asInt());
                move.put("action", result.get("action").asInt());
                move.put("agent_type", result.get("agent_type").asText());
                move.put("thinking_time_ms", result.get("thinking_time_ms").asDouble());
                return move;
            } else {
                throw new RuntimeException("AI 服务返回错误: " + response.statusCode());
            }
        } catch (Exception e) {
            throw new RuntimeException("AI 推理失败: " + e.getMessage(), e);
        }
    }
}
