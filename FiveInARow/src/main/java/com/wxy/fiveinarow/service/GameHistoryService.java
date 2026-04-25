package com.wxy.fiveinarow.service;

import com.wxy.fiveinarow.entity.GameHistory;
import com.wxy.fiveinarow.repository.GameHistoryRepository;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.LocalDateTime;
import java.util.List;

@Service
public class GameHistoryService {
    
    @Autowired
    private GameHistoryRepository gameHistoryRepository;
    
    @Autowired
    private UserService userService;
    
    @Transactional
    public GameHistory createGameRecord(String roomId, String hostPlayer, String guestPlayer) {
        GameHistory history = new GameHistory();
        history.setRoomId(roomId);
        history.setHostPlayer(hostPlayer);
        history.setGuestPlayer(guestPlayer);
        history.setGameStatus("WAITING"); // 初始状态为等待
        history.setStartedAt(LocalDateTime.now());
        return gameHistoryRepository.save(history);
    }

    @Transactional
    public GameHistory saveGameHistory(GameHistory history) {
        return gameHistoryRepository.save(history);
    }

    @Transactional
    public void updateGameStatus(String roomId, String gameStatus) {
        List<GameHistory> histories = gameHistoryRepository.findByRoomId(roomId);
        if (!histories.isEmpty()) {
            GameHistory history = histories.get(histories.size() - 1);
            history.setGameStatus(gameStatus);
            gameHistoryRepository.save(history);
        }
    }
    
    @Transactional
    public void endGame(String roomId, String winner, int totalMoves) {
        List<GameHistory> histories = gameHistoryRepository.findByRoomId(roomId);
        if (!histories.isEmpty()) {
            GameHistory history = histories.get(histories.size() - 1);
            history.setWinner(winner);
            history.setGameStatus("FINISHED");
            history.setTotalMoves(totalMoves);
            history.setEndedAt(LocalDateTime.now());
            history.setGameDuration(java.time.Duration.between(history.getStartedAt(), history.getEndedAt()).getSeconds());
            
            gameHistoryRepository.save(history);
            
            // 更新玩家统计（跳过 AI 玩家）
            if (winner != null && !isAiPlayer(winner)) {
                String loser = winner.equals(history.getHostPlayer()) ? 
                    history.getGuestPlayer() : history.getHostPlayer();
                
                userService.updateGameStats(winner, true, false);
                if (loser != null && !isAiPlayer(loser)) {
                    userService.updateGameStats(loser, false, false);
                }
            }
        }
    }
    
    private boolean isAiPlayer(String playerName) {
        return playerName != null && playerName.startsWith("AI:");
    }
    
    public List<GameHistory> getUserGameHistory(String username) {
        return gameHistoryRepository.findRecentGamesByUsername(username);
    }

    public List<GameHistory> getGameHistoryByRoomId(String roomId) {
        return gameHistoryRepository.findByRoomId(roomId);
    }
    
    public List<GameHistory> getRecentGames(int limit) {
        List<GameHistory> all = (List<GameHistory>) gameHistoryRepository.findAll();
        return all.stream()
            .sorted((a, b) -> b.getStartedAt().compareTo(a.getStartedAt()))
            .limit(limit)
            .toList();
    }
}
