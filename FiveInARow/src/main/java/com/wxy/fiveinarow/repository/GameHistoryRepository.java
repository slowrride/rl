package com.wxy.fiveinarow.repository;

import com.wxy.fiveinarow.entity.GameHistory;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.stereotype.Repository;

import java.util.List;

@Repository
public interface GameHistoryRepository extends JpaRepository<GameHistory, Long> {
    
    List<GameHistory> findByRoomId(String roomId);
    
    List<GameHistory> findByHostPlayerOrGuestPlayer(String hostPlayer, String guestPlayer);
    
    @Query("SELECT gh FROM GameHistory gh WHERE gh.hostPlayer = ?1 OR gh.guestPlayer = ?1 ORDER BY gh.startedAt DESC")
    List<GameHistory> findRecentGamesByUsername(String username);
    
    @Query("SELECT COUNT(gh) FROM GameHistory gh WHERE (gh.hostPlayer = ?1 OR gh.guestPlayer = ?1) AND gh.winner = ?1")
    Long countWinsByUsername(String username);
    
    @Query("SELECT COUNT(gh) FROM GameHistory gh WHERE (gh.hostPlayer = ?1 OR gh.guestPlayer = ?1) AND gh.winner IS NOT NULL AND gh.winner != ?1")
    Long countLossesByUsername(String username);
}
