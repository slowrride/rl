package com.wxy.fiveinarow.entity;

import jakarta.persistence.*;
import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.time.LocalDateTime;

@Entity
@Table(name = "game_history")
@Data
@NoArgsConstructor
@AllArgsConstructor
public class GameHistory {
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;
    
    private String roomId;
    
    @Column(name = "host_player")
    private String hostPlayer;
    
    @Column(name = "guest_player")
    private String guestPlayer;
    
    private String winner;
    
    @Column(name = "game_status")
    private String gameStatus;
    
    @Column(name = "total_moves", columnDefinition = "INT DEFAULT 0")
    private int totalMoves;

    @Column(name = "game_duration")
    private Long gameDuration;

    @Column(name = "started_at")
    private LocalDateTime startedAt;

    @Column(name = "ended_at")
    private LocalDateTime endedAt;
    
    @PrePersist
    protected void onCreate() {
        startedAt = LocalDateTime.now();
        endedAt = LocalDateTime.now();
    }
}
