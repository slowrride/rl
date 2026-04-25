package com.wxy.fiveinarow.entity;

import jakarta.persistence.*;
import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.time.LocalDateTime;

@Entity
@Table(name = "users")
@Data
@NoArgsConstructor
@AllArgsConstructor
public class UserEntity {
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;
    
    @Column(unique = true, nullable = false)
    private String username;
    
    @Column(nullable = false)
    private String password;
    
    @Column(name = "total_games", columnDefinition = "INT DEFAULT 0")
    private int totalGames;

    @Column(name = "wins", columnDefinition = "INT DEFAULT 0")
    private int wins;

    @Column(name = "losses", columnDefinition = "INT DEFAULT 0")
    private int losses;

    @Column(name = "draws", columnDefinition = "INT DEFAULT 0")
    private int draws;

    @Column(name = "win_rate", columnDefinition = "DECIMAL(5,2) DEFAULT 0.00")
    private double winRate;

    @Column(name = "rating", columnDefinition = "INT DEFAULT 1000")
    private int rating;

    @Column(name = "user_rank", columnDefinition = "INT DEFAULT 0")
    private int userRank;
    
    @Column(name = "created_at")
    private LocalDateTime createdAt;
    
    @Column(name = "last_login")
    private LocalDateTime lastLogin;
    
    @PrePersist
    protected void onCreate() {
        createdAt = LocalDateTime.now();
        lastLogin = LocalDateTime.now();
    }
    
    public void updateStats(boolean isWin, boolean isDraw) {
        totalGames++;
        if (isDraw) {
            draws++;
        } else if (isWin) {
            wins++;
            rating += 25;
        } else {
            losses++;
            rating = Math.max(1000, rating - 20);
        }
        
        if (totalGames > 0) {
            winRate = (double) wins / totalGames * 100;
        }
    }
}
