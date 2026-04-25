package com.wxy.fiveinarow.service;

import com.wxy.fiveinarow.entity.UserEntity;
import com.wxy.fiveinarow.repository.UserRepository;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;
import java.util.Optional;

@Service
public class UserService {
    
    @Autowired
    private UserRepository userRepository;
    
    public UserEntity register(String username, String password) {
        if (userRepository.existsByUsername(username)) {
            throw new RuntimeException("用户名已存在");
        }
        
        UserEntity user = new UserEntity();
        user.setUsername(username);
        user.setPassword(password);
        return userRepository.save(user);
    }
    
    public Optional<UserEntity> login(String username, String password) {
        Optional<UserEntity> userOpt = userRepository.findByUsernameAndPassword(username, password);
        userOpt.ifPresent(user -> {
            user.setLastLogin(java.time.LocalDateTime.now());
            userRepository.save(user);
        });
        return userOpt;
    }
    
    public Optional<UserEntity> findByUsername(String username) {
        return userRepository.findByUsername(username);
    }
    
    @Transactional
    public void updateGameStats(String username, boolean isWin, boolean isDraw) {
        Optional<UserEntity> userOpt = userRepository.findByUsername(username);
        if (userOpt.isPresent()) {
            UserEntity user = userOpt.get();
            user.updateStats(isWin, isDraw);
            userRepository.save(user);
        }
    }
    
    public List<UserEntity> getLeaderboardByRating() {
        List<UserEntity> users = userRepository.findAllOrderByRatingDesc();
        updateRankings(users);
        return users;
    }
    
    public List<UserEntity> getLeaderboardByWinRate() {
        return userRepository.findAllOrderByWinRateDesc();
    }
    
    public List<UserEntity> getLeaderboardByWins() {
        return userRepository.findAllOrderByWinsDesc();
    }
    
    private void updateRankings(List<UserEntity> users) {
        for (int i = 0; i < users.size(); i++) {
            users.get(i).setUserRank(i + 1);
            userRepository.save(users.get(i));
        }
    }
    
    public List<UserEntity> getAllUsers() {
        return userRepository.findAll();
    }
}
