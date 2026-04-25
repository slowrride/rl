package com.wxy.fiveinarow.repository;

import com.wxy.fiveinarow.entity.UserEntity;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.Query;
import org.springframework.stereotype.Repository;

import java.util.List;
import java.util.Optional;

@Repository
public interface UserRepository extends JpaRepository<UserEntity, Long> {
    
    Optional<UserEntity> findByUsername(String username);
    
    boolean existsByUsername(String username);
    
    @Query("SELECT u FROM UserEntity u WHERE u.username = ?1 AND u.password = ?2")
    Optional<UserEntity> findByUsernameAndPassword(String username, String password);
    
    @Query("SELECT u FROM UserEntity u ORDER BY u.rating DESC")
    List<UserEntity> findAllOrderByRatingDesc();
    
    @Query("SELECT u FROM UserEntity u ORDER BY u.winRate DESC")
    List<UserEntity> findAllOrderByWinRateDesc();
    
    @Query("SELECT u FROM UserEntity u ORDER BY u.wins DESC")
    List<UserEntity> findAllOrderByWinsDesc();
}
