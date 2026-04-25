package com.wxy.fiveinarow.model;

import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@NoArgsConstructor
@AllArgsConstructor
public class User {
    private String username;
    private String sessionId;
    private int wins;
    private int losses;
    private int draws;
    private int rating;
}
