package com.wxy.fiveinarow.model;

import lombok.AllArgsConstructor;
import lombok.Data;
import lombok.NoArgsConstructor;

@Data
@NoArgsConstructor
@AllArgsConstructor
public class Message {
    private String type;
    private String content;
    private String sender;
    private Object data;
}
