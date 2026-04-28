package com.wxy.fiveinarow.model;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GameRoomTests {

    @Test
    void aiVsAiRoomShouldUseDistinctInternalPlayerIdsForSameDisplayName() {
        GameRoom room = GameRoom.createAiVsAiRoom(
            "room-1",
            "DQN vs DQN",
            "dqn",
            null,
            "DQN",
            "dqn",
            null,
            "DQN",
            300
        );

        assertNotEquals(room.getHostPlayer(), room.getGuestPlayer());
        assertTrue(room.getHostPlayer().startsWith("AI:DQN"));
        assertTrue(room.getGuestPlayer().startsWith("AI:DQN"));
    }

    @Test
    void aiVsAiRoomShouldAlternateBlackAndWhiteMovesEvenForSameModel() {
        GameRoom room = GameRoom.createAiVsAiRoom(
            "room-2",
            "DQN mirror match",
            "dqn",
            null,
            "DQN",
            "dqn",
            null,
            "DQN",
            300
        );

        assertTrue(room.makeMove(7, 7, room.getHostPlayer()));
        assertEquals(1, room.getBoard()[7][7]);
        assertEquals(room.getGuestPlayer(), room.getCurrentPlayer());

        assertTrue(room.makeMove(7, 8, room.getGuestPlayer()));
        assertEquals(2, room.getBoard()[7][8]);
        assertEquals(room.getHostPlayer(), room.getCurrentPlayer());
    }
}
