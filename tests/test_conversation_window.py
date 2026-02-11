# tests/test_conversation_window.py
"""Tests for conversation memory window.

Covers:
- ConversationTurn model
- AgentState.append_turn / hard cap
- Conversation window injection into working memory
"""
from __future__ import annotations

import unittest

from agent.models.state import AgentState, ConversationTurn


class TestConversationTurnModel(unittest.TestCase):
    """Basic ConversationTurn tests."""

    def test_create_turn(self) -> None:
        turn = ConversationTurn(role="user", content="hello")
        self.assertEqual(turn.role, "user")
        self.assertEqual(turn.content, "hello")
        self.assertTrue(len(turn.timestamp) > 0)

    def test_agent_turn(self) -> None:
        turn = ConversationTurn(role="agent", content="hi back")
        self.assertEqual(turn.role, "agent")


class TestConversationWindowInjection(unittest.TestCase):
    """Test conversation history in AgentState."""

    def _make_state(self) -> AgentState:
        return AgentState(session_id="test-session", owner_id="owner")

    def test_append_turn(self) -> None:
        state = self._make_state()
        state.append_turn("user", "hello")
        state.append_turn("agent", "hi there")
        self.assertEqual(len(state.conversation_history), 2)
        self.assertEqual(state.conversation_history[0].role, "user")
        self.assertEqual(state.conversation_history[1].role, "agent")

    def test_hard_cap_50_turns(self) -> None:
        state = self._make_state()
        for i in range(60):
            state.append_turn("user", f"message {i}")
        self.assertEqual(len(state.conversation_history), 50)
        # Should be the last 50.
        self.assertEqual(state.conversation_history[0].content, "message 10")
        self.assertEqual(state.conversation_history[-1].content, "message 59")

    def test_history_persists_across_cycles(self) -> None:
        state = self._make_state()
        state.append_turn("user", "first")
        state.append_turn("agent", "response")
        state.next_cycle()
        # History should NOT be cleared.
        self.assertEqual(len(state.conversation_history), 2)

    def test_history_serialisable(self) -> None:
        state = self._make_state()
        state.append_turn("user", "test message")
        json_str = state.model_dump_json()
        self.assertIn("conversation_history", json_str)
        self.assertIn("test message", json_str)

    def test_window_slice(self) -> None:
        """Verify window slicing works for context assembly."""
        state = self._make_state()
        for i in range(20):
            state.append_turn("user", f"msg-{i}")

        window_size = 6
        recent = state.conversation_history[-window_size:]
        self.assertEqual(len(recent), 6)
        self.assertEqual(recent[0].content, "msg-14")
        self.assertEqual(recent[-1].content, "msg-19")


if __name__ == "__main__":
    unittest.main()
