"""Tests for the Duplex Execution Bridge (pure classifier + LiveAgent wiring)."""

import asyncio
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.live import interactions as ia
from freefall.live.agent import DUPLEX_PROMPT_ADDENDUM, LiveAgent
from freefall.live.duplex_bridge import (
    classify_utterance,
    is_conversational_only,
    is_echo_of_agent,
    model_claimed_action,
)

KEY = "synthetic-gemini-key-123"


class FakeSocket:
    def __init__(self):
        self.sent: list[dict] = []
        self.q: asyncio.Queue = asyncio.Queue()
        self.q.put_nowait(json.dumps({"event_type": "interaction.created", "interaction_id": "int_1"}))

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    async def recv(self):
        item = await self.q.get()
        if item is None:
            from websockets.exceptions import ConnectionClosed
            from websockets.frames import Close

            raise ConnectionClosed(Close(1000, ""), None)
        return item


def _connector(sock):
    def _connect(url, **kw):
        class CM:
            async def __aenter__(self):
                return sock

            async def __aexit__(self, *a):
                return None

        return CM()

    return _connect


def _push(sock, *events):
    for ev in events:
        sock.q.put_nowait(json.dumps(ev))


def _results(sock):
    return {e["call_id"]: e["result"] for e in sock.sent if e["event_type"] == "function_result"}


def _agent(
    *,
    model: str = "gemini-live-duplex-1",
    instant_delay: float = 0.02,
    plan_delay: float = 0.05,
    join_window: float = 0.4,
):
    sock = FakeSocket()
    backend = ia.GeminiInteractionsBackend(model, api_key=KEY, connector=_connector(sock))
    started_jobs: list[str] = []
    stop_calls: list[dict] = []
    ran_tools: list[list[str]] = []

    async def live_act(lines):
        ran_tools.append(lines)
        return [f"{lines[-1]} (ok)"]

    @contextmanager
    def live_turn():
        yield True

    s = SimpleNamespace(
        ring=FrameRing(),
        clock=SessionClock(),
        live=None,
        state={"frontmost_app": "Safari"},
        target_app=None,
        platform="macos",
        last_scroll=None,
        acting=False,
        job=None,
        emit=AsyncMock(),
        emit_media=AsyncMock(),
        live_act=live_act,
        live_turn=live_turn,
    )

    async def fake_start(text, **kw):
        started_jobs.append(text)
        return {"task_id": len(started_jobs), "state": "active"}

    async def fake_stop(notify=True):
        stop_calls.append({"notify": notify})
        agent.cancel_tools()
        if s.job is not None and not s.job.done():
            s.job.cancel()
            await asyncio.gather(s.job, return_exceptions=True)

    s.start = AsyncMock(side_effect=fake_start)
    s.stop = AsyncMock(side_effect=fake_stop)

    agent = LiveAgent(
        s,
        backend,
        None,
        None,
        speak=True,
        duplex_instant_delay_s=instant_delay,
        duplex_plan_delay_s=plan_delay,
        duplex_join_window_s=join_window,
    )
    agent._resolve_line = AsyncMock(side_effect=lambda line: (line, None))
    return agent, s, sock, started_jobs, stop_calls, ran_tools


# ---- Pure classifier tests --------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "open Calculator",
        "Open Safari",
        "scroll down",
        "next tab",
        "go back",
    ],
)
def test_classify_instant_commands(text):
    assert classify_utterance(text, app="Safari", platform="macos") == "instant"


@pytest.mark.parametrize(
    "text",
    [
        "open Chrome and search for Serve Funding",
        "Hello, can you hear me? Please open Calculator.",
        "actually put it on the right",
        "click the submit button",
        "type hello world and press enter",
        "draw a circle around the settings icon",
        "show me which button opens settings",
        "What's the weather? Search for it.",
        "Who's that? Google them",
        "Hide the sidebar",
        "Switch tabs",
        "Sign out",
    ],
)
def test_classify_plan_utterances(text):
    assert classify_utterance(text, app="Safari", platform="macos") == "plan"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "[BLANK_AUDIO]",
        "stop",
        "never mind",
        "thanks",
        "thank you",
        "mm-hm",
        "uh huh",
        "okay",
        "can you hear me?",
        "Hello, can you hear me?",
        "what is the weather in Paris?",
        "Hey, what's the weather in Paris right now?",
        "explain photosynthesis",
        "how many planets are there?",
        "actually",
        "actually no",
        "actually never mind",
        "actually thanks",
        "How do I fix this?",
        "Where did you save it?",
        "Did it open?",
        "Hold on, let me check",
        "That doesn't make sense",
        "I have to go to a meeting",
        "Don't click that",
        "Tell me about Open AI",
        "Why did Safari close?",
        "What happens if I click Delete?",
        "what button do I click to open settings?",
    ],
)
def test_classify_non_action_utterances_stay_voice_only(text):
    assert classify_utterance(text, app="Safari", platform="macos") is None


def test_conversational_helper_distinguishes_filler_and_actions():
    assert is_conversational_only("Hey, thanks!") is True
    assert is_conversational_only("Mm-hm, got it.") is True
    assert is_conversational_only("Stop.") is True
    assert is_conversational_only("No, stop") is True
    assert is_conversational_only("Wait a minute") is True
    assert is_conversational_only("Hello, can you hear me? Please open Calculator.") is False


def test_model_claimed_action_matches_narration_not_chat():
    assert model_claimed_action("Yes, I can hear you fine... opening Calculator for you now.") is True
    assert model_claimed_action("Pulling up Spotlight to search for it.") is True
    assert model_claimed_action("I'll open Calculator for you.") is True
    assert model_claimed_action("Let me launch Safari.") is True
    assert model_claimed_action("I've opened Settings.") is True
    assert model_claimed_action("Enabling dark mode now.") is True
    assert model_claimed_action("Sure, it is 18 degrees Celsius and sunny in Paris.") is False
    assert model_claimed_action("It's going to rain later today.") is False
    assert model_claimed_action("I'm going to explain how it works.") is False
    assert model_claimed_action("Try clicking the settings button.") is False
    assert model_claimed_action("I'm not clicking that button.") is False


# ---- LiveAgent duplex bridge integration tests ------------------------------


def test_duplex_connects_with_prompt_addendum():
    async def run():
        agent, _, sock, _, _, _ = _agent()
        await agent.start()
        try:
            assert DUPLEX_PROMPT_ADDENDUM in sock.sent[0]["system_instruction"]
        finally:
            await agent.close()

    asyncio.run(run())


def test_non_duplex_does_not_include_duplex_addendum_or_fallback():
    async def run():
        agent, s, sock, started, _, _ = _agent(model="gemini-live-1")
        await agent.start()
        try:
            assert DUPLEX_PROMPT_ADDENDUM not in sock.sent[0]["system_instruction"]
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "Open Calculator"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.08)
            assert started == []
            s.start.assert_not_awaited()
        finally:
            await agent.close()

    asyncio.run(run())


def test_instant_utterance_without_tool_call_triggers_start():
    async def run():
        agent, s, sock, started, _, _ = _agent(instant_delay=0.02, plan_delay=0.2)
        await agent.start()
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "open Calculator"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.06)
            assert started == ["open Calculator"]
            s.start.assert_awaited_once_with("open Calculator", user=False)
        finally:
            await agent.close()

    asyncio.run(run())


def test_plan_utterance_without_tool_call_triggers_start():
    async def run():
        agent, _, sock, started, _, _ = _agent(instant_delay=0.01, plan_delay=0.03)
        await agent.start()
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {
                    "event_type": "output.transcript.delta",
                    "transcript_id": "u1",
                    "text": "Open Chrome and search for Serve Funding",
                },
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.07)
            assert started == ["Open Chrome and search for Serve Funding"]
        finally:
            await agent.close()

    asyncio.run(run())


def test_tool_call_before_delay_cancels_fallback_without_double_run():
    async def run():
        agent, s, sock, started, _, ran_tools = _agent(instant_delay=0.06, plan_delay=0.08)
        await agent.start()
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "open Calculator"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.015)
            _push(
                sock,
                {
                    "event_type": "function_call",
                    "call_id": "c1",
                    "name": "act",
                    "arguments": {"lines": ['open "Calculator"']},
                },
            )
            await asyncio.sleep(0.09)
            assert ran_tools == [['open "Calculator"']]
            assert started == []
            s.start.assert_not_awaited()
        finally:
            await agent.close()

    asyncio.run(run())


def test_late_tool_call_after_fallback_is_deduped_even_after_chatter():
    async def run():
        agent, _, sock, started, _, ran_tools = _agent(instant_delay=0.02)
        await agent.start()
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "open Calculator"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.05)
            assert started == ["open Calculator"]

            # Same-turn late tool call is deduped.
            _push(
                sock,
                {
                    "event_type": "function_call",
                    "call_id": "late1",
                    "name": "act",
                    "arguments": {"lines": ['open "Calculator"']},
                },
            )
            await asyncio.sleep(0.03)
            assert ran_tools == []
            assert _results(sock)["late1"] == {"ok": True, "note": "already handled by planner"}

            # Follow-up "thanks" should still keep stale late tool call deduped.
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u2", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u2", "text": "Thanks"},
                {"event_type": "output.transcript.stop", "transcript_id": "u2"},
            )
            await asyncio.sleep(0.02)
            _push(
                sock,
                {
                    "event_type": "function_call",
                    "call_id": "late2",
                    "name": "act",
                    "arguments": {"lines": ['open "Calculator"']},
                },
            )
            await asyncio.sleep(0.03)
            assert ran_tools == []
            assert _results(sock)["late2"] == {"ok": True, "note": "already handled by planner"}
        finally:
            await agent.close()

    asyncio.run(run())


def test_backchannel_during_running_job_does_not_stop_job():
    async def run():
        agent, _, sock, started, stop_calls, _ = _agent(instant_delay=0.02, plan_delay=0.02)
        await agent.start()
        release = asyncio.Event()

        async def slow_job():
            await release.wait()

        agent.s.job = asyncio.create_task(slow_job())
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "mm-hm"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.06)
            assert stop_calls == []
            assert started == []
            assert not agent.s.job.done()
        finally:
            release.set()
            await asyncio.gather(agent.s.job, return_exceptions=True)
            await agent.close()

    asyncio.run(run())


def test_new_action_during_running_job_cancels_old_and_starts_new():
    async def run():
        agent, _, sock, started, stop_calls, _ = _agent(instant_delay=0.02, plan_delay=0.02)
        await agent.start()
        never = asyncio.Event()

        async def slow_job():
            await never.wait()

        agent.s.job = asyncio.create_task(slow_job())
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "actually put it on the right"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.07)
            assert stop_calls == [{"notify": False}]
            assert agent.s.job.done()
            assert started == ["actually put it on the right"]
        finally:
            never.set()
            await agent.close()

    asyncio.run(run())


def test_spoken_stop_cancels_pending_fallback_and_calls_stop():
    async def run():
        agent, s, sock, started, stop_calls, _ = _agent(instant_delay=0.1, plan_delay=0.1)
        await agent.start()
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "open Calculator"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.02)
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u2", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u2", "text": "stop"},
                {"event_type": "output.transcript.stop", "transcript_id": "u2"},
            )
            await asyncio.sleep(0.14)
            assert started == []
            assert stop_calls == [{"notify": True}]
            s.start.assert_not_awaited()
        finally:
            await agent.close()

    asyncio.run(run())


def test_layer3_model_claimed_action_triggers_fallback_for_indirect_request():
    async def run():
        agent, _, sock, started, _, _ = _agent(instant_delay=0.02, plan_delay=0.05)
        await agent.start()
        try:
            # "Dark mode please" has no explicit verb in classify_utterance -> relies on Layer 3.
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "Dark mode please"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
                {"event_type": "output.transcript.start", "transcript_id": "m1", "source": "model"},
                {"event_type": "output.transcript.delta", "transcript_id": "m1", "text": "Sure, turning on dark mode..."},
                {"event_type": "output.transcript.stop", "transcript_id": "m1"},
            )
            await asyncio.sleep(0.05)
            assert started == ["Dark mode please"]
        finally:
            await agent.close()

    asyncio.run(run())


def test_mid_sentence_pause_joins_within_window():
    async def run():
        agent, _, sock, started, _, _ = _agent(instant_delay=0.06, plan_delay=0.06, join_window=1.0)
        await agent.start()
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "Open Safari"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.02)
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u2", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u2", "text": "and go to github.com"},
                {"event_type": "output.transcript.stop", "transcript_id": "u2"},
            )
            await asyncio.sleep(0.1)
            assert started == ["Open Safari and go to github.com"]
        finally:
            await agent.close()

    asyncio.run(run())


def test_layer3_zero_delay_fallback_cancelled_when_act_arrives():
    async def run():
        agent, s, sock, started, _, ran_tools = _agent(instant_delay=0.02, plan_delay=0.05)
        await agent.start()
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "Dark mode please"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
                {"event_type": "output.transcript.start", "transcript_id": "m1", "source": "model"},
                {"event_type": "output.transcript.delta", "transcript_id": "m1", "text": "Turning on dark mode..."},
                {"event_type": "output.transcript.stop", "transcript_id": "m1"},
                {
                    "event_type": "function_call",
                    "call_id": "c_layer3",
                    "name": "act",
                    "arguments": {"lines": ['click @"Appearance"']},
                },
            )
            await asyncio.sleep(0.05)
            assert ran_tools == [['click @"Appearance"']]
            assert started == []
            s.start.assert_not_awaited()
        finally:
            await agent.close()

    asyncio.run(run())


def test_failed_start_does_not_poison_dedupe_and_restores_ui_after_stop():
    async def run():
        agent, s, sock, _, stop_calls, ran_tools = _agent(instant_delay=0.02, plan_delay=0.02)
        s.label = AsyncMock()
        s.publish_tasks = AsyncMock()
        s.start = AsyncMock(side_effect=RuntimeError("MissingKey"))
        never = asyncio.Event()

        async def slow_job():
            await never.wait()

        s.job = asyncio.create_task(slow_job())
        await agent.start()
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "open Calculator"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.05)
            assert stop_calls == [{"notify": False}]
            s.label.assert_awaited_with("Listening")
            s.publish_tasks.assert_awaited()

            # Because s.start failed, a subsequent duplex tool call must NOT be swallowed.
            _push(
                sock,
                {
                    "event_type": "function_call",
                    "call_id": "c_after_fail",
                    "name": "act",
                    "arguments": {"lines": ['open "Calculator"']},
                },
            )
            await asyncio.sleep(0.04)
            assert ran_tools == [['open "Calculator"']]
        finally:
            never.set()
            await asyncio.gather(s.job, return_exceptions=True)
            await agent.close()

    asyncio.run(run())


def test_indirect_followup_within_5s_does_not_dedupe_legitimate_tool_call():
    async def run():
        agent, _, sock, started, _, ran_tools = _agent(instant_delay=0.02)
        await agent.start()
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "open Calculator"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.05)
            assert started == ["open Calculator"]

            # Indirect non-conversational follow-up ("no, the blue one") clears chatter-only dedupe window.
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u2", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u2", "text": "no, the blue one"},
                {"event_type": "output.transcript.stop", "transcript_id": "u2"},
            )
            await asyncio.sleep(0.02)
            _push(
                sock,
                {
                    "event_type": "function_call",
                    "call_id": "c_blue",
                    "name": "act",
                    "arguments": {"lines": ['click @"Blue button"']},
                },
            )
            await asyncio.sleep(0.04)
            assert ran_tools == [['click @"Blue button"']]
        finally:
            await agent.close()

    asyncio.run(run())


def test_non_acting_say_tool_does_not_cancel_pending_fallback():
    async def run():
        agent, _, sock, started, _, _ = _agent(instant_delay=0.04)
        await agent.start()
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "open Calculator"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
                {"event_type": "function_call", "call_id": "c_say", "name": "say", "arguments": {"text": "Sure"}},
            )
            await asyncio.sleep(0.07)
            assert started == ["open Calculator"]
        finally:
            await agent.close()

    asyncio.run(run())


def test_noise_and_backchannel_do_not_drop_pending_command():
    async def run():
        agent, _, sock, started, _, _ = _agent(instant_delay=0.04, join_window=0.5)
        await agent.start()
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "Open Safari"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.015)
            # Empty VAD noise burst + backchannel "mm-hm" should not drop Open Safari.
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "n1", "source": "user"},
                {"event_type": "output.transcript.stop", "transcript_id": "n1"},
                {"event_type": "output.transcript.start", "transcript_id": "u2", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u2", "text": "mm-hm"},
                {"event_type": "output.transcript.stop", "transcript_id": "u2"},
            )
            await asyncio.sleep(0.06)
            assert started == ["Open Safari"]
        finally:
            await agent.close()

    asyncio.run(run())


def test_slow_continuation_started_within_join_window_still_merges():
    async def run():
        agent, _, sock, started, _, _ = _agent(instant_delay=0.05, plan_delay=0.04, join_window=0.08)
        await agent.start()
        try:
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u1", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u1", "text": "Open Safari"},
                {"event_type": "output.transcript.stop", "transcript_id": "u1"},
            )
            await asyncio.sleep(0.02)
            # Speech starts well within join_window (0.02 <= 0.08), takes longer (0.12 > 0.08) to finish.
            _push(sock, {"event_type": "output.transcript.start", "transcript_id": "u2", "source": "user"})
            await asyncio.sleep(0.12)
            _push(
                sock,
                {"event_type": "output.transcript.delta", "transcript_id": "u2", "text": "and go to github.com"},
                {"event_type": "output.transcript.stop", "transcript_id": "u2"},
            )
            await asyncio.sleep(0.08)
            assert started == ["Open Safari and go to github.com"]
        finally:
            await agent.close()

    asyncio.run(run())


def test_session_stop_clears_current_even_if_cancelled_mid_stop():
    from freefall.config import Config
    from freefall.server.session import Session

    async def run():
        s = Session(Config())
        t = s.tasks.add("Test task", activate=True)
        s.current = t.id
        release = asyncio.Event()

        async def blocked_job():
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release.wait()

        s.job = asyncio.create_task(blocked_job())
        await asyncio.sleep(0)
        stop_task = asyncio.create_task(s.stop(notify=False))
        await asyncio.sleep(0.01)
        stop_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stop_task
        assert s.current is None
        assert s.stopping is False
        assert t.id in s.stopped
        release.set()
        await asyncio.gather(s.job, return_exceptions=True)

    asyncio.run(run())


def test_is_echo_of_agent_matches_bleed_and_preserves_stop_or_real_commands():
    agent_said = "Sure, opening Calculator for you now."
    assert is_echo_of_agent("opening calculator for you now", agent_said) is True
    assert is_echo_of_agent("opening the calculator for you right now", agent_said) is True
    assert is_echo_of_agent("Open Safari instead", agent_said) is False
    assert is_echo_of_agent("Stop", "Please tell me to stop when ready.") is False
    assert is_echo_of_agent("", agent_said) is False


def test_duplex_drops_self_echo_transcript_during_agent_playback():
    async def run():
        agent, s, sock, started, _, _ = _agent(instant_delay=0.02, plan_delay=0.02)
        await agent.start()
        try:
            import base64

            # Simulate 2 seconds of spoken agent audio + agent transcript
            pcm_2s = base64.b64encode(b"\x01\x00" * 48000).decode()
            _push(
                sock,
                {"event_type": "output.audio.start"},
                {"event_type": "output.audio.append", "data": pcm_2s},
                {"event_type": "output.transcript.start", "transcript_id": "m1", "source": "model"},
                {"event_type": "output.transcript.delta", "transcript_id": "m1", "text": "Opening Calculator for you now."},
                {"event_type": "output.transcript.stop", "transcript_id": "m1"},
            )
            await asyncio.sleep(0.02)
            # Mic picks up the agent's speaker output (including VAD barge-in before final text)
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u_echo", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u_echo", "text": "opening calculator for you now"},
                {"event_type": "output.transcript.stop", "transcript_id": "u_echo"},
            )
            await asyncio.sleep(0.05)
            assert started == []
            s.start.assert_not_awaited()
            assert any("dropped_echo" in e for e in agent.trace)
            user_finals = [
                call.kwargs
                for call in s.emit.await_args_list
                if call.args == ("live.transcript",) and call.kwargs.get("role") == "user" and call.kwargs.get("final")
            ]
            assert user_finals == []

            # Spoken "stop" during playback is NEVER suppressed
            _push(
                sock,
                {"event_type": "output.transcript.start", "transcript_id": "u_stop", "source": "user"},
                {"event_type": "output.transcript.delta", "transcript_id": "u_stop", "text": "stop"},
                {"event_type": "output.transcript.stop", "transcript_id": "u_stop"},
            )
            await asyncio.sleep(0.03)
            s.stop.assert_awaited_once()
        finally:
            await agent.close()

    asyncio.run(run())
