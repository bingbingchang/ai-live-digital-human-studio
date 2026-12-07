"""Offline regression tests for the V5.5 broadcast continuity fixes."""

import asyncio
import importlib.util
import os
import sqlite3
import tempfile
import unittest
import wave
from collections import deque
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch


LEAD = "今晚我们坐在窗边一起听风吹过树梢吧，"
TAIL = "月亮也出来了。"
DIRECTION = "（轻轻笑）"
QUEUES = ("director_queue", "vip_queue", "gift_queue", "danmaku_queue", "newcomer_pending")


def setUpModule():
    # Import a private server instance. Its module-level setup creates a studio
    # and initializes SQLite, so point both away from any running studio.
    global server
    studio = unittest.enterModuleContext(tempfile.TemporaryDirectory())
    env = dict.fromkeys(("STUDIO_DIR", "COMFY_INPUT_DIR", "COMFY_OUTPUT_DIR"), studio)
    spec = importlib.util.spec_from_file_location(
        "v55_under_test", Path(__file__).with_name("live_server_v55.py")
    )
    server = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, env), closing(sqlite3.connect(":memory:")) as db:
        with patch.object(sqlite3, "connect", return_value=db):
            spec.loader.exec_module(server)


class SpeechTests(unittest.TestCase):
    def setUp(self):
        self.engine = server.V50StreamingStudioEngine()

    def test_short_speech_stays_whole(self):
        speech = "你好呀，今晚月色真美。"
        self.assertEqual(self.engine._split_lead_tail_speech(speech), (speech, ""))

    def test_medium_speech_splits_after_punctuation(self):
        speech = LEAD + TAIL
        self.assertEqual(len(speech), 25)
        self.assertEqual(self.engine._split_lead_tail_speech(speech), (LEAD, TAIL))

    def test_long_speech_without_early_punctuation_splits_at_28(self):
        speech = "我们沿着湖边的小路慢慢走过柳树下面又听见远处的晚风轻轻吹过竹林带来了山间的花香。"
        self.assertGreater(len(speech), 38)
        self.assertEqual(self.engine._split_lead_tail_speech(speech), (speech[:28], speech[28:]))

    def test_three_sequential_captions_preserve_stage_direction(self):
        speech = "（轻轻笑）你好呀，今晚月色真美，我们来听一个小故事吧。"
        lead = "你好呀，今晚月色真美，"
        cut = self.engine._lead_caption_chars(speech, lead)
        self.assertEqual(speech[:cut], DIRECTION + lead)
        wins = [{"played_f": frames} for frames in (124, 119, 85)]
        parts = self.engine._partition_chunk_speech(
            speech, wins, audio_frames=328, lead_frames=124, lead_chars=cut
        )
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0], DIRECTION + lead)
        self.assertTrue(all(parts))
        self.assertEqual("".join(parts), speech)


class StreamingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine = server.V50StreamingStudioEngine()
        self.enterContext(patch.object(server, "req_clips_history", {}))
        self.anchor = "desk-front-fixture.png"
        self.engine.get_active_anchor_img = Mock(return_value=self.anchor)
        self.synth = self.engine.synthesize_indextts_sync = Mock(side_effect=self.silent_tts)
        self.graph = self.engine.build_tier12_window_graph = Mock(
            wraps=self.engine.build_tier12_window_graph
        )
        self.raw_video = {"mp4": Path("mock-window.mp4"), "exec_s": 1.0}
        self.render = self.engine._run_comfy_prompt_sync = Mock(return_value=self.raw_video)
        self.engine._probe_video_frame_count_sync = Mock(return_value=124)
        self.engine._prepare_playable_chunk_sync = Mock(return_value=32.0)
        self.events = []
        self.emit = AsyncMock(side_effect=self.events.append)
        self.speech = DIRECTION + LEAD + TAIL

    def silent_tts(self, text, mood, role_id):
        # Eight seconds of tail audio requires two continuation windows.
        duration = {LEAD: 3, TAIL: 8}[text]
        path = server.COMFY_INPUT_DIR / f"silent-{duration}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            wav.writeframes(bytes(duration * 24000 * 2))
        return {"ok": True, "wav_path": path, "duration_s": duration, "tts_s": 0.01}

    async def stream(self, **plan):
        await self.engine.stream_reply_async(
            {"speech": self.speech, **plan}, {"voice_engine": "indextts2", "steps": 4},
            "test-reply", self.emit,
        )

    async def test_three_window_reply_converges_and_emits_each_caption_once(self):
        await self.stream()
        self.assertEqual([c.args[0] for c in self.synth.call_args_list], [LEAD, TAIL])
        windows = [c.kwargs for c in self.graph.call_args_list]
        self.assertEqual(windows[0]["length"], 124)
        self.assertEqual([w["end_img"] for w in windows], [None, None, self.anchor])
        self.assertEqual([e["chunk_idx"] for e in self.events], [0, 1, 2])
        self.assertEqual([e["is_final"] for e in self.events], [False, False, True])
        for event in self.events:
            self.assertEqual(event["type"], "stream_chunk")
            self.assertEqual(event["voice_engine"], "indextts2")
            self.assertEqual(event["total_chunks"], 3)
            self.assertEqual(event["steps"], 4)
        first = self.events[0]
        self.assertEqual(first["duration_s"], 5.17)
        self.assertEqual((first["start_pose"], first["end_pose"]), ("P_DESK_FRONT", "P_DESK_FRONT"))
        self.assertEqual(first["chunk_speech"], DIRECTION + LEAD)
        captions = [event["chunk_speech"] for event in self.events]
        self.assertTrue(all(captions))
        self.assertEqual("".join(captions), self.speech)

    async def test_director_final_anchor_follows_loop_back(self):
        for loop_back, end_img in ((False, None), (True, self.anchor)):
            with self.subTest(loop_back=loop_back):
                self.graph.reset_mock()
                self.events.clear()
                await self.stream(is_director_raw=True, loop_back=loop_back)
                self.assertEqual([c.kwargs["end_img"] for c in self.graph.call_args_list],
                                 [None, None, end_img])
                self.assertTrue(self.events[-1]["is_final"])
                self.assertEqual(self.events[-1]["voice_engine"], "indextts2")

    async def test_second_render_failure_closes_published_stream(self):
        def render(graph, timeout):
            if self.render.call_count == 1:
                return self.raw_video
            self.assertEqual([e["chunk_idx"] for e in self.events], [0])
            raise RuntimeError("chunk 1 render failed")

        self.render.side_effect = render
        with self.assertRaisesRegex(RuntimeError, "chunk 1 render failed"):
            await self.stream()
        self.assertEqual([e["type"] for e in self.events], ["stream_chunk", "stream_complete"])
        first, complete = self.events
        self.assertFalse(first["is_final"])
        self.assertEqual(first["voice_engine"], "indextts2")
        self.assertEqual(complete["req_id"], first["req_id"])
        self.assertEqual(complete["total_chunks"], 1)


class QueueTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for name in QUEUES:
            self.enterContext(patch.object(server, name, [] if name == "newcomer_pending" else deque()))
        self.clock = self.enterContext(patch.object(server, "time"))
        self.clock.time.return_value = 1000.0
        self.broadcast = self.enterContext(patch.object(server, "broadcast", new_callable=AsyncMock))

    async def test_public_and_vip_deduplication_windows(self):
        self.enterContext(patch.object(server, "recent_dedupe", {}))
        self.enterContext(patch.object(server, "match_prebaked_faq", return_value=None))
        for user, interval, queue in (("viewer", 2.5, server.danmaku_queue), ("admin", 1.5, server.vip_queue)):
            with self.subTest(user=user):
                self.clock.monotonic.side_effect = [10, 10 + interval - 0.01, 10 + interval]
                first = await server.enqueue_event("danmaku", user, "晚安", "emotional")
                self.assertTrue(first)
                self.assertEqual(await server.enqueue_event("danmaku", user, "晚安", "emotional"), "")
                self.assertEqual(len(queue), 1)
                next_id = await server.enqueue_event("danmaku", user, "晚安", "emotional")
                self.assertTrue(next_id)
                self.assertEqual([e["req_id"] for e in queue], [first, next_id])

    async def test_director_raw_accepts_identical_danmaku(self):
        self.enterContext(patch.object(server, "recent_dedupe", {}))
        self.clock.monotonic.return_value = 10
        ids = [await server.enqueue_event("danmaku", "admin", "晚安", "director_raw") for _ in range(2)]
        self.assertTrue(all(ids))
        self.assertEqual([e["req_id"] for e in server.director_queue], ids)

    async def heartbeat_once(self):
        self.broadcast.reset_mock()
        sleep = AsyncMock(side_effect=[None, asyncio.CancelledError()])
        with patch.object(server.asyncio, "sleep", sleep), self.assertRaises(asyncio.CancelledError):
            await server.va_heartbeat_loop()
        self.broadcast.assert_awaited_once()
        return self.broadcast.await_args.args[0]

    async def test_heartbeat_waits_for_empty_queues_and_full_idle_interval(self):
        emotion = server.EmotionEngineVA()
        self.enterContext(patch.object(server, "emotion_va", emotion))
        self.enterContext(patch.object(server, "busy_generating", False))
        self.enterContext(patch.dict(server.config_state, auto_return_story_s=60))
        story = {server.engine.active_role_id: [{"macro_state": "READ_STORY"}]}
        self.enterContext(patch.object(server.engine, "role_idle_clips", story))
        emotion.last_interaction_ts = 900.0
        for name in QUEUES:
            with self.subTest(pending=name):
                queue = getattr(server, name)
                queue.append("pending")
                event = await self.heartbeat_once()
                self.assertEqual(event["type"], "va_state")
                self.assertEqual(emotion.macro_state, "CHAT_READY")
                queue.clear()

        emotion.last_interaction_ts = 941.0  # 59 seconds idle, all queues empty.
        self.assertEqual((await self.heartbeat_once())["type"], "va_state")
        self.assertEqual(emotion.macro_state, "CHAT_READY")
        self.clock.time.return_value = 1001.0
        event = await self.heartbeat_once()
        self.assertEqual(event["type"], "attention_shift")
        self.assertEqual(event["target_macro_state"], "READ_STORY")
        self.assertEqual(emotion.macro_state, "READ_STORY")


if __name__ == "__main__":
    unittest.main(verbosity=2)
