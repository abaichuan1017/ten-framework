#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from ten_ai_base.message import TTSAudioEndReason
from ten_ai_base.tts2 import RequestState
from ten_runtime import Data

from ten_packages.extension.azure_tts_python import extension as azure


@pytest.fixture
def tts():
    ext = azure.AzureTTSExtension("azure")
    ext.ten_env = MagicMock()
    ext.ten_env.send_data = AsyncMock()
    ext.ten_env.send_audio_frame = AsyncMock()
    ext.config = azure.AzureTTSConfig(params={"subscription": "test"})
    ext.client = MagicMock(is_connected=True)
    ext.client.speech_config.speech_synthesis_voice_name = "test"
    ext.finish_request = AsyncMock(wraps=ext.finish_request)
    return ext


@pytest.fixture
def clock():
    with patch.object(azure, "time") as timer:
        timer.monotonic.return_value = 10.0
        timer.time.side_effect = timer.monotonic
        yield timer.monotonic


async def enqueue(ext, request_id, text, final=True):
    data = Data.create("tts_text_input")
    data.set_property_from_json(
        None,
        json.dumps(
            dict(request_id=request_id, text=text, text_input_end=final)
        ),
    )
    await ext.on_data(ext.ten_env, data)


async def drain(ext):
    await ext.input_queue.put(None)
    await ext._process_input_queue(ext.ten_env)


def events(ext, name):
    return [
        json.loads(data.get_property_to_json("")[0])
        for (data,), _ in ext.ten_env.send_data.await_args_list
        if data.get_name() == name
    ]


def ends(ext):
    return [
        (
            event["request_id"],
            event["reason"],
            event["request_total_audio_duration_ms"],
            event["request_event_interval_ms"],
        )
        for event in events(ext, "tts_audio_end")
    ]


@pytest.mark.parametrize(
    "text, final, failed, audio",
    [
        ("  ", True, False, False),
        ("silent", True, False, False),
        ("invalid", True, True, False),
        ("timeout", True, True, False),
        ("partial", True, True, True),
        ("partial", False, True, True),
        ("first", False, False, True),
    ],
)
def test_final_input_releases_next_request(
    tts, clock, text, final, failed, audio
):
    async def run():
        async def stream(segment):
            if segment == "invalid":
                raise ValueError("invalid service response")
            if segment == "silent":
                return
            # Two half-millisecond chunks at 16 kHz, followed by 125 ms
            # of vendor latency. Duration and elapsed time must stay distinct.
            yield bytes(16)
            yield bytes(16)
            clock.return_value += 0.125
            if segment == "partial":
                raise RuntimeError("stream failed")

        tts.client.synthesize_with_retry = AsyncMock(
            side_effect=lambda segment, **_: stream(segment)
        )
        if text == "timeout":
            tts._wait_until_connected = AsyncMock(
                side_effect=[TimeoutError(), None]
            )
        await enqueue(tts, "a", text, final)
        await enqueue(tts, "b", "next")
        if not final:
            await drain(tts)
            assert not ends(tts)
            await enqueue(tts, "a", "")
            # Finishing a puts the buffered b back onto the input queue.
            await drain(tts)
        await drain(tts)

    asyncio.run(run())

    reason = (
        TTSAudioEndReason.ERROR if failed else TTSAudioEndReason.REQUEST_END
    )
    assert ends(tts) == [
        ("a", reason, 1 if audio else 0, 125 if audio else 0),
        ("b", TTSAudioEndReason.REQUEST_END, 1, 125),
    ]
    assert [e["id"] for e in events(tts, "error")] == (["a"] if failed else [])
    assert [e["request_id"] for e in events(tts, "tts_audio_start")] == (
        ["a", "b"] if audio else ["b"]
    )
    assert tts.finish_request.await_count == 2
    assert tts.ten_env.send_audio_frame.await_count == (4 if audio else 2)
    assert tts.request_states == dict.fromkeys(
        ("a", "b"), RequestState.COMPLETED
    )


@pytest.mark.parametrize("stage", ["connect", "first_byte", "stream", "end"])
def test_flush_interrupts_only_active_request(tts, clock, stage):
    async def run():
        waiting = asyncio.Event()
        release = asyncio.Event()

        async def block():
            waiting.set()
            await release.wait()

        async def stream(segment):
            if segment == "first_byte":
                await block()
            yield bytes(320)
            if segment in ("stream", "end"):
                clock.return_value += 0.25
            if segment == "stream":
                await block()

        if stage == "connect":
            tts._wait_until_connected = block
        elif stage == "end":
            # Let a flush arrive while the end is already being sent.
            cancel = tts.cancel_tts

            async def hold_end(data):
                if data.get_name() == "tts_audio_end":
                    await block()

            async def release_on_cancel():
                release.set()
                await cancel()

            tts.ten_env.send_data.side_effect = hold_end
            tts.cancel_tts = release_on_cancel
        tts.client.synthesize_with_retry = AsyncMock(
            side_effect=lambda segment, **_: stream(segment)
        )
        await enqueue(tts, "a", stage)
        worker = asyncio.create_task(tts._process_input_queue(tts.ten_env))
        try:
            await asyncio.wait_for(waiting.wait(), 1)
            flush = Data.create("tts_flush")
            flush.set_property_from_json(None, '{"flush_id":"stop"}')
            await asyncio.wait_for(tts.on_data(tts.ten_env, flush), 1)
            tts.finish_request.assert_not_awaited()
            assert not tts.request_states
            assert len(ends(tts)) == 1
            assert (
                tts.ten_env.send_data.await_args.args[0].get_name()
                == "tts_flush_end"
            )
            tts._wait_until_connected = AsyncMock()
            await enqueue(tts, "b", "next")
        finally:
            release.set()
            await tts.input_queue.put(None)
            await asyncio.wait_for(worker, 1)

    asyncio.run(run())

    partial = stage in ("stream", "end")
    reason = (
        TTSAudioEndReason.REQUEST_END
        if stage == "end"
        else TTSAudioEndReason.INTERRUPTED
    )
    assert ends(tts) == [
        (
            "a",
            reason,
            10 if partial else 0,
            250 if partial else 0,
        ),
        ("b", TTSAudioEndReason.REQUEST_END, 10, 0),
    ]
    assert not events(tts, "error")
    assert tts.ten_env.send_audio_frame.await_count == (2 if partial else 1)


def test_appended_pcm_and_late_final_input(tts, clock, tmp_path):
    async def stream(text):
        if text == "first":
            yield b""
            yield b"a" * 25
            clock.return_value += 0.125
        elif text == "last":
            yield b"b" * 24
        else:
            yield b"c" * 48

    async def run():
        tts.config.dump = True
        tts.config.dump_path = str(tmp_path)
        tts.audio_dumper = {}
        tts.config.params.output_format = (
            azure.speechsdk.SpeechSynthesisOutputFormat.Raw24Khz16BitMonoPcm
        )
        tts.client.synthesize_with_retry = AsyncMock(
            side_effect=lambda text, **_: stream(text)
        )
        await enqueue(tts, "a", " ", False)
        await enqueue(tts, "a", "first", False)
        await enqueue(tts, "a", "last")
        await enqueue(tts, "a", "")
        await enqueue(tts, "b", "next")
        await drain(tts)

    asyncio.run(run())

    assert ends(tts) == [
        ("a", TTSAudioEndReason.REQUEST_END, 1, 125),
        ("b", TTSAudioEndReason.REQUEST_END, 1, 0),
    ]
    assert len(events(tts, "metrics")) == 2
    assert tts.client.synthesize_with_retry.await_count == 3
    assert not tts.audio_dumper
    expected = b"a" * 25 + b"b" * 23
    assert (tmp_path / "azure_tts_in_a.pcm").read_bytes() == expected
    frames = [
        args[0] for args, _ in tts.ten_env.send_audio_frame.await_args_list
    ]
    assert b"".join(f.get_buf() for f in frames) == expected + b"c" * 48
    for frame in frames:
        assert frame.get_sample_rate() == 24000
        assert frame.get_bytes_per_sample() == 2
        assert frame.get_number_of_channels() == 1


@pytest.mark.parametrize(
    "error_code, sizes, expected_code",
    [
        ("AuthenticationFailure", [0], -1000),
        ("ServiceTimeout", [320, 0], 1000),
    ],
)
def test_sdk_cancellation_is_not_clean_eof(
    tts, clock, error_code, sizes, expected_code
):
    failed = MagicMock(status=azure.speechsdk.StreamStatus.Canceled)
    failed.read_data.side_effect = sizes
    failed.cancellation_details.error_code = getattr(
        azure.speechsdk.CancellationErrorCode, error_code
    )
    success = MagicMock(status=azure.speechsdk.StreamStatus.AllData)
    success.read_data.side_effect = [640, 0]

    async def run():
        await enqueue(tts, "a", "test")
        await enqueue(tts, "b", "next")
        await drain(tts)

    with patch.object(azure.speechsdk, "SpeechConfig"), patch.object(
        azure.speechsdk, "AudioDataStream", side_effect=[failed, success]
    ):
        tts.client = azure.AzureTTS(tts.config.params)
        tts.client.speech_synthesizer = MagicMock()
        tts.client.speech_config.speech_synthesis_voice_name = "test"
        tts.client.is_connected = True
        asyncio.run(run())

    assert ends(tts) == [
        ("a", TTSAudioEndReason.ERROR, sum(sizes) // 32, 0),
        ("b", TTSAudioEndReason.REQUEST_END, 20, 0),
    ]
    (error,) = events(tts, "error")
    assert error["code"] == expected_code
    assert error["vendor_info"]["vendor"] == "azure"
    assert error["vendor_info"]["code"] == error_code
