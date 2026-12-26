#
# This file is part of TEN Framework, an open source project.
# Licensed under the Apache License, Version 2.0.
# See the LICENSE file for more information.
#
import asyncio
import time
from pathlib import Path
from typing_extensions import override

from ten_ai_base.dumper import Dumper
from ten_ai_base.message import (
    ModuleError,
    ModuleErrorCode,
    ModuleErrorVendorInfo,
    TTSAudioEndReason,
)
from ten_ai_base.struct import TTSTextInput
from ten_ai_base.tts2 import AsyncTTS2BaseExtension
from ten_ai_base.const import LOG_CATEGORY_KEY_POINT, LOG_CATEGORY_VENDOR

from ten_runtime import (
    AsyncTenEnv,
)

import azure.cognitiveservices.speech as speechsdk
from .config import AzureTTSConfig
from .azure_tts import AzureSynthesisError, AzureTTS


class AzureTTSExtension(AsyncTTS2BaseExtension):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.config: AzureTTSConfig | None = None
        self.client: AzureTTS | None = None

        self.current_request_id: str | None = None
        self.first_chunk_ts: float | None = None
        self.audio_dumper: Dumper | dict[str, Dumper] | None = None
        self.flush_request_id: str | None = None
        self.last_end_request_id: str | None = None
        self.last_end_reason = TTSAudioEndReason.REQUEST_END
        self.request_audio_bytes = 0
        self.request_failed = False
        self.request_done: asyncio.Event = asyncio.Event()
        self.request_task: asyncio.Task | None = None
        self.request_done.set()

    @override
    def vendor(self) -> str:
        return "azure"

    @override
    async def on_init(self, ten_env: AsyncTenEnv) -> None:
        await super().on_init(ten_env)
        config_json, _ = await ten_env.get_property_to_json()
        try:
            self.config = AzureTTSConfig.model_validate_json(config_json)
            ten_env.log_info(
                f"config: {self.config.model_dump_json()}",
                category=LOG_CATEGORY_KEY_POINT,
            )

            if self.config.dump:
                self.audio_dumper = {}

            self.client = AzureTTS(
                self.config.params, chunk_size=self.config.chunk_size
            )
            asyncio.create_task(
                self.client.start_connection(
                    pre_connect=self.config.pre_connect
                )
            )
        except Exception as e:
            ten_env.log_error(
                f"vendor_status: tts on_init error: {e}",
                category=LOG_CATEGORY_VENDOR,
            )
            self.config = None
            self.client = None
            await self.send_tts_error(
                self.current_request_id,
                ModuleError(
                    module="tts",
                    code=ModuleErrorCode.FATAL_ERROR.value,
                    message=str(e),
                ),
            )

    async def _wait_until_connected(self, timeout: float = 30.0) -> None:
        start_time = time.monotonic()
        while not self.client.is_connected:
            await asyncio.sleep(0.1)
            if time.monotonic() - start_time > timeout:
                raise TimeoutError(
                    f"wait for connected to the speech service timeout: {timeout}s"
                )

    @override
    async def on_stop(self, ten_env: AsyncTenEnv) -> None:
        await super().on_stop(ten_env)
        ten_env.log_debug(
            "vendor_status: on_stop", category=LOG_CATEGORY_VENDOR
        )
        if self.client:
            await self.client.stop_connection()
        if isinstance(self.audio_dumper, Dumper):
            dumper: Dumper = self.audio_dumper
            await dumper.stop()  # pylint: disable=no-member
        elif isinstance(self.audio_dumper, dict):
            for dumper in self.audio_dumper.values():
                await dumper.stop()

    @override
    async def cancel_tts(self) -> None:
        self.ten_env.log_info(
            f"cancel_tts current_request_id: {self.current_request_id}"
        )
        request_id = self.current_request_id
        if request_id is None:
            return

        self.flush_request_id = request_id
        if self.request_task is not None:
            self.request_task.cancel()
        await self.request_done.wait()

        if self.current_request_id == request_id:
            await self.handle_completed_request(TTSAudioEndReason.INTERRUPTED)

    async def handle_completed_request(self, reason: TTSAudioEndReason):
        request_id = self.current_request_id
        if request_id is None or request_id == self.last_end_request_id:
            return
        self.last_end_request_id = request_id

        if isinstance(self.audio_dumper, dict):
            dumper = self.audio_dumper.pop(request_id, None)
            if dumper:
                try:
                    await dumper.stop()
                except OSError as exc:
                    self.ten_env.log_warn(f"Failed to close audio dump: {exc}")

        if request_id == self.flush_request_id:
            reason = TTSAudioEndReason.INTERRUPTED
        self.last_end_reason = reason
        duration = 0
        if self.request_audio_bytes:
            duration = self._calculate_audio_duration(
                self.request_audio_bytes,
                self.synthesize_audio_sample_rate(),
                self.synthesize_audio_channels(),
                self.synthesize_audio_sample_width(),
            )
        interval = 0
        if self.first_chunk_ts is not None:
            interval = int((time.monotonic() - self.first_chunk_ts) * 1000)

        try:
            await self.send_tts_audio_end(
                request_id=request_id,
                request_event_interval_ms=interval,
                request_total_audio_duration_ms=duration,
                reason=reason,
            )
        finally:
            self.current_request_id = None
            self.first_chunk_ts = None
            self.request_audio_bytes = 0
            self.request_failed = False
            self.leftover_bytes = b""

            # The base class owns queue and state cleanup during a flush.
            if request_id != self.flush_request_id:
                await self.finish_request(request_id=request_id, reason=reason)

    async def _async_synthesize(self, text_input: TTSTextInput):
        text = text_input.text
        request_id = text_input.request_id
        if not text.strip():
            return

        try:
            if self.client is None:
                raise RuntimeError("Azure TTS client unavailable")
            await self._wait_until_connected()
            # Reject unsupported formats before forwarding or counting PCM.
            self.synthesize_audio_sample_rate()
            request_start = time.monotonic()
            async for chunk in await self.client.synthesize_with_retry(
                text, max_retries=5, retry_delay=1.0
            ):
                if request_id == self.flush_request_id:
                    return
                if not chunk:
                    continue

                if self.first_chunk_ts is None:
                    self.first_chunk_ts = time.monotonic()
                    await self.send_tts_audio_start(request_id)
                    await self.send_tts_ttfb_metrics(
                        request_id=request_id,
                        ttfb_ms=int(
                            (self.first_chunk_ts - request_start) * 1000
                        ),
                        extra_metadata={
                            "voice_name": self.client.speech_config.speech_synthesis_voice_name,
                        },
                    )

                # The base buffers incomplete PCM samples across chunks.
                combined = self.leftover_bytes + chunk
                await self.send_tts_audio_data(chunk)
                emitted = combined[: len(combined) - len(self.leftover_bytes)]
                self.request_audio_bytes += len(emitted)

                # dump audio data to file
                assert self.config is not None
                if self.config.dump:
                    assert isinstance(self.audio_dumper, dict)
                    _dumper = self.audio_dumper.get(request_id)
                    if _dumper is None:
                        dump_file_path = Path(self.config.dump_path)
                        dump_file_path = (
                            dump_file_path / f"azure_tts_in_{request_id}.pcm"
                        )
                        dump_file_path.parent.mkdir(parents=True, exist_ok=True)
                        _dumper = Dumper(str(dump_file_path))
                        await _dumper.start()
                        self.audio_dumper[request_id] = _dumper
                    await _dumper.push_bytes(emitted)
        except Exception as exc:
            if request_id == self.flush_request_id:
                return
            # A failed segment still affects the outcome of a later final input.
            self.request_failed = True
            code = ModuleErrorCode.NON_FATAL_ERROR
            vendor_info = ModuleErrorVendorInfo(vendor=self.vendor())
            message = f"Azure TTS synthesis failed: {type(exc).__name__}"
            if isinstance(exc, AzureSynthesisError):
                vendor_info.code = exc.code.name
                message = str(exc)
                if exc.code in (
                    speechsdk.CancellationErrorCode.AuthenticationFailure,
                    speechsdk.CancellationErrorCode.Forbidden,
                ):
                    code = ModuleErrorCode.FATAL_ERROR
            await self.send_tts_error(
                request_id,
                ModuleError(
                    message=message,
                    module="tts",
                    code=code.value,
                    vendor_info=vendor_info,
                ),
            )

    @override
    async def request_tts(self, t: TTSTextInput) -> None:
        if t.request_id in (self.flush_request_id, self.last_end_request_id):
            # The queue can select a late segment again. Release it without
            # sending another audio end.
            await self.finish_request(
                request_id=t.request_id,
                reason=(
                    TTSAudioEndReason.INTERRUPTED
                    if t.request_id == self.flush_request_id
                    else self.last_end_reason
                ),
            )
            return

        self.current_request_id = t.request_id
        self.request_done.clear()
        try:
            self.request_task = asyncio.create_task(self._async_synthesize(t))
            await self.request_task
            # Keep finalization outside the task that cancel_tts can cancel.
            if t.text_input_end and t.request_id != self.flush_request_id:
                await self.handle_completed_request(
                    TTSAudioEndReason.ERROR
                    if self.request_failed
                    else TTSAudioEndReason.REQUEST_END
                )
        finally:
            self.request_task = None
            self.request_done.set()

    def synthesize_audio_sample_rate(self) -> int:
        if self.config is None:
            return 16000
        if (
            self.config.params.output_format
            == speechsdk.SpeechSynthesisOutputFormat.Raw8Khz16BitMonoPcm
        ):
            return 8000
        elif (
            self.config.params.output_format
            == speechsdk.SpeechSynthesisOutputFormat.Raw16Khz16BitMonoPcm
        ):
            return 16000
        elif (
            self.config.params.output_format
            == speechsdk.SpeechSynthesisOutputFormat.Raw24Khz16BitMonoPcm
        ):
            return 24000
        elif (
            self.config.params.output_format
            == speechsdk.SpeechSynthesisOutputFormat.Raw48Khz16BitMonoPcm
        ):
            return 48000
        else:
            raise ValueError(
                f"Unsupported output format: {self.config.params.output_format}"
            )

    def _calculate_audio_duration(
        self,
        bytes_length: int,
        sample_rate: int,
        channels: int = 1,
        sample_width: int = 2,
    ) -> int:
        """
        Calculate audio duration in milliseconds.

        Parameters:
        - bytes_length: Length of the audio data in bytes
        - sample_rate: Sample rate in Hz (e.g., 16000)
        - channels: Number of audio channels (default: 1 for mono)
        - sample_width: Number of bytes per sample (default: 2 for 16-bit PCM)

        Returns:
        - Duration in milliseconds (rounded down to nearest int)
        """
        bytes_per_second = sample_rate * channels * sample_width
        return bytes_length * 1000 // bytes_per_second
