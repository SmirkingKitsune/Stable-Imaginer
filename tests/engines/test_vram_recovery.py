"""A shared GPU retry drains real chat streams and cycles a supervised process."""

import asyncio
import json
import sys
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from starlette.requests import Request
from starlette.responses import Response

from imaginer.backends.base import BackendHealth, ChatRequest, GenRequest, closing_chat_stream
from imaginer.backends.llamacpp import LlamaCppBackend
from imaginer.backends.openai_http.transport import HttpTransport
from imaginer.backends.registry import FACTORIES, BackendRegistry
from imaginer.backends.sdcpp import SdCppBackend
from imaginer.core.clock import utcnow
from imaginer.core.config import BackendConfig, OrchestrationConfig
from imaginer.domain.enums import BackendStatus
from imaginer.domain.errors import EngineCrashedError, EngineError
from imaginer.engines.service import EngineService
from tests.conftest import SettingsFactory, llama_config, sd_config
from tests.fakes.fake_sdcpp import FakeSdCpp

GPU_OOM = "ggml_backend_cuda_buffer_type_alloc_buffer: cudaMalloc failed: out of memory"
GPU_CAPACITY = (
    "execution engine cannot make enough memory available on CUDA0: "
    "need 1029.75 MB device / 5.75 MB budget, available 817.43 MB device / unlimited budget"
)


class ChatStream(httpx.AsyncByteStream):
    def __init__(self, content: str, hold: asyncio.Event | None = None) -> None:
        self.content = content
        self.hold = hold

    async def __aiter__(self) -> AsyncIterator[bytes]:
        chunk = json.dumps({"choices": [{"delta": {"content": self.content}}]})
        yield f"data: {chunk}\n\n".encode()
        if self.hold is not None:
            await self.hold.wait()
        yield b"data: [DONE]\n\n"


class ChatServer:
    def __init__(self) -> None:
        self.finish_first = asyncio.Event()
        self.requests = 0

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            self.requests += 1
            stream = (
                ChatStream("first", self.finish_first)
                if self.requests == 1
                else ChatStream("second")
            )
            return httpx.Response(200, stream=stream, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={})  # /health and /props


class ImageServer(FakeSdCpp):
    def __init__(self) -> None:
        super().__init__(url="http://127.0.0.1:1234")
        self.cancel_received = asyncio.Event()

    async def _cancel(self, request: Request) -> Response:
        response = await super()._cancel(request)
        self.cancel_received.set()
        return response


@pytest.fixture
async def sd_server() -> AsyncIterator[ImageServer]:
    fake = ImageServer()
    yield fake
    if fake.hold is not None:
        fake.hold.set()


@pytest.fixture
async def shared_gpu(
    make_settings: SettingsFactory, sd_server: ImageServer, request: pytest.FixtureRequest
) -> AsyncIterator[tuple[BackendRegistry, EngineService, ChatServer, asyncio.Event]]:
    chat = ChatServer()
    pairs = {"sd": "llama"} if getattr(request, "param", True) else {}
    settings = make_settings(
        backends={"llama": llama_config("http://127.0.0.1:8080"), "sd": sd_config(sd_server.url)},
        orchestration=OrchestrationConfig(shared_gpu_recovery=pairs),
    )

    def llama_factory(name: str, config: BackendConfig) -> LlamaCppBackend:
        assert config.type == "llamacpp"
        transport = HttpTransport(
            name=name,
            base_url=config.base_url,
            timeouts=config.timeouts,
            retry=config.retry,
            client=httpx.AsyncClient(
                base_url=config.base_url, transport=httpx.MockTransport(chat.handle)
            ),
        )
        return LlamaCppBackend(name, config, transport=transport)

    def sd_factory(name: str, config: BackendConfig) -> SdCppBackend:
        assert config.type == "sdcpp"
        transport = HttpTransport(
            name=name,
            base_url=config.base_url,
            timeouts=config.timeouts,
            retry=config.retry,
            client=httpx.AsyncClient(
                base_url=config.base_url, transport=httpx.ASGITransport(app=sd_server.app())
            ),
        )
        return SdCppBackend(name, config, transport=transport)

    registry = BackendRegistry.from_settings(
        settings, {**FACTORIES, "llamacpp": llama_factory, "sdcpp": sd_factory}
    )
    engines = EngineService(settings, registry)
    recovering = asyncio.Event()

    def recover(*args):
        recovering.set()
        return engines.recover_vram(*args)

    registry.set_reporter(engines)
    registry.set_vram_recovery(recover)
    # The test server provides HTTP. A stand-in process lets the supervisor exercise stop/start.
    await engines.supervisor.start("llama", [sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        yield registry, engines, chat, recovering
    finally:
        await engines.aclose()
        await registry.aclose()


async def _chat(registry: BackendRegistry, first_delta: asyncio.Event | None = None) -> str:
    lease = await registry.chat_backend()
    try:
        request = ChatRequest(messages=[{"role": "user", "content": "hello"}])
        async with closing_chat_stream(lease.backend, request) as stream:
            parts = []
            async for delta in stream:
                if delta.content:
                    parts.append(delta.content)
                    if first_delta is not None:
                        first_delta.set()
            return "".join(parts)
    finally:
        lease.release()


@pytest.mark.parametrize("outcome", ["success", "failed", "cancelled"])
async def test_shared_gpu_retry_drains_chat_and_reloads_after_the_image(
    shared_gpu: tuple[BackendRegistry, EngineService, ChatServer, asyncio.Event],
    sd_server: ImageServer,
    outcome: str,
) -> None:
    registry, engines, chat, recovering = shared_gpu
    original = engines.supervisor.get("llama").run
    assert original is not None
    sd_server.fail_next = GPU_OOM
    first_delta = asyncio.Event()
    retry_submitted = asyncio.Event()
    submissions: list[str] = []

    async def on_submitted(job_id: str) -> None:
        submissions.append(job_id)
        if len(submissions) == 2:
            retry_submitted.set()

    image = await registry.image_backend("t2i")
    tasks: list[asyncio.Task[Any]] = []
    try:
        async with asyncio.timeout(15):
            active = asyncio.create_task(_chat(registry, first_delta))
            tasks.append(active)
            await first_delta.wait()
            work = asyncio.create_task(
                image.backend.generate(
                    GenRequest(prompt="a fox", seed=319, width=320, on_submitted=on_submitted)
                )
            )
            tasks.append(work)
            await recovering.wait()
            queued = asyncio.create_task(_chat(registry))
            tasks.append(queued)
            assert engines.supervisor.get("llama").run is original
            assert engines.running("llama")
            assert len(sd_server.requests) == 1

            sd_server.hold = threading.Event()
            chat.finish_first.set()
            assert await active == "first"
            await retry_submitted.wait()
            assert not engines.running("llama")
            assert chat.requests == 1
            assert (await registry.describe_one("llama")).status is BackendStatus.DEGRADED
            assert sd_server.requests == [sd_server.requests[0]] * 2

            if outcome == "cancelled":
                work.cancel()
                await sd_server.cancel_received.wait()
                assert not engines.running("llama")
                sd_server.hold.set()
                with pytest.raises(asyncio.CancelledError):
                    await work
                assert sd_server.jobs[submissions[-1]]["status"] == "cancelled"
            elif outcome == "failed":
                sd_server.fail_next = GPU_OOM
                sd_server.hold.set()
                with pytest.raises(EngineError, match="cudaMalloc failed"):
                    await work
            else:
                sd_server.hold.set()
                assert (await work)[0].seed == 319

            reloaded = engines.supervisor.get("llama").run
            assert reloaded is not None and reloaded is not original
            assert reloaded.argv == original.argv
            assert engines.running("llama")
            assert await queued == "second"
            assert len(sd_server.requests) == 2
    finally:
        chat.finish_first.set()
        if sd_server.hold is not None:
            sd_server.hold.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        image.release()


@pytest.mark.parametrize(
    ("shared_gpu", "message"),
    [
        (True, "failed to allocate CPU buffer: out of memory"),
        (True, GPU_CAPACITY.replace("817.43 MB device", "2048.00 MB device")),
        (False, GPU_OOM),
    ],
    indirect=["shared_gpu"],
)
async def test_shared_gpu_recovery_only_retries_device_oom_when_configured(
    shared_gpu: tuple[BackendRegistry, EngineService, ChatServer, asyncio.Event],
    sd_server: ImageServer,
    message: str,
) -> None:
    registry, engines, _, _ = shared_gpu
    original = engines.supervisor.get("llama").run
    sd_server.fail_next = message
    image = await registry.image_backend("t2i")
    try:
        with pytest.raises(EngineError, match="memory"):
            await image.backend.generate(GenRequest(prompt="a fox", seed=319))
        assert engines.supervisor.get("llama").run is original
        assert len(sd_server.requests) == 1
    finally:
        image.release()


@pytest.mark.parametrize("diagnostic", [GPU_OOM, GPU_CAPACITY])
async def test_recovery_restarts_a_crashed_image_engine_with_the_same_command(
    shared_gpu: tuple[BackendRegistry, EngineService, ChatServer, asyncio.Event],
    tmp_path: Path,
    diagnostic: str,
) -> None:
    _, engines, _, _ = shared_gpu
    script = (
        "from pathlib import Path\n"
        "import sys, time\n"
        "marker = Path(sys.argv[1])\n"
        "if not marker.exists():\n"
        "    marker.touch()\n"
        f"    print({diagnostic!r}, flush=True)\n"
        "    sys.exit(3)\n"
        "time.sleep(60)\n"
    )
    argv = [sys.executable, "-c", script, str(tmp_path / "first-run")]
    since = utcnow()
    process = await engines.supervisor.start("sd", argv)
    original = process.run
    assert await process.wait_exit(8)
    report = await engines.failure_report("sd", family=None, since=since, unreachable=True)
    assert report is not None and report.details["gpu_out_of_memory"] is True
    error = EngineCrashedError("sd crashed while generating", engine_report=report.details)

    async def probe() -> BackendHealth:
        return BackendHealth(status=BackendStatus.OK)

    async with engines.recover_vram("sd", error, since, probe) as retry:
        assert retry
        assert process.run is not original
        assert engines.running_command("sd") == argv
        assert not engines.running("llama")
    assert engines.running("llama")
