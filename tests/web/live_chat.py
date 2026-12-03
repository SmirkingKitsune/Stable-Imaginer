"""Run the real UI and API against fake engines for the Chromium smoke tests."""

import argparse
import json
import sys
import threading
from pathlib import Path
from tempfile import TemporaryDirectory

from starlette.requests import Request
from starlette.responses import JSONResponse
from tests.fakes.fake_llama import FakeLlama, Script
from tests.fakes.fake_sdcpp import FakeSdCpp
from tests.fakes.live import LiveServer

from imaginer.core.config import (
    ImageDefaults,
    LlamaCppBackendConfig,
    LoggingConfig,
    OrchestrationConfig,
    QAConfig,
    RoutingConfig,
    SdCppBackendConfig,
    Settings,
)
from imaginer.main import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("chat", "echo", "lora", "recovery"))
    args = parser.parse_args()
    release = threading.Event()
    finish_reply = threading.Event()
    llama = FakeLlama()
    if args.scenario in {"chat", "recovery"}:
        llama.queue(
            Script(
                chunks=[
                    {"content": "The lighthouse is lit."},
                    {"content": " The harbor is clear."},
                ],
                hold=release,
                hold_before_finish=finish_reply if args.scenario == "recovery" else None,
            )
        )
    image_engine = FakeSdCpp(
        hold=release, loras=["style/ink.safetensors"] if args.scenario == "lora" else None
    )
    image_app = image_engine.app()

    async def generation_requests(_request: Request) -> JSONResponse:
        return JSONResponse(image_engine.requests)

    image_app.add_route("/_test/generation-requests", generation_requests)
    with (
        TemporaryDirectory(prefix="imaginer-browser-") as data_root,
        LiveServer(llama.app()) as chat,
        LiveServer(image_app) as image,
    ):
        settings = Settings(
            data_root=Path(data_root),
            backends={
                "llama": LlamaCppBackendConfig(type="llamacpp", base_url=chat.url),
                "sd": SdCppBackendConfig(
                    type="sdcpp",
                    base_url=image.url,
                    poll_interval_s=0.01,
                    defaults=ImageDefaults(width=256, height=256, steps=3),
                ),
            },
            routing=RoutingConfig(chat="llama", t2i="sd"),
            orchestration=OrchestrationConfig(qa=QAConfig(enabled=False)),
            logging=LoggingConfig(level="WARNING"),
        )
        with LiveServer(create_app(settings), lifespan="on") as server:
            sys.stdout.write(json.dumps({"url": server.url, "imageEngineUrl": image.url}) + "\n")
            sys.stdout.flush()
            # Lines release the first pause and then the recovery reply's terminal event.
            # EOF releases both before shutdown.
            sys.stdin.readline()
            release.set()
            sys.stdin.readline()
            finish_reply.set()
            sys.stdin.read()


if __name__ == "__main__":
    main()
