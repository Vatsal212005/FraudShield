import asyncio
import logging
from collections import deque
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.concurrency import run_in_threadpool

from .inference import ScoringService
from .synthetic import Mode, SCENARIOS, generate

logger = logging.getLogger(__name__)


class ReplayStart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Mode = "normal"
    scenario: str | None = None
    count: int = Field(default=240, ge=1, le=20000)
    seed: int = Field(default=43, ge=0, le=2**32 - 1)
    events_per_second: float = Field(default=8, ge=0.2, le=100)
    crypto_fraction: float = Field(default=0.33, ge=0, le=1)

    @model_validator(mode="after")
    def validate_scenario(self) -> "ReplayStart":
        if self.scenario and (self.mode != "scenario" or self.scenario not in SCENARIOS):
            raise ValueError("select a documented scenario in scenario mode")
        return self


class ReplayControl(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["pause", "resume", "stop", "speed"]
    events_per_second: float | None = Field(default=None, ge=0.2, le=100)

    @model_validator(mode="after")
    def validate_speed(self) -> "ReplayControl":
        if (self.action == "speed") != (self.events_per_second is not None):
            raise ValueError("supply events_per_second only for the speed action")
        return self


class Replay:
    def __init__(self, scorer: ScoringService) -> None:
        self.scorer = scorer
        self.task: asyncio.Task | None = None
        self.stream: str | None = None
        self.state = "idle"
        self.processed = 0
        self.total = 0
        self.mode: Mode | None = None
        self.speed = 8.0
        self.error: str | None = None
        self.wakeup = asyncio.Event()
        self.lock = asyncio.Lock()

    def snapshot(self) -> dict:
        return {
            "state": self.state, "stream": self.stream, "mode": self.mode, "processed": self.processed,
            "total": self.total, "events_per_second": self.speed, "error": self.error,
        }

    async def start(self, options: ReplayStart) -> dict:
        async with self.lock:
            if self.task and not self.task.done():
                raise ValueError("stop the current replay first")
            self.stream = f"replay-{uuid4().hex}"
            self.mode, self.speed, self.total = options.mode, options.events_per_second, options.count
            self.state, self.processed, self.error = "running", 0, None
            self.task = asyncio.create_task(self.run(options, self.stream))
            return self.snapshot()

    async def control(self, value: ReplayControl) -> dict:
        async with self.lock:
            if value.action == "stop":
                await self.stop()
            elif value.action == "pause" and self.state == "running":
                self.state = "paused"
            elif value.action == "resume" and self.state == "paused":
                self.state = "running"
            elif value.action == "speed" and self.state in {"paused", "running"}:
                self.speed = value.events_per_second
            else:
                raise ValueError(f"cannot {value.action} while replay is {self.state}")
            self.wakeup.set()
            return self.snapshot()

    async def stop(self) -> None:
        if self.task and not self.task.done():
            self.state = "stopping"
            self.wakeup.set()
            await self.task
            self.state = "stopped"

    async def run(self, options: ReplayStart, stream: str) -> None:
        try:
            samples, facts = await run_in_threadpool(
                generate, options.count, options.seed, 140, 0.065, options.mode, options.scenario,
                crypto_fraction=options.crypto_fraction,
            )
            pending = deque(sorted(facts, key=lambda item: item.known_at))
            for sample in samples:
                while self.state == "paused":
                    self.wakeup.clear()
                    await self.wakeup.wait()
                if self.state == "stopping":
                    return
                while pending and pending[0].known_at < sample.event.occurred_at:
                    fact = pending.popleft()
                    await run_in_threadpool(
                        self.scorer.record_fact, stream, fact.wallet_id, "synthetic-registry", fact.known_at,
                    )
                await run_in_threadpool(self.scorer.score, [sample.event], stream, (sample.label, sample.scenario))
                self.processed += 1
                if self.state == "stopping":
                    return
                if self.processed < self.total and self.state == "running":
                    self.wakeup.clear()
                    try:
                        await asyncio.wait_for(self.wakeup.wait(), timeout=1 / self.speed)
                    except TimeoutError:
                        pass
            self.state = "completed"
        except Exception:
            logger.exception("replay failed", extra={"stream": stream})
            self.state, self.error = "failed", "scoring failed; check server logs"
