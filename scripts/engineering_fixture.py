"""Score a paced deterministic monitoring fixture in a disposable workspace database."""

import argparse
import json
import time

import psutil

from fraudshield.config import Settings
from fraudshield.inference import ScoringService
from fraudshield.resources import MAX_UTILIZATION
from fraudshield.synthetic import generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", default="replay-monitor-43")
    parser.add_argument("--events", type=int, default=360, choices=range(40, 1001), metavar="[40-1000]")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--mode", choices=["normal", "drift", "increased_fraud"], default="drift")
    args = parser.parse_args()
    if not args.stream.startswith("replay-"):
        parser.error("use an isolated replay stream")
    settings = Settings()
    if "data/ops/" not in settings.database_url.replace("\\", "/"):
        parser.error("use an isolated database inside data/ops")
    service = ScoringService(settings)
    samples, facts = generate(args.events, args.seed, mode=args.mode)
    facts = iter(sorted(facts, key=lambda item: item.known_at))
    upcoming = next(facts, None)
    try:
        for i, sample in enumerate(samples):
            if i % 25 == 0 and psutil.virtual_memory().percent >= MAX_UTILIZATION:
                raise MemoryError("paused at the host RAM guard; repeat the same command to resume idempotently")
            while upcoming and upcoming.known_at < sample.event.occurred_at:
                service.record_fact(args.stream, upcoming.wallet_id, "synthetic-registry", upcoming.known_at)
                upcoming = next(facts, None)
            service.score([sample.event], args.stream, (sample.label, sample.scenario))
            time.sleep(.05)
        print(json.dumps({"stream": args.stream, "rows": len(samples), "mode": args.mode, "seed": args.seed}))
    finally:
        service.engine.dispose()
        if service.redis:
            service.redis.close()


if __name__ == "__main__":
    main()
