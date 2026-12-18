"""Measure DGX Spark -> Reachy Mini HTTP latency without activating the robot."""

import argparse
import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="reachy-mini.local")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--samples", type=int, default=10)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be at least 1")

    url = f"http://{args.host}:{args.port}/api/daemon/status"
    opener = build_opener(ProxyHandler({}))
    samples, errors, status = [], [], None
    for index in range(args.samples):
        start = time.perf_counter()
        try:
            request = Request(url, headers={"Accept": "application/json"})
            with opener.open(request, timeout=5) as response:
                data = json.load(response)
            if not isinstance(data, dict) or data.get("type") != "daemon_status":
                raise ValueError("Unexpected daemon status response")
            samples.append(round((time.perf_counter() - start) * 1000, 2))
            status = data
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            errors.append({"sample": index + 1, "error": str(exc)})
        if index + 1 < args.samples:
            time.sleep(0.5)

    result = {
        "experiment": "reachy_connectivity",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "client": {"hostname": platform.node(), "architecture": platform.machine()},
        "endpoint": url,
        "attempts": args.samples,
        "successes": len(samples),
        "http_round_trip_ms": {
            "samples": samples,
            "min": min(samples) if samples else None,
            "median": round(statistics.median(samples), 2) if samples else None,
            "p95": sorted(samples)[math.ceil(len(samples) * 0.95) - 1] if samples else None,
        },
        "robot": {key: status.get(key) for key in (
            "robot_name", "version", "state", "wireless_version", "error"
        )} if status else None,
        "errors": errors,
        "note": "HTTP status latency includes DNS and server processing; this is not a motor-control or GPU benchmark.",
    }
    print(json.dumps(result, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
