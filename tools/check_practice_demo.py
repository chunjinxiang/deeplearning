"""Exercise a running practice server and compare its events to the Windows CPU replay."""
import argparse
import json
from time import monotonic, sleep
from urllib.request import Request, urlopen


# (start tick, end tick, outcome, reason), measured on the practice-assets-v1
# sample through DashboardLiveService, quality-90 JPEG frames at source 30 fps.
WINDOWS_EVENTS = [
    (34, 139, "missed", "neural_model"),
    (278, 383, "missed", "neural_model"),
    (580, 599, "unknown", "incomplete_recording_end"),
]


def check(base):
    endpoint = base.rstrip("/") + "/api/practice"
    with urlopen(Request(endpoint, method="POST"), timeout=30) as response:
        run = json.load(response)
    deadline = monotonic() + 600
    while run["status"] in ("loading", "processing"):
        if monotonic() >= deadline:
            raise SystemExit("Practice run timed out after 10 minutes.")
        sleep(1)
        with urlopen(endpoint, timeout=30) as response:
            run = json.load(response)
    print(json.dumps(run, indent=2))
    if run["status"] != "complete":
        raise SystemExit("Practice run did not finish successfully.")
    events = [(round(e["start_seconds"] * 30), round(e["end_seconds"] * 30),
               e["predicted"], e["reason"]) for e in run["events"]]
    if (run["frames"] != 600 or events != WINDOWS_EVENTS or
            run["counts"] != {"made": 0, "missed": 2, "unknown": 1}):
        raise SystemExit("Results differ from the full-frame Windows dashboard reference.")
    print("PASS: 600 frames, counts, and all three shot windows and decisions match Windows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7860", help="Running practice server")
    check(parser.parse_args().url)
