"""Read ADK Agent Engine sessions and Cloud Trace using existing gcloud auth.

Configure INVEST_* environment variables as documented in references/workflow.md.
Only standard-library modules are required (Python 3.10+).
"""

import concurrent.futures
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import urllib.parse
import urllib.request


def collect(url, params, key, destination, token):
    """Collect every page, refusing a repeated cursor instead of looping forever."""
    items = []
    seen_tokens = set()
    while True:
        request = urllib.request.Request(
            f"{url}?{urllib.parse.urlencode(params)}",
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            page = json.load(response)
        items.extend(page.get(key, []))
        next_token = page.get("nextPageToken")
        if not next_token:
            break
        if next_token in seen_tokens:
            raise RuntimeError("Repeated page token; collection is incomplete")
        seen_tokens.add(next_token)
        params = {**params, "pageToken": next_token}
    destination.write_text(
        json.dumps({key: items}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(destination.name, len(items))


def main():
    required = (
        "INVEST_OUT", "INVEST_PROJECT", "INVEST_PROJECT_NUMBER", "INVEST_REGION",
        "INVEST_ENGINE", "INVEST_START", "INVEST_END",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise ValueError("Missing environment variables: " + ", ".join(missing))
    project = os.environ["INVEST_PROJECT"]
    number = os.environ["INVEST_PROJECT_NUMBER"]
    region = os.environ["INVEST_REGION"]
    engine = os.environ["INVEST_ENGINE"]
    if not re.fullmatch(r"[a-z][a-z0-9-]*", project):
        raise ValueError("Expected a Google Cloud project ID")
    if not re.fullmatch(r"[a-z]+(?:-[a-z0-9]+)+", region):
        raise ValueError("Expected a Google Cloud region")
    if not number.isascii() or not number.isdigit():
        raise ValueError("Expected a numeric project number")
    if not engine.isascii() or not engine.isdigit():
        raise ValueError("Expected a numeric reasoning engine ID")
    times = []
    for name in ("INVEST_START", "INVEST_END"):
        value = datetime.fromisoformat(os.environ[name].replace("Z", "+00:00"))
        if value.utcoffset() is None:
            raise ValueError(f"{name} must include a timezone")
        times.append(value)
    if times[0] >= times[1]:
        raise ValueError("INVEST_START must precede INVEST_END")
    sessions = [s.strip() for s in os.environ.get("INVEST_SESSIONS", "").split(",")]
    sessions = list(dict.fromkeys(s for s in sessions if s))
    if any(not s.isascii() or not s.isdigit() for s in sessions):
        raise ValueError("Expected numeric Agent Engine session IDs")

    out = Path(os.environ["INVEST_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    token = subprocess.check_output(
        ["gcloud", "auth", "print-access-token"], text=True
    ).strip()
    session_base = (
        f"https://{region}-aiplatform.googleapis.com/v1beta1/"
        f"projects/{number}/locations/{region}/reasoningEngines/{engine}/sessions"
    )
    trace_base = f"https://cloudtrace.googleapis.com/v1/projects/{project}/traces"
    jobs = [
        (session_base, {"pageSize": 100}, "sessions", out / "sessions.json"),
        (
            trace_base,
            {
                "startTime": os.environ["INVEST_START"],
                "endTime": os.environ["INVEST_END"],
                "pageSize": 1000,
                "view": "COMPLETE",
            },
            "traces",
            out / "traces.json",
        ),
    ]
    for sid in sessions:
        jobs.append((
            f"{session_base}/{sid}/events", {"pageSize": 100},
            "sessionEvents", out / f"events-{sid}.json",
        ))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(collect, *job, token) for job in jobs]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
