import json
import re
import time
from urllib import error, request


def validate(condition, message):
    if not condition:
        raise ValueError(message)


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class RemoteError(RuntimeError):
    """A single generation was rejected or has definitely ended in failure."""


def fetch(opener, url, deadline, fields=None, binary=False):
    """GET may be retried. Never issue a second POST after ambiguous acceptance."""
    post = fields is not None
    body = json.dumps(fields).encode() if post else None
    req = request.Request(
        url, body, {"Content-Type": "application/json"} if post else {}
    )
    for trial in range(5):
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError(url)
        try:
            with opener.open(req, timeout=min(left, 300 if post else 90)) as reply:
                return reply.read() if binary else json.load(reply)
        except error.HTTPError as ex:
            if post and ex.code in (400, 422):
                raise RemoteError(
                    f"HTTP {ex.code} {ex.read(2048).decode(errors='replace')}"
                ) from ex
            if (
                trial == 4
                or ex.code not in (404, 429, 502, 503, 504)
                or (post and ex.code != 429)
            ):
                raise
        except (OSError, error.URLError, json.JSONDecodeError):
            if post or trial == 4:
                raise
        time.sleep(0.3 * 2**trial)


def generate(api, opener, fields, limit):
    start = time.monotonic()
    deadline = start + limit
    meta = fetch(opener, api, deadline, fields)
    job_id = meta["id"]
    validate(
        re.fullmatch(r"[a-zA-Z0-9_.-]+", job_id) and ".." not in job_id, "Invalid id"
    )
    url = api + "/" + job_id
    while meta["status"] in (
        "queued",
        "in_progress",
        "pending",
        "running",
        "processing",
    ):
        time.sleep(0.15)
        meta = fetch(opener, url, deadline)
        validate(meta.get("id") == job_id, "Polling returned a different request")
    if meta["status"] in ("failed", "cancelled", "canceled"):
        raise RemoteError(f"{job_id}: {meta.get('error')}")
    validate(
        meta["status"] == "completed", "Unknown response " + str(meta.get("status"))
    )
    done = time.monotonic()
    clip = fetch(opener, url + "/content", deadline, binary=True)
    total = time.monotonic() - start
    validate(len(clip) > 64 and b"ftyp" in clip[:64], "Missing MPEG-4 stream")
    return dict(
        job_id=job_id,
        server_s=meta.get("inference_time_s"),
        wall_completion_s=done - start,
        wall_with_fetch_s=total,
    ), clip
