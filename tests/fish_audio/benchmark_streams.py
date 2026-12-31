"""Benchmark independent Fish SSE streams with Python's standard library."""
import argparse
import base64
import concurrent.futures
import json
import subprocess
import threading
import time
import urllib.request

TEXTS = (
    "The first train left the station before sunrise. At the next stop, "
    "the conductor climbed down and waved at the children on the platform.",
    "I found a silver key under the garden bench this morning.",
    "Please put the green cups on the shelf by the kitchen window.",
    "We will arrive at the library in twenty minutes.",
)


def speech(args, index, barrier=None, cancel=False):
    payload = dict(model=args.model, input=TEXTS[index], stream_format="sse",
                   response_format="pcm", options={"seed": str(51 + index)})
    if args.voice:
        payload["voice"] = args.voice
    req = urllib.request.Request(args.url + "/v1/audio/speech", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    if barrier:
        barrier.wait(timeout=10)
        time.sleep(args.stagger_ms * index / 1000)
    start = time.monotonic()
    first = last = None
    chunks = samples = 0
    max_gap = min_buffer = 0
    done = False
    with urllib.request.urlopen(req, timeout=120) as stream:
        for raw in stream:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if "error" in event or event.get("type") == "error":
                raise RuntimeError(event)
            if event.get("type") == "speech.audio.done":
                done = True
                break
            if event.get("type") != "speech.audio.delta":
                continue
            pcm = base64.b64decode(event["audio"], validate=True)
            if not pcm or len(pcm) % 2:
                raise ValueError("invalid PCM16 payload")
            now = time.monotonic()
            first = first or now
            max_gap = max(max_gap, now - (last or now))
            min_buffer = max(min_buffer, now - first - samples / args.sample_rate)
            last = now
            chunks += 1
            samples += len(pcm) // 2
            if cancel:
                return {"client": index, "cancelled_after_first_delta": True}
    end = time.monotonic()
    if not done or not samples:
        raise RuntimeError("incomplete SSE response")
    audio = samples / args.sample_rate
    return dict(client=index, chunks=chunks, ttfa_ms=round(1000 * (first - start), 1),
                max_gap_ms=round(1000 * max_gap, 1), min_buffer_ms=round(1000 * min_buffer, 1),
                audio_s=round(audio, 3), wall_s=round(end - start, 3), rtf=round((end - start) / audio, 3),
                first=first, last=last)


def sample_vram(device, stop, peaks):
    while not stop.is_set():
        try:
            raw = subprocess.check_output(
                ["nvidia-smi", "-i", device, "--query-gpu=memory.used",
                 "--format=csv,noheader,nounits"], timeout=3, stderr=subprocess.DEVNULL)
            peaks.append(int(raw.strip()))
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        stop.wait(0.1)


def measure(args, count, cancel=False):
    stop = threading.Event()
    peaks = []
    monitor = threading.Thread(target=sample_vram, args=(args.gpu, stop, peaks))
    monitor.start()
    try:
        barrier = threading.Barrier(count)
        with concurrent.futures.ThreadPoolExecutor(count) as pool:
            futures = [pool.submit(speech, args, i, barrier, cancel and i == 1) for i in range(count)]
            results = [f.result() for f in futures]
    finally:
        stop.set()
        monitor.join()
    completed = [r for r in results if "first" in r]
    overlap = min(r.pop("last") for r in completed) - max(r.pop("first") for r in completed)
    print(json.dumps(dict(concurrency=count, gpu_peak_mib=max(peaks, default=None),
                          all_streams_overlap_ms=round(1000 * max(0, overlap), 1) if len(completed) > 1 else None,
                          streams=results)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8092")
    parser.add_argument("--model", default="fish-s2-pro")
    parser.add_argument("--voice")
    parser.add_argument("--sample-rate", type=int, default=44100)
    parser.add_argument("--gpu", default="0", help="nvidia-smi GPU index or UUID")
    parser.add_argument("--stagger-ms", type=int, default=0)
    parser.add_argument("--max-clients", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--check-disconnect", action="store_true")
    args = parser.parse_args()
    if args.sample_rate <= 0 or args.stagger_ms < 0:
        parser.error("expected a positive sample rate and nonnegative stagger")
    speech(args, 1)  # warm up the model before measuring
    with urllib.request.urlopen(args.url + "/v1/models", timeout=10) as response:
        model = next(m for m in json.load(response)["data"] if m["id"] == args.model)
    print(json.dumps({k: model.get(k) for k in ("id", "slots", "max_parallel_slots")}), flush=True)
    for n in range(1, args.max_clients + 1):
        measure(args, n)
    if args.check_disconnect:
        measure(args, 2, cancel=True)
        measure(args, 1)  # ensure the model still responds


if __name__ == "__main__":
    main()
