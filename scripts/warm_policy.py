"""Bounded local policy warmup that permits a slow first JAX compilation."""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
from openpi_client import msgpack_numpy
from websockets.sync.client import connect


def warm_policy(port: int, *, timeout: float = 210.0) -> dict:
    if not 1 <= port <= 65535 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("port and timeout must be valid positive values")
    started = time.monotonic()
    deadline = started + timeout

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError(f"policy {port} exceeded its {timeout}s warmup deadline")
        return seconds

    # The server's synchronous first inference can block its asyncio loop while
    # JAX compiles. A ping timeout must not abort that otherwise valid request.
    # Connection attempts, metadata and both replies share a finite deadline.
    while True:
        budget = remaining()
        try:
            connection = connect(
                f"ws://127.0.0.1:{port}", proxy=None,
                compression=None, max_size=None,
                ping_interval=None, ping_timeout=None,
                open_timeout=min(10.0, budget),
                close_timeout=min(2.0, timeout / 20.0),
            )
            break
        except ConnectionRefusedError:
            time.sleep(min(0.25, remaining()))

    observation = {
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "warm up",
    }
    packer = msgpack_numpy.Packer()
    timings, shapes = [], []
    with connection:
        metadata = msgpack_numpy.unpackb(connection.recv(timeout=remaining()))
        if not isinstance(metadata, dict):
            raise ValueError("policy metadata must be a mapping")
        for index in range(2):
            remaining()
            before = time.monotonic()
            connection.send(packer.pack(observation))
            message = connection.recv(timeout=remaining())
            if isinstance(message, str):
                raise RuntimeError(f"policy {port} returned an inference error: {message[:2000]}")
            result = msgpack_numpy.unpackb(message)
            if not isinstance(result, dict) or "actions" not in result:
                raise ValueError("policy reply has no actions")
            actions = np.asarray(result["actions"])
            if (actions.ndim != 2 or actions.shape[0] <= 0 or actions.shape[1] != 7
                    or not np.issubdtype(actions.dtype, np.number)
                    or not np.isrealobj(actions)
                    or not np.isfinite(actions).all()):
                raise ValueError("policy reply contains invalid or nonfinite actions")
            remaining()
            timings.append(round(time.monotonic() - before, 3))
            shapes.append(list(actions.shape))
            print(json.dumps({"port": port, "warmup_call": index + 1,
                              "seconds": timings[-1], "actions_shape": shapes[-1]}), flush=True)
    return {"port": port, "ok": True, "inference_seconds": timings,
            "actions_shapes": shapes, "elapsed_seconds": round(time.monotonic() - started, 3)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--timeout", type=float, default=210.0)
    args = parser.parse_args()
    print(json.dumps(warm_policy(args.port, timeout=args.timeout)), flush=True)
