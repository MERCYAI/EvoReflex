"""Bound connection setup for the local OpenPI service used in formal reports."""

import logging
import random
import time
from contextlib import suppress

from openpi_client import msgpack_numpy
from openpi_client.websocket_client_policy import WebsocketClientPolicy
from websockets.exceptions import ConnectionClosedError, InvalidMessage
from websockets.sync.client import connect

OPEN_TIMEOUT = 60.0
SETUP_TIMEOUT = 210.0
ATTEMPTS = 4
_jitter = random.SystemRandom()


class ReportPolicy(WebsocketClientPolicy):
    """Retry only the handshake and metadata, before any observation is sent."""

    def _wait_for_server(self):
        deadline = time.monotonic() + SETUP_TIMEOUT
        headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
        logging.info("Local policy setup: timeout=%gs attempts=%d deadline=%gs",
                     OPEN_TIMEOUT, ATTEMPTS, SETUP_TIMEOUT)
        for attempt in range(1, ATTEMPTS + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            conn = None
            ready = False
            try:
                conn = connect(
                    self._uri, proxy=None, compression=None, max_size=None,
                    additional_headers=headers, open_timeout=min(OPEN_TIMEOUT, remaining),
                    close_timeout=2.0,
                )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("OpenPI setup deadline exceeded")
                packet = conn.recv(timeout=min(OPEN_TIMEOUT, remaining))
                metadata = msgpack_numpy.unpackb(packet)
                if not isinstance(metadata, dict):
                    raise ValueError("Invalid OpenPI metadata")
                ready = True
                return conn, metadata
            except (TimeoutError, ConnectionError, ConnectionClosedError, InvalidMessage) as exc:
                # A peer that times out mid-upgrade can close without an HTTP reply.
                if isinstance(exc, InvalidMessage) and not isinstance(exc.__cause__, (EOFError, ConnectionError)):
                    raise
                logging.warning("Local policy setup attempt %d/%d failed (%s)",
                                attempt, ATTEMPTS, type(exc).__name__)
                if attempt == ATTEMPTS:
                    raise
            finally:
                if conn is not None and not ready:
                    with suppress(Exception):
                        conn.close()
            # Avoid synchronizing collectors or changing the simulation's random stream.
            delay = 2 ** attempt + _jitter.uniform(0, 1)
            if time.monotonic() + delay >= deadline:
                break
            time.sleep(delay)
        raise TimeoutError("OpenPI connection setup exhausted its time budget")
