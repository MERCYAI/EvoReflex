"""Serve dense or LoRA checkpoints on loopback with seeded handoff probes."""

from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--policy-config", required=True, choices=("pi05_libero", "evoreflex_v3")
    )
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--openpi", required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.openpi) / "src"))
    # Confine the local policy service to loopback.
    from openpi.serving import websocket_policy_server as ws

    original = ws.WebsocketPolicyServer

    def local_server(*args, **kwargs):
        kwargs["host"] = "127.0.0.1"
        return original(*args, **kwargs)

    ws.WebsocketPolicyServer = local_server

    # Probe-only seed overrides do not alter ordinary requests or consume
    # the service's sampling RNG. The client requires an explicit acknowledgement.
    from openpi.policies import policy
    from evoreflex.evolve.v4.probes import install_seeded_inference

    install_seeded_inference(policy.Policy)
    if args.policy_config == "evoreflex_v3":
        from evoreflex.evolve.v3.openpi_adapter import build_config
        from openpi.training import config

        config._CONFIGS_DICT["evoreflex_v3"] = build_config(args.checkpoint)
    sys.argv = [
        "serve_policy.py",
        "--port",
        str(args.port),
        "policy:checkpoint",
        "--policy.config",
        args.policy_config,
        "--policy.dir",
        args.checkpoint,
    ]
    runpy.run_path(
        str(Path(args.openpi) / "scripts/serve_policy.py"), run_name="__main__"
    )


if __name__ == "__main__":
    main()
