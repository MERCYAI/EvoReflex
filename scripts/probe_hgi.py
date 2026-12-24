"""Dedicated LIBERO client. No S2 calls, report inventory or autonomous action labels."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from openpi_client.websocket_client_policy import WebsocketClientPolicy
    from evoreflex.envs.libero_env import LiberoTask
    from evoreflex.evolve.v3.contracts import read
    from evoreflex.evolve.v3.training import select_examples
    from evoreflex.evolve.v4.probes import collect
    from evoreflex.evolve.v41 import enabled
    from evoreflex.logs.schema import load_arrays
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--port", required=True, type=int)
    args = parser.parse_args()
    request = read(args.request)
    selected, _ = select_examples(request["events"], repair_links=request["repair_links"],
                                  v4=True, config=request["config"])
    if enabled(request["config"]):
        from evoreflex.evolve.v41.hgi_parallel import collect_parallel
        return collect_parallel(args.request.parent / "hgi", selected, request, args.port)
    collect(args.request.parent / "hgi", selected, request, WebsocketClientPolicy("127.0.0.1", args.port),
            LiberoTask, load_arrays)


if __name__ == "__main__":
    main()
