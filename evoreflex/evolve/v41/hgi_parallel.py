"""Case-level HGI scheduling. No changes to plan, seed, simulator or scoring."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing
from pathlib import Path

from evoreflex.evolve.v3.contracts import digest, file_hash, freeze, read
from evoreflex.evolve.v4.hgi import make_plan, summarize, trials
from evoreflex.evolve.v4.probes import rollout
from evoreflex.evolve.v41 import Protocol, enabled


def probe_slots(config, port):
    """Keep the interaction endpoint exclusive when the two branches overlap."""
    protocol = config["protocol"]
    ports = config["collector_ports"]
    slots = config.get("collectors_per_port", 1)
    limit = protocol.get("max_concurrency", Protocol.max_concurrency)
    if (not enabled(config) or len(ports) != 2 or len(set(ports)) != 2 or port not in ports
            or type(slots) is not int or slots < 1 or type(limit) is not int or slots * len(ports) > limit):
        raise ValueError("Invalid V4.1 HGI endpoints or concurrency")
    # V4.2 completes HGI before splitting off the interaction service.
    if protocol.get("schema") == "evoreflex_v4_2":
        return ports * min(slots, 10)
    # A forced serial resume of an overlap-capable run can also use just the assigned port.
    active = [port] if protocol.get("parallel", Protocol.parallel) else ports
    return active * min(slots, 10)


def _case(folder, port, case, source, pending, factories=None, fresh=False):
    # Each spawned process has its own simulator, random state and websocket.
    if factories is None:
        from openpi_client.websocket_client_policy import WebsocketClientPolicy
        from evoreflex.envs.libero_env import LiberoTask
        from evoreflex.logs.schema import load_arrays
        make_policy, make_task = WebsocketClientPolicy, LiberoTask
    else:
        make_policy, make_task, load_arrays = factories
    if file_hash(source["arrays"]) != case["arrays_hash"]:
        raise ValueError("Changed HGI trajectory")
    arrays = load_arrays(Path(source["source"]).parent, source["episode_id"])
    if fresh:
        from ..v42.resources import replay_actions
        arrays = replay_actions(arrays)
    suite, tid, _, seed = case["case"]
    task = make_task(suite, tid, seed=seed, depth=True)
    try:
        if fresh and factories is None:
            task.env.seed(seed)
        policy = make_policy("127.0.0.1", port)
        try:
            for trial in pending:
                path = folder / "trials" / (digest(trial) + ".json")
                freeze(path, rollout(task, policy, case, arrays, trial))
                print(f"[HGI] port={port} saved={path.name}", flush=True)
        finally:
            # OpenPI WebsocketClientPolicy has no public close method.
            socket = getattr(policy, "_ws", None)
            if socket is not None:
                socket.close()
    finally:
        task.close()


def _dispatch(folder, jobs, slots, factories, *, fresh=False):
    # Largest remaining step budgets first. Refill only the slot that finished.
    queue = iter(sorted(jobs, key=lambda job: job[0]["budget"] * len(job[2]), reverse=True))
    workers = min(len(slots), len(jobs))
    if not workers:
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        active = {}

        def submit(port):
            job = next(queue, None)
            if job is not None:
                active[pool.submit(_case, folder, port, *job, factories, fresh)] = port

        for port in slots[:workers]:
            submit(port)
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()  # Fail closed. No summary or training on a partial probe set.
            for future in done:
                submit(active.pop(future))


def collect_parallel(folder, selected, request, port, *, factories=None):
    folder = Path(folder)
    slots = probe_slots(request["config"], port)
    fresh = request["config"]["protocol"].get("schema") == "evoreflex_v4_2"
    plan = make_plan(selected, request)
    freeze(folder / "plan.json", plan)
    rows = {row["event_id"]: row for row in selected}
    ordered = list(trials(plan))
    pending = {case["segment"]: [] for case in plan["cases"]}
    for trial in ordered:
        if not (folder / "trials" / (digest(trial) + ".json")).exists():
            pending[trial["segment"]].append(trial)
    jobs = []
    for case in plan["cases"]:
        missing = pending[case["segment"]]
        if missing:
            row = rows[case["event_id"]]
            source = {key: row[key] for key in ("arrays", "source", "episode_id")}
            if fresh:
                # Isolate simulator state and resume at trial granularity.
                jobs.extend((case, source, [trial]) for trial in missing)
            else:
                jobs.append((case, source, missing))
    unit = "trials" if fresh else "cases"
    print(f"[HGI] pending_{unit}={len(jobs)} trials={len(ordered)} "
          f"ports={slots[:min(len(jobs), len(slots))]}", flush=True)
    _dispatch(folder, jobs, slots, factories, fresh=fresh)
    results = [read(folder / "trials" / (digest(t) + ".json")) for t in ordered]
    return freeze(folder / "summary.json", summarize(plan, results))
