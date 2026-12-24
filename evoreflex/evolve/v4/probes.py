"""Reconstruct each handback from the verified action prefix, then run S1 alone."""
from pathlib import Path

import numpy as np

from ..v3.contracts import digest, file_hash, freeze, read
from .hgi import make_plan, summarize, trials


def install_seeded_inference(policy_class):
    original = policy_class.infer

    def infer(self, obs, **kwargs):
        if "_hgi_seed" not in obs:
            return original(self, obs, **kwargs)
        obs = dict(obs)
        seed = int(obs.pop("_hgi_seed"))
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((self._model.action_horizon, self._model.action_dim), dtype=np.float32)
        state = self._rng
        try:
            result = original(self, obs, noise=noise)
        finally:
            self._rng = state
        return {**result, "_hgi_seed": seed}

    policy_class.infer = infer


def rollout(task, policy, case, arrays, trial):
    index, t = case["case"][2], trial["t"]
    native = task.max_steps
    if "recovery_start" in case:
        if (case["recovery_start"] != native or case["budget"] != native + 400
                or not native <= t < case["budget"] or trial["remaining"] != case["budget"] - t):
            raise ValueError("HGI recovery budget mismatch")
    elif native != case["budget"]:
        raise ValueError("HGI source, instruction or budget mismatch")
    if (task.instruction != case["instruction"] or
            index >= len(task.init_states) or t >= len(arrays["action"])):
        raise ValueError("HGI source, instruction or budget mismatch")
    obs = task.reset(index)
    for action in arrays["action"][:t]:
        obs, done, _ = task.step(action)
        if done:
            raise ValueError("HGI prefix terminated before the recorded handback")
    o = task.observation(obs)
    if not np.allclose(o["observation/state"], arrays["state"][t], atol=2e-4, rtol=0):
        raise ValueError("HGI replay did not reproduce proprioception")
    # Stored camera frames have undergone JPEG compression. Compare both views.
    for key in ("image", "wrist_image"):
        diff = abs(np.asarray(o["observation/"+key], np.float32) - arrays[key][t])
        if not np.isfinite(diff).all() or diff.mean() > 6.0:
            raise ValueError("HGI replay did not reproduce camera observations")
    rng = np.random.default_rng(trial["seed"])
    steps = 0
    while steps < trial["remaining"]:
        seed = int(rng.integers(0, 2**31))
        result = policy.infer({**o, "prompt": task.instruction, "_hgi_seed": seed})
        actions = np.asarray(result["actions"])
        if (result.get("_hgi_seed") != seed or actions.ndim != 2 or actions.shape[1] != 7
                or len(actions) < 10 or not np.isfinite(actions).all()):
            raise ValueError("Invalid or unseeded S1 response during HGI")
        for action in actions[:10]:
            obs, done, _ = task.step(action)
            steps += 1
            if done or steps == trial["remaining"]:
                return dict(trial=trial, success=bool(done), steps=steps)
        o = task.observation(obs)
    raise ValueError("Empty HGI continuation")


def collect(folder, selected, request, policy, make_task, load_arrays):
    folder = Path(folder)
    plan = make_plan(selected, request)
    freeze(folder / "plan.json", plan)
    rows = {r["event_id"]: r for r in selected}
    cases = {r["segment"]: r for r in plan["cases"]}
    results = []
    task, current = None, None
    try:
        for trial in trials(plan):
            path = folder / "trials" / (digest(trial) + ".json")
            if not path.exists():
                case = cases[trial["segment"]]
                row = rows[case["event_id"]]
                if current != trial["segment"]:
                    if task is not None:
                        task.close()
                        task = None
                    if file_hash(row["arrays"]) != row["arrays_hash"]:
                        raise ValueError("Changed HGI trajectory")
                    arrays = load_arrays(Path(row["source"]).parent, row["episode_id"])
                    suite, tid, _, seed = case["case"]
                    task = make_task(suite, tid, seed=seed, depth=True)
                    current = trial["segment"]
                freeze(path, rollout(task, policy, case, arrays, trial))
            results.append(read(path))
    finally:
        if task is not None:
            task.close()
    return freeze(folder / "summary.json", summarize(plan, results))
