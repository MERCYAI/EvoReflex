"""Collect LIBERO episodes and record interventions for the round engine.

Start a local OpenPI policy service with scripts/serve_policy.py. Hybrid
collection also requires an inference endpoint configured by the coordinator.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib

import tyro

from evoreflex.envs.libero_env import LiberoTask
from evoreflex.harness.rules import HarnessConfig
from evoreflex.harness.runner import EpisodeRunner, RunConfig
from evoreflex.harness.vlm import VLMClient
from evoreflex.logs.schema import EpisodeWriter


@dataclasses.dataclass
class Args:
    out: str
    mode: str = "s1"  # s1 | harness
    suite: str = "libero_10"
    task_ids: tuple[int, ...] = ()  # empty = all tasks in the suite
    episodes_per_task: int = 10
    episode_offset: int = 0  # first initial-state index (RoboEvo² LIBERO-PRO protocol: states 10-19 -> offset 10)
    stage: str = "S0"
    seed: int = 7
    policy_host: str = "127.0.0.1"
    policy_port: int = 8000
    policy_version: str = "pi05_libero"
    vlm_url: str = "http://127.0.0.1:8100/v1"
    vlm_model: str = "Qwen3.5-9B"
    vlm_api_key_env: str | None = (
        None  # hosted System 2 (e.g. ASTRA_API_KEY); None = local vLLM
    )
    vlm_base_url_env: str | None = (
        None  # read the endpoint from this env var instead of --vlm-url (e.g. ASTRA_BASE_URL)
    )
    vlm_reasoning_effort: str | None = (
        None  # hosted reasoning models: low at runtime for latency/cost
    )
    vlm_max_tokens: int = 512
    harness: str = "configs/harness_c0.yaml"
    save_arrays: bool = True
    # LIBERO-Plus: path to benchmark/task_classification.json; labels each episode with
    # "<category>/L<difficulty>" (json ids are 1-based, task ids 0-based)
    task_meta: str | None = None
    # resume: skip (suite, task, init state) episodes already logged anywhere under this directory
    resume_root: str | None = None
    start_mode: str = "hybrid"
    memory_only: bool = False
    execution_route: str = "code_policy"
    action_budget: int | None = None  # upper cap; never extends the native task horizon
    repair_memory: str = ""
    allow_candidate_repair_memory: bool = False
    training_demo: str = ""
    fail_on_infrastructure_error: bool = True


def _done_episodes(root: str, suite: str, offset: int) -> set[tuple[int, int]]:
    """(task_id, init_state_index) already logged under root. Old logs without the index are
    sequential per task within one file, so their index is offset + position."""
    done = set()
    for f in pathlib.Path(root).rglob("episodes.jsonl"):
        pos: dict[int, int] = {}
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            if ep["task_suite"] != suite:
                continue
            tid = ep["task_id"]
            idx = ep.get("init_state_index")
            if idx is None:
                idx = offset + pos.get(tid, 0)
            pos[tid] = pos.get(tid, 0) + 1
            done.add((tid, idx))
    return done


def main(args: Args) -> None:
    import os

    from libero.libero import benchmark
    from openpi_client import websocket_client_policy

    if args.memory_only and (
        args.mode != "s1"
        or args.stage != "v4_report"
        or args.start_mode != "standalone"
    ):
        raise ValueError("Invalid M S1-only execution request")
    policy_type = websocket_client_policy.WebsocketClientPolicy
    if (
        args.stage == "v4_report"
        and os.environ.get("EVOREFLEX_V42")
        and args.policy_host == "127.0.0.1"
    ):
        from evoreflex.evolve.v42.report_policy import ReportPolicy

        policy_type = ReportPolicy
    policy = policy_type(args.policy_host, args.policy_port)
    vlm = h = None
    if args.mode == "harness":
        url = (
            os.environ[args.vlm_base_url_env] if args.vlm_base_url_env else args.vlm_url
        )
        vlm = VLMClient(
            url,
            args.vlm_model,
            api_key_env=args.vlm_api_key_env,
            reasoning_effort=args.vlm_reasoning_effort,
            max_tokens=args.vlm_max_tokens,
        )
        h = HarnessConfig.load(args.harness)
        from evoreflex.harness.runtime_support import ROUTES

        if args.execution_route not in ROUTES:
            raise ValueError("unknown execution route")
        h.execution_route = args.execution_route
        if args.repair_memory:
            h.repair_memory_path = args.repair_memory
        h.allow_candidate_repair_memory = args.allow_candidate_repair_memory
        if args.training_demo:
            h.training_demo_path = args.training_demo
    runner = EpisodeRunner(
        policy,
        vlm,
        h,
        RunConfig(
            stage=args.stage,
            seed=args.seed,
            policy_version=args.policy_version,
            start_mode=args.start_mode,
            replan_steps=10 if args.stage.startswith("v4_") else 5,
        ),
    )
    writer = EpisodeWriter(args.out)

    meta = {}
    if args.task_meta:
        rows = json.loads(pathlib.Path(args.task_meta).read_text())[args.suite]
        meta = {r["id"] - 1: f"{r['category']}/L{r['difficulty_level']}" for r in rows}
    n_tasks = benchmark.get_benchmark_dict()[args.suite]().n_tasks
    task_ids = args.task_ids or tuple(range(n_tasks))
    done = (
        _done_episodes(args.resume_root, args.suite, args.episode_offset)
        if args.resume_root
        else set()
    )
    summary = {}
    for tid in task_ids:
        try:
            task = LiberoTask(
                args.suite,
                tid,
                seed=args.seed,
                depth=(h is not None and h.mode == "code"),
            )
        except Exception as e:  # e.g. LIBERO-Plus task whose assets are missing
            if args.fail_on_infrastructure_error:
                raise RuntimeError(f"cannot initialize task {args.suite}:{tid}") from e
            logging.warning(
                "skip task %d (%s): %s: %s",
                tid,
                meta.get(tid, "-"),
                type(e).__name__,
                e,
            )
            continue
        if args.action_budget is not None:
            if args.action_budget <= 0:
                task.close()
                raise ValueError("action budget must be positive")
            task.max_steps = min(task.max_steps, args.action_budget)
        runner.cfg.perturbation = meta.get(tid)
        succ = 0
        todo = [
            k
            for k in range(
                args.episode_offset, args.episode_offset + args.episodes_per_task
            )
            if (tid, k) not in done
        ]
        if not todo:
            task.close()
            continue
        for k in todo:
            if args.mode == "s1":
                log, arrays = (
                    runner.run_s1(task, k, memory_only=True)
                    if args.memory_only
                    else runner.run_s1(task, k)
                )
            elif h is not None and h.mode == "agent":
                log, arrays = runner.run_agent(task, k)
            elif h is not None and h.mode == "code":
                from evoreflex.harness.code_agent import run_code

                log, arrays = run_code(runner, task, k)
            else:
                log, arrays = runner.run_harness(task, k)
            log.init_state_index = k
            writer.write(log, arrays if args.save_arrays else {})
            if args.fail_on_infrastructure_error and log.exit_reason in {
                "api_error",
                "policy_error",
                "environment_error",
                "runtime_error",
            }:
                task.close()
                raise RuntimeError(
                    f"episode infrastructure failure: {log.exit_reason}; record retained for diagnosis"
                )
            succ += log.success
            logging.info(
                "task %d ep %d success=%s steps=%d interventions=%d vlm_calls=%d",
                tid,
                k,
                log.success,
                log.num_steps,
                len(log.interventions),
                log.vlm_calls,
            )
        summary[f"{args.suite}/{tid}"] = succ / len(todo)
        task.close()
        logging.info(
            "task %d (%s) success rate %.2f",
            tid,
            meta.get(tid, "-"),
            summary[f"{args.suite}/{tid}"],
        )

    summary["mean"] = sum(v for v in summary.values() if isinstance(v, float)) / max(
        1, len(summary)
    )
    if vlm is not None:
        summary["vlm_calls"], summary["vlm_usage"] = vlm.calls, vlm.usage
    if meta:
        summary["by_task_label"] = {
            k: meta.get(int(k.split("/")[1])) for k in list(summary) if "/" in k
        }
    pathlib.Path(args.out, "summary.json").write_text(json.dumps(summary, indent=1))
    logging.info("mean success %.3f", summary["mean"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main(tyro.cli(Args))
