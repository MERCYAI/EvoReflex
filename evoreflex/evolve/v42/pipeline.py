"""Run one dependent chain per failure group on shared Harness workers."""

from concurrent.futures import FIRST_COMPLETED, wait

from ..v3.contracts import digest, freeze, read


class HarnessPipeline:
    """Group coordinators wait for work. Collector workers never wait on their own pool."""

    def __init__(self, directory, collectors, limit):
        self.folder = directory / "retests"
        self.collectors = collectors
        self.limit = limit

    def run(self, coordinators, groups, advance):
        """A group advances only after its own review, with no cross-group fence."""
        by_wave = [[] for _ in range(4)]
        pending = {}
        used = 0

        def submit(group, wave):
            pending[coordinators.submit(advance, group, wave)] = group, wave

        if len({g["id"] for g in groups}) != len(groups):
            raise ValueError("Duplicate Harness group")
        for group in groups:
            submit(group, 0)
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                # Do not issue another stage if a ready task raised an exception.
                ready = [(pending.pop(future), future.result()) for future in done]
                for (group, wave), (executions, patches, closed) in ready:
                    used += executions
                    by_wave[wave].extend(patches)
                    if not closed and wave + 1 < len(by_wave):
                        submit(group, wave + 1)
        except BaseException:
            for future in pending:
                future.cancel()
            raise
        self._seal_plans(by_wave)
        return used

    def _submit_arms(self, order, execute, finish):
        """Submit both roles, leaving all waits on the group coordinator."""
        arms = {role: self.collectors.submit(execute, role) for role in order}

        def join():
            rows = {role: future.result() for role, future in arms.items()}
            # Starts and finishes may race. Only the submission order is known.
            return finish(rows) | {"submission_order": order, "parallel_arms": True}

        return join

    def dispatch(self, wave, block, pid, jobs, unavailable, trial, *, parallel_arms=False):
        """Admit the technical check first, then complete pairs in stable plan order.

        The journal inside each trial already persists individual arms. Replaying
        a partially executed block therefore reuses the completed arm receipts.
        """
        if set(jobs) - {pid}:
            raise ValueError("A pipeline review must belong to one patch")
        label = f"wave_{wave}_block_{block}"
        freeze(
            self.folder / "parts" / label / (pid + ".json"),
            dict(jobs=dict(jobs), unavailable=unavailable),
        )
        plan = jobs.get(pid, ())
        if not plan:
            return {}
        results = []
        while len(results) < len(plan):
            start = len(results)
            width = 1 if block == 0 and start == 0 else self.limit
            stop = min(start + width, len(plan))
            # Admit a deterministic prefix. Completion order cannot change which
            # siblings count after a technical block. The reviewer charges every
            # admitted pair and excludes observations after the first blocker.
            joins = []
            for slot in range(start, stop):
                job = plan[slot]
                freeze(
                    self.folder / "dispatch" / label / (digest([pid, slot]) + ".json"),
                    dict(pid=pid, slot=slot, job=digest(job)),
                )
                if parallel_arms:
                    joins.append(trial(pid, *job, dispatch_arms=self._submit_arms))
                else:
                    joins.append(self.collectors.submit(trial, pid, *job).result)
            # Issue every admitted pair before waiting for either role. Never
            # submit a worker that blocks on a second task in the same pool.
            results.extend(join() for join in joins)
            if any(row["blocked"] for row in results[start:]):
                break
        return {pid: results}

    def _seal_plans(self, by_wave):
        """Publish the usual wave manifests only after all contributors have joined."""
        for wave, patches in enumerate(by_wave):
            for block in range(2):
                label = f"wave_{wave}_block_{block}"
                jobs, unavailable = {}, []
                for pid in sorted(patches):
                    plan = read(self.folder / "parts" / label / (pid + ".json"))
                    jobs.update(plan["jobs"])
                    unavailable.extend(plan["unavailable"])
                freeze(
                    self.folder / (label + ".json"),
                    dict(jobs=jobs, unavailable=unavailable),
                )
