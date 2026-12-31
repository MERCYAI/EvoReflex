"""Run one dependent chain per failure group on shared Harness workers."""

from concurrent.futures import FIRST_COMPLETED, wait


class HarnessPipeline:
    """Group coordinators wait for work. Collector workers never wait on their own pool."""

    def run(self, coordinators, groups, advance):
        """A group advances only after its own review, with no cross-group fence."""
        pending = {}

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
                for (group, wave), closed in ready:
                    if not closed and wave + 1 < 4:
                        submit(group, wave + 1)
        except BaseException:
            for future in pending:
                future.cancel()
            raise
