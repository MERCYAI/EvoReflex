"""EvoReflex V4. The engine and low-level runtime are shared with V3.3."""

from dataclasses import dataclass
from ..v3.contracts import Protocol as BaseProtocol

SCHEMA = "evoreflex_v4"


@dataclass(frozen=True)
class Protocol(BaseProtocol):
    schema: str = SCHEMA
    runtime_model: str = "gpt-6.2-sol"
    # Additional episodes, not pairs. Each block runs two paired repetitions.
    retest_budget: int = 80

    def validate_retest_budget(self):
        if type(self.retest_budget) is not int or self.retest_budget < 0 or self.retest_budget % 4:
            raise ValueError("retest_budget must be a nonnegative multiple of four episodes")

    def validate(self):
        self.validate_retest_budget()
        return super().validate()
