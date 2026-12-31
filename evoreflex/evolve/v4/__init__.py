"""EvoReflex V4. The engine and low-level runtime are shared with V3.3."""

from dataclasses import dataclass
from ..v3.contracts import Protocol as BaseProtocol

SCHEMA = "evoreflex_v4"


@dataclass(frozen=True)
class Protocol(BaseProtocol):
    schema: str = SCHEMA
    runtime_model: str = "gpt-6.2-sol"
