"""V3 controller guardrails, derived exclusively from public tool feedback."""
from __future__ import annotations

import hashlib
import json
import math
import re

AUTO_PHASES = frozenset({"fallback", "finish_recovery", "no_progress_recovery", "budget_recovery"})
UNCERTAIN = frozenset({"blocked", "unverified", "no_motion", "error"})
INSTRUCTIONS = (
    "\nTreat grasp depth and lift examples as optional. Omit optional numbers to use the active defaults. "
    "Use fresh views after uncertain contact, release or a blocked motion. A closed gripper is not proof "
    "of the target object. If a call was deferred, inspect the two current images before replanning. "
    "Do not repeat a failed action or finish proposal without identifying what changed."
)


def fingerprint(messages):
    """Hash the actual images and text before removing payloads from the trace."""
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def classify(event, done):
    """Execution status reports exceptions. Effect describes the weaker observable signal."""
    if event.get("status") != "ok":
        return "error"
    if done:
        return "task_done"
    if event["t_end"] <= event["t_start"]:
        return "no_motion"
    op = event["call"]["op"]
    before, after = event["holding_before"], event["holding_after"]
    if op == "grasp":
        return "contact_candidate" if after["candidate_holding"] else "unverified"
    if op == "place":
        return "release_attempted" if after["command"] == "open" else "blocked"
    if op == "vla_act":
        return "policy_executed"
    if (before["candidate_holding"] and after["command"] == "close"
            and not after["candidate_holding"]):
        return "unverified"
    # Legacy custom skills have a text return. Only inspect the result prefix, never the skill name.
    result = str(event.get("result", "")).partition(":")[2].strip().lower()
    if re.search(r"blocked|_guard\b|_guard_|no_close|no_release|no_motion|no_candidate|incomplete", result):
        return "blocked"
    if re.search(r"unverified|uncertain|not_verified|failed|no contact|no motion", result):
        return "unverified"
    return "executed"


def record_contact_segment(trace):
    """Retain a contiguous contact-preserving lead-in to a successful release.

    The episode outcome verifies completion. Contact signals alone never qualify.
    Do not span a policy handoff, an aborted motion, a release or an unobserved retry.
    """
    if not trace or trace[-1].get("kind") != "correction_segment":
        return
    tail = trace[-1]
    tools = [(i, e) for i, e in enumerate(trace) if e.get("kind") == "tool"]
    if not tools or tail["phase"] != "completion":
        return
    last = tools[-1][1]
    if (last["call"]["op"] != "place" or last.get("effect") != "task_done"
            or last["holding_after"]["command"] != "open" or not last["holding_before"]["candidate_holding"]):
        return
    end = last["t_start"]
    refs = []
    for index, event in reversed(tools[:-1]):
        if (event.get("phase") != "agent" or event.get("policy_steps") or event["t_end"] != end
                or event.get("effect") in UNCERTAIN or not event["holding_after"]["candidate_holding"]):
            return
        op = event["call"]["op"]
        end = event["t_start"]
        if end < tail["t_start"]:
            refs.append(index)
        if op == "grasp":
            if (end < tail["t_start"] and event.get("effect") == "contact_candidate"
                    and any(t.get("kind") == "agent_turn" and t.get("t_start") == tail["t_start"]
                            for t in trace[index + 1:])):
                retry = any(t.get("kind") == "tool" and t.get("effect") in UNCERTAIN
                            for t in trace[:index])
                trace.append(dict(kind="correction_segment", phase="recovery" if retry else "pre",
                                  t_start=end, t_end=tail["t_start"],
                                  evidence=dict(verified=True, source="monitor_observation",
                                                reason="continuous candidate contact before observed successful release",
                                                trace_indices=refs[::-1] + [tools[-1][0]])))
            return
        if op not in {"move_rel", "move_to_pixel", "rotate"} or not event["holding_before"]["candidate_holding"]:
            return


def restrict_policy(session, patches):
    """Use the same live conditions as activation, including operation-specific Code patches."""
    if session.route != "code_policy":
        return True
    from .patch_registry import applicable
    return any(p["capability_route"] == "code" and applicable(p, session, {"op": "vla_act"})
               for p in patches)


class Recovery:
    """Do not issue consecutive automatic takeovers without intervening agent action."""

    def __init__(self, limit, segment):
        self.base = limit
        self.segment = segment
        self.used = False
        self.misses = 0
        self.last_signal = ""
        self.reobservations = 0

    def record(self, event):
        effect = event["effect"]
        if event["phase"] in AUTO_PHASES:
            self.used = True
        elif effect in UNCERTAIN:
            self.misses += 1
            self.last_signal = f"{event['call']['op']} returned {effect}"
            self.reobservations += 1
        elif event["phase"] == "agent":
            self.misses = 0
            self.last_signal = ""
            self.used = False

    def extension(self, remaining, code_only):
        if self.base < 1 or remaining <= 0:
            return 0
        # At most four extra observations. Never enlarge the environment action budget.
        extra = math.ceil(remaining / max(1, 2 * self.segment))
        return min(4, extra, self.base, self.base if code_only else self.reobservations)

    def handoff(self, used, total):
        # Intervene only after repeated weak feedback. Preserve at least one reobservation first.
        return (not self.used and self.misses >= 2 and used > 0
                and total - used <= max(2 * self.segment, math.ceil(total / 3)))
