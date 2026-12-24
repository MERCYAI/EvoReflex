"""Per-round API reservations shared by collector processes and the coordinator.

The tariff and ceiling are the previous experiment's accounting assumptions.
All arithmetic uses integer micro-USD. Failed requests with missing usage retain
the full reservation. No prompts, credentials or response content are logged.
"""

import json
import os
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
import time

RATES = {"gpt-6.2-sol": (2, 10, 4096), "gpt-6.3-astra": (8, 40, 16384)}
MAX_INPUT, MAX_OUTPUT = 922000, 128000
ENV = "EVOREFLEX_V42_BUDGET"


class BudgetStop(RuntimeError):
    """Do not turn a spending pause into a task failure or retry."""


def limit_for(config):
    limit = config.get("round_wallet_limit", 300)
    if type(limit) is not int or not 1 <= limit <= 10**9:
        raise ValueError("Expected a positive integer round wallet limit")
    for key, model in (
        ("runtime_max_tokens", "gpt-6.2-sol"),
        ("proposer_max_tokens", "gpt-6.3-astra"),
    ):
        maximum = RATES[model][2]
        value = config.get(key, maximum)
        if type(value) is not int or not 0 < value <= maximum:
            raise ValueError(f"Invalid {key} for the V4.2 tariff")
    return limit


def charge(model, inputs, outputs):
    unit_in, unit_out, _ = RATES[model]
    if inputs > 272000:
        unit_in *= 2
        unit_out = unit_out * 3 // 2
    return inputs * unit_in + outputs * unit_out


def context(root, number, config, stage, attempt=None):
    folder = Path(root) / f"round_{number}"
    return dict(
        path=str((folder / "api_budget.sqlite").resolve()),
        stage=stage,
        limit=limit_for(config),
        attempt=str(attempt.resolve()) if attempt else None,
    )


@contextmanager
def transaction(spec):
    path = Path(spec["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use the default rollback journal for a single shared Linux filesystem.
    with closing(sqlite3.connect(path, timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS budget(
            id INTEGER PRIMARY KEY, cap INTEGER, debited INTEGER, held INTEGER, stopped TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS calls(
            id INTEGER PRIMARY KEY, stage TEXT, model TEXT, requested INTEGER, start REAL,
            amount INTEGER, status TEXT, input INTEGER, output INTEGER, cached INTEGER)""")
        cap = spec["limit"] * 2500000  # 0.4 wallet units per standard dollar
        db.execute("INSERT OR IGNORE INTO budget VALUES(1,?,0,0,NULL)", (cap,))
        if db.execute("SELECT cap FROM budget").fetchone() != (cap,):
            raise BudgetStop("Round wallet binding changed")
        yield db


def wait_marker(folder, started):
    if folder is None:
        return
    path = Path(folder) / "budget_wait.json"
    value = json.loads(path.read_text()) if path.exists() else {"elapsed": 0.0}
    if started:
        value["since"] = time.monotonic()
    else:
        value["elapsed"] += time.monotonic() - value.pop("since")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value))
    os.replace(tmp, path)


def wait_seconds(folder):
    path = Path(folder) / "budget_wait.json"
    if not path.exists():
        return 0.0
    value = json.loads(path.read_text())
    return value["elapsed"] + (
        time.monotonic() - value["since"] if "since" in value else 0.0
    )


def reserve(spec, model, requested):
    if (
        model not in RATES
        or type(requested) is not int
        or not 0 < requested <= RATES[model][2]
    ):
        raise BudgetStop("Unpriced model or output limit")
    hold = charge(model, MAX_INPUT, MAX_OUTPUT)
    waiting = False
    try:
        while True:
            with transaction(spec) as db:
                cap, used, held, stopped = db.execute(
                    "SELECT cap,debited,held,stopped FROM budget"
                ).fetchone()
                if stopped or used + hold > cap:
                    raise BudgetStop(
                        stopped or "Insufficient round budget for a full request"
                    )
                if used + held + hold <= cap:
                    cursor = db.execute(
                        "INSERT INTO calls(stage,model,requested,start,amount,status) VALUES(?,?,?,?,?,'pending')",
                        (spec["stage"], model, requested, time.time(), hold),
                    )
                    db.execute("UPDATE budget SET held=held+?", (hold,))
                    return cursor.lastrowid
                (oldest,) = db.execute(
                    "SELECT min(start) FROM calls WHERE status='pending'"
                ).fetchone()
                if oldest is None or time.time() - oldest > 1100:
                    raise BudgetStop(
                        "Unresolved API reservations require reconciliation"
                    )
            if not waiting:
                wait_marker(spec["attempt"], True)
                waiting = True
            time.sleep(0.5)
    finally:
        if waiting:
            wait_marker(spec["attempt"], False)


def settle(spec, uid, response):
    usage = getattr(response, "usage", None)
    returned = getattr(response, "model", None)
    inputs = getattr(usage, "prompt_tokens", None)
    outputs = getattr(usage, "completion_tokens", None)
    cached = getattr(
        getattr(usage, "prompt_tokens_details", None), "cached_tokens", None
    )
    with transaction(spec) as db:
        result = db.execute(
            "SELECT model,amount FROM calls WHERE id=? AND status='pending'", (uid,)
        ).fetchone()
        if result is None:
            raise BudgetStop("Unknown or already settled reservation")
        model, hold = result
        known = (
            isinstance(returned, str)
            and (returned == model or returned.startswith(model + "-"))
            and type(inputs) is int
            and 0 <= inputs <= MAX_INPUT
            and type(outputs) is int
            and 0 <= outputs <= MAX_OUTPUT
        )
        if not known:
            inputs = outputs = None
        if not known or type(cached) is not int or not 0 <= cached <= inputs:
            cached = None
        amount = charge(model, inputs, outputs) if known else hold
        db.execute(
            "UPDATE calls SET amount=?,status=?,input=?,output=?,cached=? WHERE id=?",
            (
                amount,
                "confirmed" if known else "unconfirmed",
                inputs,
                outputs,
                cached,
                uid,
            ),
        )
        db.execute("UPDATE budget SET held=held-?,debited=debited+?", (hold, amount))
        if not known and response is not None:
            db.execute("UPDATE budget SET stopped='Unexpected model or usage receipt'")
    if not known and response is not None:
        raise BudgetStop("Unexpected model or usage receipt")


def guarded_create(create, spec, **kwargs):
    if spec is None:
        return create(**kwargs)
    try:
        uid = reserve(spec, kwargs["model"], kwargs["max_completion_tokens"])
        try:
            result = create(**kwargs)
        except BaseException:
            settle(spec, uid, None)
            raise
        settle(spec, uid, result)
        return result
    except (BudgetStop, sqlite3.Error) as exc:
        if spec["attempt"]:
            (Path(spec["attempt"]) / "budget_stop.txt").write_text(
                str(exc), encoding="utf-8"
            )
        raise


def summary(folder):
    path = Path(folder) / "api_budget.sqlite"
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        cap, used, held, stopped = db.execute(
            "SELECT cap,debited,held,stopped FROM budget"
        ).fetchone()
        rows = [
            dict(
                stage=stage,
                model=model,
                status=status,
                calls=count,
                wallet_micro=(amount * 2 + 4) // 5,
                input_tokens=i,
                output_tokens=o,
                cached_input_tokens=c,
            )
            for stage, model, status, count, amount, i, o, c in db.execute(
                """SELECT stage,model,status,count(*),sum(amount),sum(input),sum(output),sum(cached)
                       FROM calls GROUP BY stage,model,status ORDER BY stage,model,status"""
            )
        ]
    return dict(
        limit_wallet_micro=cap * 2 // 5,
        debited_wallet_micro=(used * 2 + 4) // 5,
        reserved_wallet_micro=(held * 2 + 4) // 5,
        stopped=stopped,
        calls_by_stage=rows,
    )
