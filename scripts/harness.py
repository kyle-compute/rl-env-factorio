"""Rollout harness against a headless Factorio server with the `trial` mod.

Single-server usage:
    python scripts/harness.py smoke      # determinism + non-zero reward sanity
    python scripts/harness.py seeds      # seeded reset repeatability sanity
    python scripts/harness.py rollout    # one default rollout, prints reward

Parallel-pool usage (used by training/eval to dispatch rollouts across workers):
    from harness import ServerPool
    with ServerPool(n_workers=4) as pool:
        for w in pool.workers:
            cmd_json(w.client, "/trial_state")
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import factorio_rcon

FACTORIO_DIR = Path.home() / "factorio"
BIN          = FACTORIO_DIR / "bin/x64/factorio"
SAVE         = FACTORIO_DIR / "saves/trial.zip"
SETTINGS     = Path.home() / "factorio-server-settings.json"
LOG_DIR      = Path.home() / "Desktop/fun/logs"
HOST_MODS    = FACTORIO_DIR / "mods"

RCON_PORT = 27015
GAME_PORT = 34197
RCON_PWD  = "trialpw"

LOG_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class Server:
    proc: subprocess.Popen
    log_path: Path
    rcon_port: int = RCON_PORT
    worker_dir: Path | None = None

    def kill(self) -> None:
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            self.proc.wait()


def _ensure_worker_dir(worker_dir: Path) -> tuple[Path, Path]:
    """Set up an isolated write-data dir for a Factorio worker.

    Factorio acquires a process-wide lock on its write-data dir, so concurrent
    workers need separate ones. Static parts (read-only data, saves, host
    mods) stay shared via symlinks; only writable state (mod cache, lock,
    player-data) lives under the worker dir.

    Returns (config_path, mods_dir). Pass `--config <config_path>` and
    `--mod-directory <mods_dir>` to factorio.
    """
    worker_dir.mkdir(parents=True, exist_ok=True)

    # mod dir: symlink the trial mod back to host mod dir, copy mod-list.json.
    mods_dir = worker_dir / "mods"
    mods_dir.mkdir(exist_ok=True)
    trial_link = mods_dir / "trial"
    if not (trial_link.is_symlink() or trial_link.exists()):
        trial_link.symlink_to(HOST_MODS / "trial")
    mod_list = mods_dir / "mod-list.json"
    host_mod_list = HOST_MODS / "mod-list.json"
    if host_mod_list.exists():
        mod_list.write_text(host_mod_list.read_text())

    # config: explicit absolute paths so Factorio does not fall back to its
    # binary-relative defaults (which would re-acquire the host lock).
    config_dir = worker_dir / "config"
    config_dir.mkdir(exist_ok=True)
    config_path = config_dir / "config.ini"
    config_path.write_text(
        "; version=13\n"
        "[path]\n"
        f"read-data={FACTORIO_DIR / 'data'}\n"
        f"write-data={worker_dir}\n"
        "[general]\n"
        "locale=auto\n"
    )
    return config_path, mods_dir


def boot(rcon_port: int = RCON_PORT, worker_dir: Path | None = None,
         settings: Path = SETTINGS, save: Path = SAVE) -> Server:
    log_path = LOG_DIR / f"server_{rcon_port}_{int(time.time()*1000)}.log"
    fh = log_path.open("wb")
    args = [
        str(BIN),
        "--start-server", str(save),
        "--rcon-port", str(rcon_port),
        "--rcon-password", RCON_PWD,
        "--server-settings", str(settings),
        "--port", str(GAME_PORT + (rcon_port - RCON_PORT)),
    ]
    if worker_dir is not None:
        config_path, mods_dir = _ensure_worker_dir(worker_dir)
        args += ["--config", str(config_path), "--mod-directory", str(mods_dir)]
    proc = subprocess.Popen(
        args,
        stdout=fh, stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    deadline = time.time() + 90
    while time.time() < deadline:
        if proc.poll() is not None:
            fh.close()
            raise RuntimeError(f"factorio exited early; see {log_path}")
        text = log_path.read_text(errors="replace")
        if "Hosting game at IP ADDR" in text or "Own address is" in text or "Hosting game" in text:
            return Server(proc=proc, log_path=log_path, rcon_port=rcon_port, worker_dir=worker_dir)
        time.sleep(0.2)
    proc.kill()
    fh.close()
    raise RuntimeError(f"factorio never reported Hosting game; see {log_path}")


def connect(port: int = RCON_PORT) -> factorio_rcon.RCONClient:
    last_err = None
    for _ in range(60):
        try:
            c = factorio_rcon.RCONClient("127.0.0.1", port, RCON_PWD)
            c.send_command("/trial_tick")
            return c
        except Exception as e:
            last_err = e
            time.sleep(0.25)
    raise RuntimeError(f"rcon never came up on port {port}: {last_err}")


def cmd(client: factorio_rcon.RCONClient, line: str) -> str:
    return (client.send_command(line) or "").strip()


def cmd_json(client: factorio_rcon.RCONClient, line: str) -> dict:
    raw = cmd(client, line)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        raise RuntimeError(f"non-json reply to {line!r}: {raw!r}")


@contextmanager
def server():
    s = boot()
    try:
        yield s
    finally:
        s.kill()


def wait_for_ticks(client, target_tick: int, poll_s: float = 0.2, max_wait_s: float = 600):
    deadline = time.time() + max_wait_s
    while True:
        t = int(cmd(client, "/trial_tick"))
        if t >= target_tick:
            return t
        if time.time() > deadline:
            raise TimeoutError(f"only at tick {t}, target {target_tick}")
        time.sleep(poll_s)


def rollout(client, actions: list[str], k_ticks: int = 3 * 60 * 60, speed: float = 64.0) -> dict:
    """One rollout against an already-booted server.

    Resets the world to the frozen starter, applies actions while paused,
    then runs k_ticks at `speed` and returns reward telemetry.
    """
    cmd_json(client, "/trial_pause 1")
    cmd_json(client, "/trial_reset")
    for line in actions:
        cmd_json(client, line)
    tick0 = int(cmd(client, "/trial_tick"))
    cmd_json(client, f"/trial_speed {speed}")
    cmd_json(client, "/trial_pause 0")
    target = tick0 + k_ticks
    final_tick = wait_for_ticks(client, target)
    cmd_json(client, "/trial_pause 1")
    stats = cmd_json(client, "/trial_stats")
    state = cmd_json(client, "/trial_state")
    return {
        "tick0": tick0,
        "tick_final": final_tick,
        "ran_ticks": final_tick - tick0,
        "green_per_min": stats["green_per_min"],
        "green_total": stats["green_total"],
        "n_entities": state["count"],
    }


@dataclass
class Worker:
    server: Server
    client: factorio_rcon.RCONClient


@dataclass
class ServerPool:
    n_workers: int = 4
    workers: list[Worker] = field(default_factory=list)

    def __enter__(self) -> "ServerPool":
        try:
            for i in range(self.n_workers):
                wd = Path(f"/tmp/factorio_worker_{i}")
                srv = boot(rcon_port=RCON_PORT + i, worker_dir=wd)
                client = connect(port=RCON_PORT + i)
                self.workers.append(Worker(server=srv, client=client))
        except Exception:
            self._teardown()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._teardown()

    def _teardown(self) -> None:
        for w in self.workers:
            try:
                w.server.kill()
            except Exception:
                pass
        self.workers = []


def smoke() -> None:
    with server() as srv:
        client = connect()
        print(f"connected. server log: {srv.log_path}")

        print("\n[smoke] no-op rollout #1")
        r1 = rollout(client, [], k_ticks=3 * 60 * 60)
        print(json.dumps(r1, indent=2))

        print("\n[smoke] no-op rollout #2 (determinism check)")
        r2 = rollout(client, [], k_ticks=3 * 60 * 60)
        print(json.dumps(r2, indent=2))

        det_ok = r1["green_per_min"] == r2["green_per_min"] and r1["green_total"] == r2["green_total"]
        print(f"\ndeterminism: {'OK' if det_ok else 'BROKEN'}  ({r1['green_per_min']} vs {r2['green_per_min']})")

        print("\n[smoke] rollout: swap AM1 -> AM3 (faster) at the existing assembler")
        actions = [
            "/trial_remove 0 0",
            "/trial_place assembling-machine-3 0 0 0",
            "/trial_recipe 0 0 logistic-science-pack",
        ]
        r3 = rollout(client, actions, k_ticks=3 * 60 * 60)
        print(json.dumps(r3, indent=2))

        gain = r3["green_per_min"] - r1["green_per_min"]
        print(f"\nedit gain: {gain:+.2f} green/min  (baseline {r1['green_per_min']:.2f} -> edited {r3['green_per_min']:.2f})")
        print(f"determinism={'ok' if det_ok else 'BROKEN'}; positive_edit_gain={'ok' if gain > 0 else 'NO'}")


def state_signature(state: dict) -> dict:
    ents = []
    for e in state.get("entities", []):
        ents.append({
            "name": e.get("name"),
            "type": e.get("type"),
            "x": float(e.get("x", 0)),
            "y": float(e.get("y", 0)),
            "dir": int(e.get("dir", 0)),
            "recipe": e.get("recipe"),
        })
    ents.sort(key=lambda e: (e["x"], e["y"], e["name"], e["dir"], e.get("recipe") or ""))
    return {"entities": ents}


def seed_check(n: int = 10) -> None:
    with server() as srv:
        client = connect()
        print(f"connected. server log: {srv.log_path}")

        first_pass: dict[int, dict] = {}
        for pass_idx in range(2):
            print(f"\n[seeds] pass {pass_idx + 1}")
            for seed in range(n):
                reset = cmd_json(client, f"/trial_reset_seed {seed}")
                state = cmd_json(client, "/trial_state")
                sig = state_signature(state)
                if pass_idx == 0:
                    first_pass[seed] = sig
                elif first_pass[seed] != sig:
                    raise AssertionError(f"seed {seed} is not repeatable")
                print(
                    f"seed={seed:>2d} variant={reset.get('variant')} "
                    f"scenario={reset.get('scenario')} offset=({reset.get('dx')},{reset.get('dy')}) "
                    f"entities={state.get('count')}",
                    flush=True,
                )

        unique_layouts = {json.dumps(sig, sort_keys=True) for sig in first_pass.values()}
        diversity_ok = len(unique_layouts) > 1
        print(f"\nrepeatability=ok; diversity={'ok' if diversity_ok else 'NO'} ({len(unique_layouts)} unique layouts / {n} seeds)")


def one_rollout() -> None:
    with server() as srv:
        client = connect()
        print(f"connected. server log: {srv.log_path}")
        r = rollout(client, [], k_ticks=3 * 60 * 60)
        print(json.dumps(r, indent=2))


def pool_smoke(n: int = 4) -> None:
    with ServerPool(n_workers=n) as pool:
        ports = [w.server.rcon_port for w in pool.workers]
        print(f"booted {len(pool.workers)} workers on ports {ports}")
        for w in pool.workers:
            cmd_json(w.client, "/trial_reset_seed 0")
            tick = int(cmd(w.client, "/trial_tick"))
            print(f"port={w.server.rcon_port} tick={tick}")
        print("pool smoke ok")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if mode == "smoke":
        smoke()
    elif mode == "seeds":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        seed_check(n)
    elif mode == "rollout":
        one_rollout()
    elif mode == "pool":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
        pool_smoke(n)
    else:
        print("usage: python scripts/harness.py [smoke|seeds|rollout|pool [N]]")
        sys.exit(2)
