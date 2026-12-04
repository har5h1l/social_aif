"""Run a command with a wall-clock limit and a sampled memory cap (process tree RSS).

    python tools/launch.py --minutes 60 --memory-mib 6144 -- python scripts/run.py --config ... --scale pilot

Exits with the command's code, or 124 (time) / 137 (memory) after stopping the process group.
"""

import argparse
import os
import signal
import subprocess
import sys
import time


def process_tree(root: int) -> tuple[float, set[int]]:
    """RSS (MiB) and pids of the launched process group plus every descendant, including descendants that start
    a group of their own. ``ps -A`` lists processes without a terminal (the launched group has
    none, since it runs in a new session)."""
    output = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid=,pgid=,rss="], capture_output=True, text=True
    ).stdout
    rows = [tuple(map(int, line.split())) for line in output.splitlines() if line.strip()]
    counted = {pid for pid, _, group, _ in rows if group == root}
    grown = True
    while grown:
        children = {pid for pid, parent, _, _ in rows if parent in counted} - counted
        counted |= children
        grown = bool(children)
    return sum(rss for pid, _, _, rss in rows if pid in counted) / 1024, counted


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--minutes", type=float, required=True)
    parser.add_argument("--memory-mib", type=float, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    process = subprocess.Popen(command, start_new_session=True)
    deadline, peak = time.monotonic() + 60 * args.minutes, 0.0
    while process.poll() is None:
        rss, tree = process_tree(process.pid)
        peak = max(peak, rss)
        reason = (
            "time" if time.monotonic() > deadline else "memory" if peak > args.memory_mib else None
        )
        if reason:
            for pid in tree - {process.pid}:  # descendants that left the group
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            os.killpg(process.pid, signal.SIGTERM)
            process.wait()
            print(f"stopped for {reason}; peak RSS {peak:.0f} MiB", file=sys.stderr)
            sys.exit(124 if reason == "time" else 137)
        time.sleep(1)
    print(f"peak RSS {peak:.0f} MiB", file=sys.stderr)
    sys.exit(process.returncode)


if __name__ == "__main__":
    main()
