#!/usr/bin/env python3
"""Run a command against a SQL query pool of local lance-context-server processes.

Starts NODES server processes on one host over one data directory (a query
pool when NODES > 1), waits until every node is healthy and sees every member
ready, runs COMMAND with each `{endpoints}` argument replaced by
`--endpoint URL` for every node, then records each node's CPU time and peak
resident memory and stops the nodes. While the command runs it samples every
node's counters, so that each query's resources can be read per node
(`query_resources.py`).

Local processes share the host's CPUs, memory, disk and network: a local pool
exercises distribution; it does not measure multiple machines.

    python3 -I scripts/benchmarks/tpch/local_pool.py \
        --server target/release/lance-context-server --data-dir /data/tpch \
        --nodes 2 --out runs/sf1-2proc -- \
        target/release/lance-context-tpch run {endpoints} --manifest sf1.json ...

Writes to --out: node-<i>.log (each node's output), nodes.json (per node:
endpoint, pid, CPU seconds, peak RSS, exit status; for the host: its CPUs,
the CPUs the affinity mask and cgroup quota allow, and the cgroup memory
limit), command.json (the command, its exit status and duration) and
resources.jsonl: every --resource-interval seconds, the Unix time and each
node's CPU seconds, resident memory and bytes read from and written to
storage (`/proc/<pid>/io`; reads served by the page cache are not counted),
with the cgroup's CPU seconds and anonymous and page-cache memory, which
include every other process in the cgroup. Exits with the command's status.
"""

import argparse
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def get_json(url, timeout=2.0):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return json.load(response)


def proc_usage(pid):
    """CPU seconds (user + system) and peak RSS bytes of a live process."""
    ticks = os.sysconf("SC_CLK_TCK")
    with open(f"/proc/{pid}/stat") as stat:
        # Fields after the command name, which is in parentheses.
        fields = stat.read().rsplit(")", 1)[1].split()
    cpu_seconds = (int(fields[11]) + int(fields[12])) / ticks
    peak_rss = None
    with open(f"/proc/{pid}/status") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                peak_rss = int(line.split()[1]) * 1024
    return cpu_seconds, peak_rss


def read_keyed(path, separator=None):
    """`key value` lines (`key: value` with separator ':') as integers."""
    values = {}
    try:
        with open(path) as source:
            for line in source:
                key, _, value = line.partition(separator) if separator else line.partition(" ")
                try:
                    values[key.strip()] = int(value.split()[0])
                except (IndexError, ValueError):
                    pass
    except OSError:
        pass
    return values


def node_counters(pid):
    """A live process's CPU seconds, resident memory and storage bytes."""
    ticks = os.sysconf("SC_CLK_TCK")
    try:
        with open(f"/proc/{pid}/stat") as stat:
            fields = stat.read().rsplit(")", 1)[1].split()
    except OSError:
        return None
    status = read_keyed(f"/proc/{pid}/status", ":")
    io = read_keyed(f"/proc/{pid}/io", ":")
    return {
        "cpu_seconds": (int(fields[11]) + int(fields[12])) / ticks,
        "rss_bytes": status.get("VmRSS", 0) * 1024,
        "read_bytes": io.get("read_bytes"),
        "write_bytes": io.get("write_bytes"),
    }


def cgroup_counters():
    """The cgroup's CPU seconds and memory, shared with every process in it."""
    cpu = read_keyed("/sys/fs/cgroup/cpu.stat")
    memory = read_keyed("/sys/fs/cgroup/memory.stat")
    return {
        "cpu_seconds": cpu["usage_usec"] / 1e6 if "usage_usec" in cpu else None,
        "anon_bytes": memory.get("anon"),
        "file_bytes": memory.get("file"),
    }


class ResourceSampler(threading.Thread):
    """Writes every node's and the cgroup's counters every interval."""

    def __init__(self, nodes, path, interval):
        super().__init__(daemon=True)
        self.nodes = nodes
        self.path = path
        self.interval = interval
        self.done = threading.Event()

    def snapshot(self):
        return {
            "time": time.time(),
            "nodes": {node["node"]: node_counters(node["process"].pid) for node in self.nodes},
            "cgroup": cgroup_counters(),
        }

    def run(self):
        with open(self.path, "w") as out:
            while True:
                out.write(json.dumps(self.snapshot()) + "\n")
                out.flush()
                if self.done.wait(self.interval):
                    break
            out.write(json.dumps(self.snapshot()) + "\n")

    def stop(self):
        self.done.set()
        self.join()


def host_limits():
    """The CPUs and memory the processes may use: the cgroup v2 limits when set.

    `os.cpu_count()` counts the machine's CPUs, which a container's CPU quota
    and affinity mask can cut to far fewer.
    """
    limits = {"host_cpus": os.cpu_count(), "affinity_cpus": len(os.sched_getaffinity(0)),
              "cgroup_cpus": None, "cgroup_memory_bytes": None}
    try:
        with open("/sys/fs/cgroup/cpu.max") as cpu_max:
            quota, period = cpu_max.read().split()
        if quota != "max":
            limits["cgroup_cpus"] = int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:
        with open("/sys/fs/cgroup/memory.max") as memory_max:
            value = memory_max.read().strip()
        if value != "max":
            limits["cgroup_memory_bytes"] = int(value)
    except (OSError, ValueError):
        pass
    cpus = [limits["affinity_cpus"]]
    if limits["cgroup_cpus"] is not None:
        cpus.append(limits["cgroup_cpus"])
    limits["effective_cpus"] = min(cpus)
    return limits


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--server", required=True, help="lance-context-server binary")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--out", required=True, help="directory for logs and records")
    parser.add_argument("--threads-per-node", type=int, default=0,
                        help="SQL_THREADS and TOKIO_WORKER_THREADS per node (0: server default)")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                        help="extra environment for every node; repeatable")
    parser.add_argument("--ready-timeout", type=float, default=120.0)
    parser.add_argument("--resource-interval", type=float, default=0.5,
                        help="seconds between resource samples (0: none)")
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="-- COMMAND ARGS..., with {endpoints} placeholders")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command given")
    if args.nodes < 1:
        parser.error("--nodes must be at least 1")
    os.makedirs(args.out, exist_ok=True)

    ports = [(free_port(), free_port()) for _ in range(args.nodes)]
    endpoints = [f"http://127.0.0.1:{http}" for http, _ in ports]
    pool = ";".join(
        f"node-{i}=http://127.0.0.1:{http},http://127.0.0.1:{worker}"
        for i, (http, worker) in enumerate(ports)
    )
    secret = secrets.token_hex(24)
    nodes = []
    try:
        for i, (http, worker) in enumerate(ports):
            env = dict(os.environ)
            env.update({
                "INSTANCE_ID": f"node-{i}",
                "SQL_ENABLED": "true",
                "SQL_NODE_ID": f"node-{i}",
                "RUST_LOG": env.get("RUST_LOG", "info"),
            })
            if args.nodes > 1:
                env.update({
                    "SQL_POOL": pool,
                    "SQL_WORKER_LISTEN": f"127.0.0.1:{worker}",
                    "SQL_POOL_SECRET": secret,
                })
            if args.threads_per_node > 0:
                env["SQL_THREADS"] = str(args.threads_per_node)
                env["TOKIO_WORKER_THREADS"] = str(args.threads_per_node)
            for item in args.env:
                key, _, value = item.partition("=")
                env[key] = value
            log = open(os.path.join(args.out, f"node-{i}.log"), "wb")
            process = subprocess.Popen(
                [args.server, "--host", "127.0.0.1", "--port", str(http),
                 "--data-dir", args.data_dir],
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            )
            nodes.append({"node": f"node-{i}", "endpoint": endpoints[i], "process": process,
                          "log": log})

        deadline = time.monotonic() + args.ready_timeout
        for node in nodes:
            while True:
                if node["process"].poll() is not None:
                    sys.exit(f"{node['node']} exited with {node['process'].returncode}; "
                             f"see {args.out}/{node['node']}.log")
                try:
                    if get_json(node["endpoint"] + "/api/v1/health").get("status") == "ok":
                        pool_status = get_json(node["endpoint"] + "/api/v1/sql/pool")
                        members = pool_status.get("members", [])
                        ready = sum(1 for m in members if m.get("state") == "ready")
                        if args.nodes == 1 or ready == args.nodes:
                            break
                except (urllib.error.URLError, OSError, ValueError):
                    pass
                if time.monotonic() > deadline:
                    sys.exit(f"{node['node']} was not ready within {args.ready_timeout} s")
                time.sleep(0.2)

        endpoint_args = [arg for endpoint in endpoints for arg in ("--endpoint", endpoint)]
        expanded = []
        for arg in command:
            if arg == "{endpoints}":
                expanded.extend(endpoint_args)
            else:
                expanded.append(arg)
        sampler = None
        if args.resource_interval > 0:
            sampler = ResourceSampler(nodes, os.path.join(args.out, "resources.jsonl"),
                                      args.resource_interval)
            sampler.start()
        started = time.monotonic()
        try:
            status = subprocess.call(expanded)
        finally:
            if sampler is not None:
                sampler.stop()
        elapsed = time.monotonic() - started
        with open(os.path.join(args.out, "command.json"), "w") as out:
            json.dump({"command": expanded, "exit_status": status, "seconds": elapsed}, out,
                      indent=2)
            out.write("\n")

        records = []
        for node in nodes:
            pid = node["process"].pid
            alive = node["process"].poll() is None
            cpu_seconds, peak_rss = proc_usage(pid) if alive else (None, None)
            records.append({"node": node["node"], "endpoint": node["endpoint"], "pid": pid,
                            "alive_at_end": alive, "cpu_seconds": cpu_seconds,
                            "peak_rss_bytes": peak_rss})
        return_value = status
    finally:
        for node in nodes:
            if node["process"].poll() is None:
                node["process"].send_signal(signal.SIGTERM)
        for node in nodes:
            try:
                node["process"].wait(timeout=30)
            except subprocess.TimeoutExpired:
                node["process"].kill()
                node["process"].wait()
            node["log"].close()
    for record, node in zip(records, nodes):
        record["exit_status"] = node["process"].returncode
    with open(os.path.join(args.out, "nodes.json"), "w") as out:
        json.dump({"nodes": records, "pool_size": args.nodes, **host_limits(),
                   "note": "local processes on one host share its CPUs, memory, disk and network"},
                  out, indent=2)
        out.write("\n")
    return return_value


if __name__ == "__main__":
    sys.exit(main())
