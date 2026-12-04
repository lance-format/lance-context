#!/usr/bin/env python3
"""Resources each TPC-H query run used, per node, from a local_pool.py run.

Reads RUN/samples.jsonl (written by `lance-context-tpch run`) and
RUN/resources.jsonl (written by local_pool.py). For every query run it takes
the counters' differences between the last resource sample at or before the
run started and the first at or after it ended: each node's CPU seconds and
bytes read from and written to storage (page-cache hits are not counted;
writes are mostly spill files), and the cgroup's CPU seconds less the
nodes' (other processes: the benchmark client and anything else sharing the
cgroup); and, over the same samples, each node's largest resident memory and
the cgroup's smallest page cache. A window
extends up to one sampling interval past each end of the run; with several
streams, windows overlap and include the other streams' queries.

    python3 -I scripts/benchmarks/tpch/query_resources.py runs/tpch/LABEL \\
        [--json per-run.jsonl]

Prints, per mode and query, the medians of the measured (not warm-up) runs:
elapsed seconds, the nodes' CPU seconds and the cores they kept busy, GB
read from and written to storage, and other processes' cores; then every
run, warm-ups included, that took at least 1.5 times its query's median.
"""

import argparse
import bisect
import collections
import datetime
import json
import os
import re
import statistics
import sys

TIMESTAMP = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(\.\d+)?(Z|[+-]\d\d:\d\d)$")


def unix_time(stamp):
    """Seconds since the epoch of an RFC 3339 time with any fraction digits."""
    match = TIMESTAMP.match(stamp)
    if not match:
        raise ValueError(f"not an RFC 3339 time: {stamp}")
    whole, fraction, zone = match.groups()
    zone = "+00:00" if zone == "Z" else zone
    seconds = datetime.datetime.fromisoformat(whole + zone).timestamp()
    return seconds + (float(fraction) if fraction else 0.0)


def read_jsonl(path):
    with open(path, encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def difference(later, earlier, key):
    if later is None or earlier is None:
        return None
    if later.get(key) is None or earlier.get(key) is None:
        return None
    return later[key] - earlier[key]


def attribute(run, snapshots, times):
    """The resources of one query run, from the samples around it."""
    start = unix_time(run["started_at"])
    end = start + (run.get("total_ms") or 0.0) / 1000.0
    first = max(bisect.bisect_right(times, start) - 1, 0)
    last = min(bisect.bisect_left(times, end), len(times) - 1)
    before, after = snapshots[first], snapshots[last]
    between = snapshots[first:last + 1]
    nodes = {}
    for name in after["nodes"]:
        rss = [s["nodes"][name]["rss_bytes"] for s in between if s["nodes"].get(name)]
        nodes[name] = {
            "cpu_seconds": difference(after["nodes"][name], before["nodes"].get(name),
                                      "cpu_seconds"),
            "read_bytes": difference(after["nodes"][name], before["nodes"].get(name),
                                     "read_bytes"),
            "write_bytes": difference(after["nodes"][name], before["nodes"].get(name),
                                      "write_bytes"),
            "peak_rss_bytes": max(rss) if rss else None,
        }
    cpu = [n["cpu_seconds"] for n in nodes.values()]
    read = [n["read_bytes"] for n in nodes.values()]
    written = [n["write_bytes"] for n in nodes.values()]
    node_cpu = sum(cpu) if cpu and None not in cpu else None
    cgroup_cpu = difference(after["cgroup"], before["cgroup"], "cpu_seconds")
    page_cache = [s["cgroup"]["file_bytes"] for s in between
                  if s["cgroup"].get("file_bytes") is not None]
    return {
        "mode": run.get("mode"),
        "query": run["query"],
        "stream": run.get("stream"),
        "iteration": run.get("iteration"),
        "warmup": bool(run.get("warmup")),
        "elapsed_seconds": (run.get("total_ms") or 0.0) / 1000.0,
        "window_seconds": after["time"] - before["time"],
        "nodes": nodes,
        "cpu_seconds": node_cpu,
        "read_bytes": sum(read) if read and None not in read else None,
        "write_bytes": sum(written) if written and None not in written else None,
        "other_cpu_seconds": (cgroup_cpu - node_cpu
                              if cgroup_cpu is not None and node_cpu is not None else None),
        "min_page_cache_bytes": min(page_cache) if page_cache else None,
    }


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def show(value, scale=1.0, digits=1):
    return "-" if value is None else f"{value / scale:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", help="run directory with samples.jsonl and resources.jsonl")
    parser.add_argument("--json", help="write every run's resources here, one per line")
    args = parser.parse_args()
    resources = os.path.join(args.run, "resources.jsonl")
    if not os.path.exists(resources):
        sys.exit(f"{resources} is missing: the run was not started by local_pool.py with "
                 "--resource-interval above 0")
    snapshots = sorted(read_jsonl(resources), key=lambda s: s["time"])
    times = [s["time"] for s in snapshots]
    runs = [run for run in read_jsonl(os.path.join(args.run, "samples.jsonl"))
            if run.get("started_at")]
    attributed = [attribute(run, snapshots, times) for run in runs]
    if args.json:
        with open(args.json, "w", encoding="utf-8") as out:
            for record in attributed:
                out.write(json.dumps(record) + "\n")

    by_query = collections.defaultdict(list)
    for record in attributed:
        by_query[(record["mode"], record["query"])].append(record)
    print(f"{'mode':<10} {'q':>3} {'runs':>4} {'elapsed s':>9} {'node cpu s':>10} "
          f"{'cores':>6} {'read GB':>8} {'write GB':>8} {'other cores':>11}")
    medians = {}
    for (mode, query), records in sorted(by_query.items(), key=lambda item: (str(item[0][0]),
                                                                              item[0][1])):
        measured = [r for r in records if not r["warmup"]] or records
        elapsed = median([r["elapsed_seconds"] for r in measured])
        medians[(mode, query)] = elapsed
        cores = median([r["cpu_seconds"] / r["window_seconds"] for r in measured
                        if r["cpu_seconds"] is not None and r["window_seconds"] > 0])
        other = median([r["other_cpu_seconds"] / r["window_seconds"] for r in measured
                        if r["other_cpu_seconds"] is not None and r["window_seconds"] > 0])
        print(f"{str(mode):<10} {query:>3} {len(measured):>4} {show(elapsed, digits=2):>9} "
              f"{show(median([r['cpu_seconds'] for r in measured])):>10} {show(cores):>6} "
              f"{show(median([r['read_bytes'] for r in measured]), 1e9, 2):>8} "
              f"{show(median([r['write_bytes'] for r in measured]), 1e9, 2):>8} "
              f"{show(other):>11}")
    slow = [r for r in attributed
            if medians.get((r["mode"], r["query"]))
            and r["elapsed_seconds"] >= 1.5 * medians[(r["mode"], r["query"])]]
    if slow:
        print("\nruns taking at least 1.5 times their query's median:")
        for r in slow:
            window = r["window_seconds"] or 1.0
            print(f"  {r['mode']} Q{r['query']} {'warm-up' if r['warmup'] else 'iteration'} "
                  f"{r['iteration']}: {r['elapsed_seconds']:.1f} s "
                  f"(median {medians[(r['mode'], r['query'])]:.1f}), node cpu "
                  f"{show(r['cpu_seconds'])} s ({show(r['cpu_seconds'] and r['cpu_seconds'] / window)} "
                  f"cores), read {show(r['read_bytes'], 1e9, 2)} GB, "
                  f"written {show(r['write_bytes'], 1e9, 2)} GB, "
                  f"other cores {show(r['other_cpu_seconds'] and r['other_cpu_seconds'] / window)}, "
                  f"page cache >= {show(r['min_page_cache_bytes'], 1e9, 1)} GB")


if __name__ == "__main__":
    main()
