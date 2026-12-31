"""Memory sampler for a round: reads /proc only, never attaches to a process.

usage: memsample.py <round> [interval_s]
Every interval it logs, per running simulator job, RssAnon and VmHWM (GiB), the machine's
MemAvailable, and the job's last log line (the phase). Keeps the highest value seen per job
and uploads the table and summary to the status folder every few minutes.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

LOGS = Path(os.environ.get("RECAL_LOGS", "/data/logs"))
GIB = 1024 ** 2
MARKERS = ("online_sim.py",)


def parse_status(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem"):
            out[key] = int(rest.split()[0]) / GIB
    return out


def job_name(cmdline: str) -> str:
    match = re.search(r"--out[\s\0]+([^\s\0]+)", cmdline)
    return Path(match.group(1)).name if match else "unknown"


def meminfo() -> dict:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        out[key] = int(rest.split()[0]) / GIB
    return out


def running_jobs() -> list:
    jobs = []
    for pid in (p for p in os.listdir("/proc") if p.isdigit()):
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_text()
            if not any(m in cmd for m in MARKERS):
                continue
            jobs.append((pid, job_name(cmd), parse_status(Path(f"/proc/{pid}/status").read_text())))
        except OSError:
            continue
    return jobs


def last_log_line(rnd: str, name: str) -> str:
    for path in (LOGS / rnd).glob(f"*{name}.log"):
        try:
            tail = path.read_bytes()[-400:].decode(errors="replace").strip().splitlines()
            return tail[-1][:80].replace("\t", " ") if tail else ""
        except OSError:
            return ""
    return ""


def upload(src: Path, key: str) -> None:
    bucket = os.environ.get("RECAL_BUCKET")
    if bucket:
        subprocess.run(["aws", "s3", "cp", "--only-show-errors", str(src), f"s3://{bucket}/{key}"], check=False)


def main(rnd: str, interval: int) -> None:
    out_dir = LOGS / "mem_sampler"
    out_dir.mkdir(parents=True, exist_ok=True)
    table, summary_path = out_dir / f"{rnd}.tsv", out_dir / f"{rnd}.json"
    peaks = {}
    start = time.time()
    last_up = 0.0
    with table.open("a") as fh:
        fh.write("utc\tmin\tjob\trss_anon_gib\tvmhwm_gib\tvmrss_gib\tmem_avail_gib\tphase\n")
        while True:
            avail = meminfo().get("MemAvailable", 0.0)
            now = time.time()
            seen = {}
            for pid, name, st in running_jobs():
                if st.get("VmHWM", 0) >= seen.get(name, {}).get("VmHWM", -1):
                    seen[name] = st
            for name, st in seen.items():
                peak = peaks.setdefault(name, {"rss_anon_gib": 0.0, "vmhwm_gib": 0.0, "min_mem_avail_gib": avail})
                peak["rss_anon_gib"] = max(peak["rss_anon_gib"], st.get("RssAnon", 0.0))
                peak["vmhwm_gib"] = max(peak["vmhwm_gib"], st.get("VmHWM", 0.0))
                peak["min_mem_avail_gib"] = min(peak["min_mem_avail_gib"], avail)
                fh.write(
                    f"{time.strftime('%H:%M:%S', time.gmtime(now))}\t{(now - start) / 60:.1f}\t{name}\t"
                    f"{st.get('RssAnon', 0):.2f}\t{st.get('VmHWM', 0):.2f}\t{st.get('VmRSS', 0):.2f}\t{avail:.1f}\t"
                    f"{last_log_line(rnd, name)}\n"
                )
            fh.flush()
            summary_path.write_text(json.dumps(peaks, indent=1))
            if now - last_up > 120:
                upload(table, f"ops/status/triviaqa3-mem-{rnd}.tsv")
                upload(summary_path, f"ops/status/triviaqa3-mem-{rnd}.json")
                last_up = now
            time.sleep(interval)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20)
