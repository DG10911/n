"""Persistent sequential experiment runner (resumable).

Queue: .context/research_state/queue.jsonl, one JSON object per line:
  {"name": "xf_25", "cmd": "env FORM_WEIGHT=m3 .venv/bin/python src/exp/train_form_xf.py --name xf_25 ...",
   "timeout_min": 60, "after_pids": [123], "note": "hypothesis"}
State:  .context/research_state/state.json   (status per experiment: queued/running/done/failed/timeout)
Results: .context/research_state/EXPERIMENTS.csv (name, status, minutes, valid logloss / F1 parsed from the log,
         peak RSS MB, note). Logs: out/<name>.log.

Behaviour: runs one job at a time; skips names already done (duplicate detection by name and by identical cmd);
waits for any after_pids to exit; kills a job at its timeout; retries a crashed job once; on restart, a job left
"running" by a dead runner is re-queued. Deadline-aware: refuses to start a job whose timeout would end after
--stop-at (HH:MM, default 19:00 IST local time). Usage: .venv/bin/python scripts/autonomous_research.py [--stop-at 19:00]
"""
import argparse, csv, json, os, re, shlex, subprocess, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SD = ROOT / ".context/research_state"
Q, ST, RES = SD / "queue.jsonl", SD / "state.json", SD / "EXPERIMENTS.csv"


def load_state():
    return json.loads(ST.read_text()) if ST.exists() else {}


def save_state(s):
    tmp = ST.with_suffix(".tmp"); tmp.write_text(json.dumps(s, indent=1)); tmp.replace(ST)


def alive(pid):
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False


def parse_log(p):
    t = p.read_text(errors="ignore") if p.exists() else ""
    m = re.findall(r"VALID (\d+): logloss=([\d.]+)\s+macroF1 argmax=([\d.]+)\s+tuned=([\d.]+)", t)
    return dict(season=m[-1][0], logloss=m[-1][1], f1_tuned=m[-1][3]) if m else {}


def record(row):
    new = not RES.exists()
    with RES.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["time", "name", "status", "minutes", "season", "logloss", "f1_tuned",
                                          "peak_rss_mb", "note", "cmd"])
        if new:
            w.writeheader()
        w.writerow(row)


def run_one(job, stop_at):
    log = ROOT / "out" / f"{job['name']}.log"
    for p in job.get("after_pids", []):
        while alive(p):
            time.sleep(20)
    tmo = job.get("timeout_min", 60) * 60
    if stop_at and time.time() + tmo > stop_at:
        return "skipped_deadline", 0, 0
    t0, peak = time.time(), 0
    with log.open("w") as f:
        pr = subprocess.Popen(shlex.split(job["cmd"]), cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        while pr.poll() is None:
            time.sleep(15)
            try:
                rss = int(subprocess.run(["ps", "-o", "rss=", "-p", str(pr.pid)], capture_output=True, text=True).stdout or 0)
                peak = max(peak, rss // 1024)
            except ValueError:
                pass
            if time.time() - t0 > tmo:
                pr.kill(); return "timeout", (time.time() - t0) / 60, peak
    return ("done" if pr.returncode == 0 else "failed"), (time.time() - t0) / 60, peak


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stop-at", default="19:00")
    a = ap.parse_args()
    h, m = map(int, a.stop_at.split(":"))
    stop_at = datetime.now().replace(hour=h, minute=m, second=0).timestamp()
    SD.mkdir(parents=True, exist_ok=True)
    st = load_state()
    for k, v in st.items():  # resume: a job left running by a dead runner goes back to the queue
        if v.get("status") == "running":
            v["status"] = "queued"
    save_state(st)
    while True:
        jobs = [json.loads(l) for l in Q.read_text().splitlines() if l.strip()] if Q.exists() else []
        done_cmds = {v.get("cmd") for v in st.values() if v.get("status") == "done"}
        todo = [j for j in jobs if st.get(j["name"], {}).get("status") not in ("done", "skipped_deadline", "gave_up")
                and j["cmd"] not in done_cmds]
        if not todo:
            break
        j = todo[0]
        tries = st.get(j["name"], {}).get("tries", 0)
        st[j["name"]] = dict(status="running", cmd=j["cmd"], tries=tries + 1, started=datetime.now().isoformat(timespec="minutes"))
        save_state(st)
        status, mins, peak = run_one(j, stop_at)
        if status in ("failed", "timeout") and tries + 1 < 2:
            st[j["name"]]["status"] = "queued"
        else:
            st[j["name"]]["status"] = status if status in ("done", "skipped_deadline") else "gave_up"
        save_state(st)
        r = parse_log(ROOT / "out" / f"{j['name']}.log")
        record(dict(time=datetime.now().strftime("%H:%M"), name=j["name"], status=status, minutes=round(mins, 1),
                    peak_rss_mb=peak, note=j.get("note", ""), cmd=j["cmd"], **r))


if __name__ == "__main__":
    main()
