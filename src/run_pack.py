"""Run lines of a jobs file concurrently on one node.
Usage: python run_pack.py jobs.txt [--reverse] --par 24
GPU jobs walk the list forwards, CPU (gg) jobs backwards; a lock file per run
prevents two nodes from training the same configuration. Locks older than 8 h are stale.
"""
import sys, subprocess, argparse, time, os
W = "/path/to/EquivTopo_work"
ap = argparse.ArgumentParser()
ap.add_argument("jobs"); ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--par", type=int, default=24)
ap.add_argument("--reverse", action="store_true"); ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
lines = [l.strip() for l in open(a.jobs) if l.strip() and not l.startswith("#")]
mine = lines[a.shard::a.nshard]
if a.reverse: mine = mine[::-1]
here = os.path.dirname(os.path.abspath(__file__)); py = sys.executable
os.makedirs(W + "/results", exist_ok=True); os.makedirs(W + "/locks", exist_ok=True)
logd = os.path.join(here, "logs", "runs"); os.makedirs(logd, exist_ok=True)


def split_script(l):
    t = l.split()
    return (t[0], t[1:]) if t[0].endswith(".py") else ("train.py", t)


def tag(l):
    t = split_script(l)[1]; d = dict(zip(t[0::2], t[1::2]))
    return f"{d['--dataset']}_{d['--task']}_{d['--variant']}_s{d['--seed']}_lr{float(d.get('--lr', 1e-3)):g}"


def claim(tg):
    if os.path.exists(f"{W}/results/{tg}.json"): return False
    lk = f"{W}/locks/{tg}.lock"
    if os.path.exists(lk) and time.time() - os.path.getmtime(lk) >= 8 * 3600:
        try: os.remove(lk)
        except FileNotFoundError: pass
    try:
        os.close(os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); return True
    except FileExistsError:
        return False


print(f"{a.jobs}: {len(mine)} runs, par={a.par}, reverse={a.reverse}", flush=True)
running, done, fails, skipped = [], 0, 0, 0
for l in mine:
    while len(running) >= a.par:
        for p in running[:]:
            if p.poll() is not None:
                running.remove(p); done += 1; fails += p.returncode != 0
        time.sleep(2)
    tg = tag(l)
    if not claim(tg):
        skipped += 1; continue
    f = open(os.path.join(logd, tg + ".log"), "w")
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads))
    scr, args = split_script(l)
    running.append(subprocess.Popen([py, os.path.join(here, scr)] + args, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=here))
for p in running:
    p.wait(); done += 1; fails += p.returncode != 0
print(f"finished {done} runs, {fails} failed, {skipped} skipped (done/claimed elsewhere)", flush=True)
