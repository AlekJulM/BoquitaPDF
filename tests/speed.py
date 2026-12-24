#!/usr/bin/env python3
"""How long two builds take for the same pages: speed.py NEW OLD [--turns N] PDF...

They take turns, so that a machine shared with others slows both alike, and the best and the middle time of each are
printed, with the processor time and the memory. It fails only if a picture cannot be had."""
import argparse
import os
import re
import subprocess
import sys
import tempfile


def run(exe, pdf, threads, tmp):
    env = dict(os.environ)
    if threads:
        env["PGB_THREADS"] = str(threads)
    with open(os.path.join(tmp, "log"), "w+b") as log:
        p = subprocess.Popen([exe, pdf, "1000", os.path.join(tmp, "page"), "1"], stdout=log, stderr=subprocess.DEVNULL, env=env)
        _, status, use = os.wait4(p.pid, 0)
        log.seek(0)
        m = re.search(rb'"pagina".*?"s":([\d.]+)', log.read())
    if status != 0 or not m:
        return None
    return float(m[1]) * 1e3, (use.ru_utime + use.ru_stime) * 1e3, use.ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("old")
    ap.add_argument("pdfs", nargs="+")
    ap.add_argument("--turns", type=int, default=7)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for pdf in a.pdfs:
            name = os.path.basename(pdf)[:-4].replace("singularidad_", "")
            took = {a.new: [], a.old: []}
            for turn in range(a.turns):
                for exe in ((a.new, a.old) if turn % 2 else (a.old, a.new)):
                    took[exe].append(run(exe, pdf, a.threads, tmp))
            if None in took[a.new]:
                print(f"SPEED {name}: no picture")
                bad += 1
                continue
            if None in took[a.old]:
                print(f"SPEED {name}: the old one gives no picture")
                continue
            r = [[sorted(v)[i] for v in zip(*took[e]) for i in (0, len(v) // 2)] for e in (a.new, a.old)]
            print(f"SPEED {name:12} best {r[0][0]:7.1f} was {r[1][0]:7.1f} ({r[0][0] / r[1][0] * 100 - 100:+5.1f} %)  "
                  f"middle {r[0][1]:7.1f} was {r[1][1]:7.1f}  cpu {r[0][2]:6.0f} was {r[1][2]:6.0f}  "
                  f"MB {r[0][4]:4.0f} was {r[1][4]:4.0f}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
