#!/usr/bin/env python3
"""Head-to-head verifier, witness checker & benchmark for BoquitaPDF vs referencia.py and kret-pdf-engine."""
import argparse
import os
import re
import subprocess
import sys
import threading
import time
import numpy as np


def read_ppm(path):
    with open(path, "rb") as f:
        data = f.read()
    fields, pos = [], 0
    while len(fields) < 4:
        m = re.compile(rb"\s*(#[^\n]*\n\s*)*(\S+)").match(data, pos)
        fields.append(m.group(2))
        pos = m.end()
    w, h = int(fields[1]), int(fields[2])
    return np.frombuffer(data, np.uint8, w * h * 3, pos + 1).reshape(h, w, 3)


def run_one_rusage(exe, pdf_path, side, prefix, page):
    ppm = f"{prefix}_p{page}.ppm"
    if os.path.exists(ppm):
        os.remove(ppm)
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [exe, pdf_path, str(side), prefix, str(page)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    out_bytes = []
    err_bytes = []
    t1 = threading.Thread(target=lambda: out_bytes.append(proc.stdout.read()))
    t2 = threading.Thread(target=lambda: err_bytes.append(proc.stderr.read()))
    t1.start(); t2.start()
    _, status, usage = os.wait4(proc.pid, 0)
    wall = time.perf_counter() - t0
    t1.join(); t2.join()
    rc = os.waitstatus_to_exitcode(status)
    cpu = usage.ru_utime + usage.ru_stime
    # macOS ru_maxrss is in bytes; Linux is in KiB
    rss_mb = usage.ru_maxrss / (1024 * 1024) if sys.platform == "darwin" else usage.ru_maxrss / 1024.0
    out_s = (out_bytes[0] if out_bytes else b"").decode("utf-8", "replace")
    err_s = (err_bytes[0] if err_bytes else b"").decode("utf-8", "replace")
    return rc, wall, cpu, rss_mb, out_s, err_s, ppm


def mae_diff(a, b):
    if a.shape != b.shape:
        return 999.0
    return float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))


def resolve_ref_path(refs_dir, pdf, page, seed):
    if not refs_dir:
        return None
    direct = os.path.join(refs_dir, f"referencia_{pdf}_p{page}.ppm")
    if os.path.exists(direct):
        return direct
    if seed is not None:
        nested = os.path.join(refs_dir, "referencias", str(seed), f"referencia_{pdf}_p{page}.ppm")
        if os.path.exists(nested):
            return nested
    return None


def load_arena_module(arena_dir, refs_dir):
    candidates = []
    if arena_dir:
        candidates.append(os.path.join(arena_dir, "medir"))
        candidates.append(arena_dir)
    if refs_dir:
        cur = os.path.abspath(refs_dir)
        for _ in range(5):
            candidates.append(os.path.join(cur, "medir"))
            cur = os.path.dirname(cur)
    for c in candidates:
        if os.path.isfile(os.path.join(c, "arena.py")):
            if c not in sys.path:
                sys.path.insert(0, c)
            import arena  # noqa: PLC0415
            return arena
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgb", required=True, help="Path to boquitapdf binary")
    ap.add_argument("--kret", default="", help="Optional path to kret-pdf-engine binary")
    ap.add_argument("--pdfs", required=True, help="Directory with singularidad_*.pdf")
    ap.add_argument("--refs", default="", help="Directory with referencia_*.ppm")
    ap.add_argument("--seed", type=int, default=None, help="Round seed for witnesses & seeded references")
    ap.add_argument("--arena-dir", default="", help="Path to pdf-arena checkout for arena.TESTIGOS")
    ap.add_argument("--out", default="/tmp/pgb_verify", help="Output directory for PPMs")
    ap.add_argument("--infinito-pages", type=int, default=1000000)
    ap.add_argument("--side", type=int, default=1000)
    ap.add_argument("--kret-skip", default="", help="Comma-separated pdf names to skip for kret")
    args = ap.parse_args()
    kret_skip = {x.strip() for x in args.kret_skip.split(",") if x.strip()}

    arena = load_arena_module(args.arena_dir, args.refs)
    con_umbral_ref = set(getattr(arena, "CON_UMBRAL_REF",
                                 {"babel", "oraculo", "firmamento", "enigma", "cebolla", "helipuerto"}))
    umbral_ref = float(getattr(arena, "UMBRAL_REF", 16.0))
    testigos = getattr(arena, "TESTIGOS", {}) if arena is not None else {}

    os.makedirs(args.out, exist_ok=True)
    inf_rand = 982335 if args.infinito_pages >= 1000000 else max(2, int(args.infinito_pages * 0.87))
    inf_deep = args.infinito_pages - 1

    sessions = [
        ("fractal", "portada", 1),
        ("gigapixel", "portada", 1),
        ("abismo", "portada", 1),
        ("malla", "portada", 1),
        ("infinito", "portada", 1),
        ("infinito", "aleatoria", inf_rand),
        ("infinito", "honda", inf_deep),
        ("babel", "portada", 1),
        ("babel", "zoom", 2),
        ("oraculo", "portada", 1),
        ("firmamento", "portada", 1),
        ("enigma", "portada", 1),
        ("guiones", "portada", 1),
        ("ovillo", "portada", 1),
        ("cebolla", "portada", 1),
        ("helipuerto", "portada", 1),
    ]

    hdr = (f"{'TEST':<20} | {'PGB ms':>8} {'CPU':>7} {'RSS':>6} | "
           f"{'KRET ms':>8} {'CPU':>7} {'RSS':>6} | {'SPEEDUP':>7} | "
           f"{'MAE ref':>7} {'MAE kret':>8} | {'WITNESS':<7}")
    print(hdr)
    print("-" * len(hdr))

    tot_pgb = 0.0
    tot_kret = 0.0
    failures = 0

    for pdf, sess, page in sessions:
        pdf_path = os.path.join(args.pdfs, f"singularidad_{pdf}.pdf")
        if not os.path.exists(pdf_path):
            continue
        label = f"{pdf}/{sess}"

        # Run BoquitaPDF
        rc1, w1, c1, r1, out1, err1, ppm1 = run_one_rusage(
            args.pgb, pdf_path, args.side, os.path.join(args.out, f"pgb_{pdf}_{sess}"), page
        )
        ok1 = (rc1 == 0 and os.path.exists(ppm1))
        img1 = read_ppm(ppm1) if ok1 else None
        unif1 = bool((img1 == img1[0, 0]).all()) if img1 is not None else True
        if not ok1 or unif1:
            failures += 1
            print(f"FAIL PGB {label}: rc={rc1} unif={unif1} out={out1.strip()} err={err1.strip()}")
        elif err1.strip():
            print(f"  [dbg {label}] {err1.strip()}")

        # Run kret-pdf-engine if provided
        img2 = None
        w2 = c2 = r2 = 0.0
        if args.kret and os.path.exists(args.kret) and pdf not in kret_skip:
            rc2, w2, c2, r2, out2, err2, ppm2 = run_one_rusage(
                args.kret, pdf_path, args.side, os.path.join(args.out, f"kret_{pdf}_{sess}"), page
            )
            if rc2 == 0 and os.path.exists(ppm2):
                img2 = read_ppm(ppm2)

        # Reference MAE
        ref_str = "   -   "
        ref_path = resolve_ref_path(args.refs, pdf, page, args.seed)
        if ref_path and img1 is not None:
            ref_img = read_ppm(ref_path)
            m = mae_diff(img1, ref_img)
            ref_str = f"{m:7.2f}"
            if pdf in con_umbral_ref and m >= umbral_ref:
                failures += 1
                print(
                    f"HIGH MAE vs ref on {label}: {m:.2f} (limit < {umbral_ref:.1f}) "
                    f"pgb_mean={img1.mean((0,1)).round(1)} ref_mean={ref_img.mean((0,1)).round(1)}"
                )

        # Arena witnesses (babel, gigapixel, abismo, ovillo, guiones)
        wit_str = "-"
        if img1 is not None and pdf in testigos and img1.shape[0] == img1.shape[1]:
            w_err = testigos[pdf](img1, args.seed)
            if w_err:
                wit_str = "FAIL"
                failures += 1
                print(f"FAIL WITNESS {label} (seed={args.seed}): {w_err}")
            else:
                wit_str = "OK"

        kret_mae_str = "    -   "
        if img1 is not None and img2 is not None:
            mk = mae_diff(img1, img2)
            kret_mae_str = f"{mk:8.2f}"

        tot_pgb += w1
        tot_kret += w2
        sp = f"{(w2 / w1):6.2f}x" if (w1 > 0 and w2 > 0) else "   -   "
        k_ms = f"{w2*1000:8.1f}" if w2 > 0 else "       -"
        k_cpu = f"{c2*1000:7.0f}" if w2 > 0 else "      -"
        k_rss = f"{r2:5.1f}M" if w2 > 0 else "     -"

        print(
            f"{label:<20} | {w1*1000:8.1f} {c1*1000:7.0f} {r1:5.1f}M | "
            f"{k_ms} {k_cpu} {k_rss} | {sp} | {ref_str} {kret_mae_str} | {wit_str:<7}",
            flush=True,
        )

    print("-" * len(hdr))
    sp_tot = f"{(tot_kret / tot_pgb):6.2f}x" if (tot_pgb > 0 and tot_kret > 0) else "   -   "
    print(f"{'TOTAL':<20} | {tot_pgb*1000:8.1f}                | {tot_kret*1000:8.1f}                | {sp_tot} |")
    if failures > 0:
        print(f"\nFAILED {failures} checks!")
        sys.exit(1)
    print("\nALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
