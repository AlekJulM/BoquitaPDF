#!/usr/bin/env python3
"""Head-to-head verifier, witness checker & v3.1.1 vs v5-wip benchmark for BoquitaPDF."""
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
    # Note: os.wait4 returns process maxrss (Linux ru_maxrss is peak across forked child lifetimes too);
    # read VmHWM via subprocess helper if accurate per-process RSS is needed, else fall back to ru_maxrss.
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
    ap.add_argument("--pgb", required=True, help="Path to boquitapdf (v5-wip) binary")
    ap.add_argument("--baseline", default="", help="Optional path to baseline boquitapdf (e.g. v3.1.1)")
    ap.add_argument("--baseline-label", default="BASE", help="Column label for baseline binary")
    ap.add_argument("--baseline-skip", default="", help="Comma-separated pdf names to skip for baseline")
    ap.add_argument("--kret", default="", help="Alias for --baseline if --baseline is not set")
    ap.add_argument("--kret-skip", default="", help="Alias for --baseline-skip if --baseline-skip is not set")
    ap.add_argument("--pdfs", required=True, help="Directory with singularidad_*.pdf")
    ap.add_argument("--refs", default="", help="Directory with referencia_*.ppm")
    ap.add_argument("--seed", type=int, default=None, help="Round seed for witnesses & seeded references")
    ap.add_argument("--arena-dir", default="", help="Path to pdf-arena checkout for arena.TESTIGOS")
    ap.add_argument("--out", default="/tmp/pgb_verify", help="Output directory for PPMs")
    ap.add_argument("--infinito-pages", type=int, default=1000000)
    ap.add_argument("--side", type=int, default=1000)
    ap.add_argument("--only", default="", help="Optional comma-separated pdf names to include")
    ap.add_argument("--use-round-side", action="store_true", help="Use generar.lado_ronda(seed) (992/1008) when available")
    ap.add_argument("--ref-side-1000", default="", help="Comma-separated pdf names whose referencia.py must be checked at side=1000")
    args = ap.parse_args()

    base_exe = args.baseline or args.kret
    base_label = args.baseline_label if args.baseline else "KRET"
    skip_str = args.baseline_skip if args.baseline else args.kret_skip
    base_skip = {x.strip() for x in skip_str.split(",") if x.strip()}
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    ref_1000_set = {x.strip() for x in args.ref_side_1000.split(",") if x.strip()}

    arena = load_arena_module(args.arena_dir, args.refs)
    con_umbral_ref = set(getattr(arena, "CON_UMBRAL_REF",
                                 {"babel", "oraculo", "firmamento", "enigma", "cebolla", "helipuerto"}))
    umbral_ref = float(getattr(arena, "UMBRAL_REF", 16.0))
    testigos = getattr(arena, "TESTIGOS", {}) if arena is not None else {}

    side = args.side
    if args.use_round_side and args.seed is not None and arena is not None and hasattr(arena, "_generar"):
        gen = arena._generar()
        if hasattr(gen, "lado_ronda"):
            side = int(gen.lado_ronda(args.seed))
            print(f"Using pdf-arena round side: {side}x{side} (seed={args.seed})")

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

    hdr = (f"{'TEST':<20} | {'V5 ms':>8} {'CPU':>7} {'RSS':>6} | "
           f"{base_label + ' ms':>8} {'CPU':>7} {'RSS':>6} | {'DELTA':>7} | "
           f"{'MAE ref':>7} {'MAE cmp':>8} | {'WITNESS':<7}")
    print(hdr)
    print("-" * len(hdr))

    tot_pgb = 0.0
    tot_base = 0.0
    tot_pgb_cmp = 0.0
    failures = 0

    for pdf, sess, page in sessions:
        if only_set and pdf not in only_set:
            continue
        pdf_path = os.path.join(args.pdfs, f"singularidad_{pdf}.pdf")
        if not os.path.exists(pdf_path):
            continue
        label = f"{pdf}/{sess}"

        # Run BoquitaPDF (v5-wip)
        eff_side = 1000 if pdf in ref_1000_set else side
        rc1, w1, c1, r1, out1, err1, ppm1 = run_one_rusage(
            args.pgb, pdf_path, eff_side, os.path.join(args.out, f"pgb_{pdf}_{sess}"), page
        )
        ok1 = (rc1 == 0 and os.path.exists(ppm1))
        img1 = read_ppm(ppm1) if ok1 else None
        unif1 = bool((img1 == img1[0, 0]).all()) if img1 is not None else True
        if not ok1 or unif1:
            failures += 1
            print(f"FAIL PGB {label}: rc={rc1} unif={unif1} out={out1.strip()} err={err1.strip()}")
        elif err1.strip():
            print(f"  [dbg {label}] {err1.strip()}")

        # Run baseline (e.g. v3.1.1) back-to-back on same runner
        img2 = None
        w2 = c2 = r2 = 0.0
        if base_exe and os.path.exists(base_exe) and pdf not in base_skip:
            rc2, w2, c2, r2, out2, err2, ppm2 = run_one_rusage(
                base_exe, pdf_path, eff_side, os.path.join(args.out, f"base_{pdf}_{sess}"), page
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
                    f"pgb_shape={img1.shape} ref_shape={ref_img.shape} "
                    f"pgb_mean={img1.mean((0,1)).round(1)} ref_mean={ref_img.mean((0,1)).round(1)}"
                )

        # Arena witnesses (babel, gigapixel, abismo, ovillo, guiones)
        wit_str = "-"
        if img1 is not None and pdf in testigos and img1.shape[0] == img1.shape[1] and args.seed is not None:
            w_err = testigos[pdf](img1, args.seed)
            if w_err:
                wit_str = "FAIL"
                failures += 1
                print(f"FAIL WITNESS {label} (seed={args.seed}): {w_err}")
            else:
                wit_str = "OK"

        cmp_mae_str = "    -   "
        if img1 is not None and img2 is not None:
            mk = mae_diff(img1, img2)
            cmp_mae_str = f"{mk:8.2f}"

        tot_pgb += w1
        if w2 > 0:
            tot_base += w2
            tot_pgb_cmp += w1
            delta_pct = ((w1 - w2) / w2) * 100.0
            delta_s = f"{delta_pct:+6.1f}%"
        else:
            delta_s = "   -   "
        b_ms = f"{w2*1000:8.1f}" if w2 > 0 else "       -"
        b_cpu = f"{c2*1000:7.0f}" if w2 > 0 else "      -"
        b_rss = f"{r2:5.1f}M" if w2 > 0 else "     -"

        print(
            f"{label:<20} | {w1*1000:8.1f} {c1*1000:7.0f} {r1:5.1f}M | "
            f"{b_ms} {b_cpu} {b_rss} | {delta_s} | {ref_str} {cmp_mae_str} | {wit_str:<7}",
            flush=True,
        )

    print("-" * len(hdr))
    delta_tot = f"{((tot_pgb_cmp - tot_base) / tot_base) * 100.0:+6.1f}%" if tot_base > 0 else "   -   "
    print(f"{'TOTAL':<20} | {tot_pgb*1000:8.1f}                | {tot_base*1000:8.1f}                | {delta_tot} |")
    if failures > 0:
        print(f"\nFAILED {failures} checks!")
        sys.exit(1)
    print("\nALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
