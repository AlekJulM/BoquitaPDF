#!/usr/bin/env python3
"""paginas.py EXE [--self-test] [--mem-mb N] [--threads N] [FILE.pdf...]:
A page must render identically when drawn alone and when drawn after other pages,
and mixed-fanout page trees must resolve every page index to the exact page.
"""
import concurrent.futures as C
import hashlib
import os
import re
import subprocess
import sys
import tempfile

try:
    import resource
except ImportError:
    resource = None


def build_pdf(path, objs):
    out = b'%PDF-1.7\n'
    off = {}
    for k in sorted(objs):
        off[k] = len(out)
        out += b'%d 0 obj\n%s\nendobj\n' % (k, objs[k])
    xref_off = len(out)
    n = max(objs) + 1
    rows = [b'0000000000 65535 f \n']
    for i in range(1, n):
        rows.append(b'%010d 00000 n \n' % off.get(i, 0))
    out += b'xref\n0 %d\n' % n + b''.join(rows)
    out += b'trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n' % (n, xref_off)
    with open(path, 'wb') as f:
        f.write(out)


def load_ppm_rgb(path):
    with open(path, 'rb') as f:
        data = f.read()
    head = data.split(None, 4)
    w, h = int(head[1]), int(head[2])
    return w, h, data[len(data) - 3 * w * h:]


def make_preexec(mem_mb):
    if not mem_mb or resource is None or not sys.platform.startswith('linux'):
        return None
    limit = mem_mb * 1024 * 1024

    def _limit():
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    return _limit


def run_pages(exe, pdf_path, pages, prefix, side=150, env=None, preexec=None):
    rc = 0
    timed_out = False
    try:
        r = subprocess.run(
            [exe, pdf_path, str(side), prefix, *map(str, pages)],
            capture_output=True,
            text=True,
            timeout=40,
            env=env,
            preexec_fn=preexec,
        )
        out = r.stdout
        rc = r.returncode
    except subprocess.TimeoutExpired:
        out = ''
        timed_out = True
    hashes = {}
    for p in pages:
        ppm = f'{prefix}_p{p}.ppm'
        if os.path.exists(ppm):
            with open(ppm, 'rb') as f:
                hashes[p] = hashlib.md5(f.read()).hexdigest()
            os.unlink(ppm)
    m = re.search(r'"paginas":(\d+)', out)
    return hashes, (int(m[1]) if m else 0), rc, timed_out


def check_self_tests(exe, tmpdir):
    # 1. Mixed-fanout /Pages tree: 2-kid parent over 3-kid and 1-kid /Pages children
    #    (guards against fast-index assumptions that missing kids are single leaf pages).
    colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 0),
        (0, 128, 0),
        (0, 0, 128),
        (128, 128, 0),
    ]
    objs = {
        1: b'<</Type/Catalog/Pages 2 0 R>>',
        2: b'<</Type/Pages/MediaBox[0 0 200 200]/Kids[3 0 R 4 0 R]/Count 10>>',
        3: b'<</Type/Pages/Parent 2 0 R/Kids[10 0 R 11 0 R 5 0 R]/Count 5>>',
        5: b'<</Type/Pages/Parent 3 0 R/Kids[6 0 R]/Count 3>>',
        6: b'<</Type/Pages/Parent 5 0 R/Kids[12 0 R 13 0 R 14 0 R]/Count 3>>',
        4: b'<</Type/Pages/Parent 2 0 R/Kids[7 0 R 8 0 R]/Count 5>>',
        7: b'<</Type/Pages/Parent 4 0 R/Kids[15 0 R 16 0 R 17 0 R]/Count 3>>',
        8: b'<</Type/Pages/Parent 4 0 R/Kids[18 0 R 19 0 R]/Count 2>>',
    }
    parents = [3, 3, 6, 6, 6, 7, 7, 7, 8, 8]
    for idx, (r, g, b) in enumerate(colors):
        pnum = 10 + idx
        cnum = 30 + idx
        stream = b'%.4f %.4f %.4f rg 0 0 200 200 re f' % (r / 255.0, g / 255.0, b / 255.0)
        objs[pnum] = (
            b'<</Type/Page/Parent %d 0 R/Contents %d 0 R/Resources<<>>>>' % (parents[idx], cnum)
        )
        objs[cnum] = b'<</Length %d>>\nstream\n%s\nendstream' % (len(stream), stream)

    tree_pdf = os.path.join(tmpdir, 'mixed_page_tree.pdf')
    build_pdf(tree_pdf, objs)

    seq_pref = os.path.join(tmpdir, 'tree_seq')
    all_pages = list(range(1, 11))
    subprocess.check_call(
        [exe, tree_pdf, '100', seq_pref, *map(str, all_pages)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=40,
    )
    bad = []
    for p in all_pages:
        seq_ppm = f'{seq_pref}_p{p}.ppm'
        solo_pref = os.path.join(tmpdir, f'tree_solo_{p}')
        subprocess.check_call(
            [exe, tree_pdf, '100', solo_pref, str(p)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=40,
        )
        solo_ppm = f'{solo_pref}_p{p}.ppm'
        b_seq = open(seq_ppm, 'rb').read()
        b_solo = open(solo_ppm, 'rb').read()
        if b_seq != b_solo:
            bad.append((f'mixed_page_tree p{p}', 'seq!=solo'))
        w, h, px = load_ppm_rgb(solo_ppm)
        got = tuple(px[3 * ((h // 2) * w + (w // 2)):3 * ((h // 2) * w + (w // 2)) + 3])
        exp = colors[p - 1]
        if max(abs(a - b) for a, b in zip(got, exp)) > 4:
            bad.append((f'mixed_page_tree p{p}', f'wanted {exp} got {got}'))
        os.unlink(seq_ppm)
        os.unlink(solo_ppm)

    # 2. Cross-page state isolation: large (>2 KB) shared Form XObject with overlapping antialiased edges
    #    + repeated rect clips across 5 pages (exercises show_kept_form and seen_mask).
    form_ops = []
    for k in range(36):
        cx = 20.0 + (k % 6) * 28.0
        cy = 20.0 + (k // 6) * 28.0
        form_ops.append(
            b'%.3f %.3f %.3f rg %.2f %.2f m %.2f %.2f l %.2f %.2f l %.2f %.2f l h f\n'
            % (0.2 + 0.02 * k, 0.8 - 0.015 * k, 0.3 + 0.01 * k,
               cx - 16.3, cy - 15.7, cx + 16.7, cy - 14.2, cx + 15.1, cy + 16.4, cx - 14.9, cy + 15.3)
        )
    form_stm = b''.join(form_ops)
    assert len(form_stm) > 2000
    objs2 = {
        1: b'<</Type/Catalog/Pages 2 0 R>>',
        2: b'<</Type/Pages/MediaBox[0 0 200 200]/Kids[3 0 R 4 0 R 5 0 R 6 0 R 7 0 R]/Count 5>>',
        20: b'<</Type/XObject/Subtype/Form/BBox[0 0 200 200]/Resources<<>>/Length %d>>\nstream\n%s\nendstream'
        % (len(form_stm), form_stm),
    }
    for i in range(5):
        c = (
            b'0.95 0.94 0.90 rg 0 0 200 200 re f /F Do '
            b'q 10 10 180 180 re W n %.2f %.2f 0.1 rg %d %d 40 40 re f Q '
            b'q 10 10 180 180 re W n 0.1 0.2 0.7 rg %d %d 20 20 re f Q'
            % (0.15 * (i + 1), 1.0 - 0.15 * i, 20 + i * 25, 20 + i * 20, 30 + i * 20, 30 + i * 15)
        )
        objs2[3 + i] = b'<</Type/Page/Parent 2 0 R/Contents %d 0 R/Resources<</XObject<</F 20 0 R>>>>>>' % (30 + i)
        objs2[30 + i] = b'<</Length %d>>\nstream\n%s\nendstream' % (len(c), c)
    iso_pdf = os.path.join(tmpdir, 'cross_page_iso.pdf')
    build_pdf(iso_pdf, objs2)
    seq_h, npages, _, _ = run_pages(exe, iso_pdf, [1, 2, 3, 4, 5], os.path.join(tmpdir, 'iso_seq'))
    if npages != 5:
        bad.append(('cross_page_iso', f'paginas={npages}'))
    else:
        for p in [1, 2, 3, 4, 5]:
            solo_h, _, _, _ = run_pages(exe, iso_pdf, [p], os.path.join(tmpdir, f'iso_s{p}'))
            if seq_h.get(p) != solo_h.get(p):
                bad.append((f'cross_page_iso p{p}', 'seq!=solo'))

    if bad:
        print('paginas.py self-test FAILED:', bad, flush=True)
        return False
    print('paginas.py self-test OK (mixed 10-page tree + 5-page shared-form cross-page isolation)', flush=True)
    return True


def main():
    if len(sys.argv) < 2:
        print('usage: paginas.py EXE [--self-test] [--mem-mb N] [--threads N] [FILE.pdf...]', file=sys.stderr)
        sys.exit(2)
    exe = os.path.abspath(sys.argv[1])
    args = sys.argv[2:]
    do_self = False
    mem_mb = 0
    threads = 0
    files = []
    i = 0
    while i < len(args):
        if args[i] == '--self-test':
            do_self = True
        elif args[i] == '--mem-mb' and i + 1 < len(args):
            i += 1
            mem_mb = int(args[i])
        elif args[i] == '--threads' and i + 1 < len(args):
            i += 1
            threads = int(args[i])
        else:
            files.append(args[i])
        i += 1

    env = dict(os.environ)
    if threads > 0:
        env['PGB_THREADS'] = str(threads)
    preexec = make_preexec(mem_mb)

    with tempfile.TemporaryDirectory() as T:
        ok = True
        if do_self:
            ok = check_self_tests(exe, T)

        if files:
            def check_one(item):
                idx, path = item
                name = os.path.basename(path)
                pref = os.path.join(T, str(idx))
                _, n, rc1, to1 = run_pages(exe, path, [1], pref, env=env, preexec=preexec)
                if rc1 < 0 or to1:
                    print(f'WARN: {name} p1 rc={rc1} timeout={to1}', flush=True)
                if n < 2:
                    return None
                pp = sorted({p for p in (1, 2, 3, 4, n // 2 + 1, n) if 1 <= p <= n})
                seq, _, rcs, tos = run_pages(exe, path, pp, pref, env=env, preexec=preexec)
                if rcs < 0 or tos:
                    print(f'WARN: {name} seq {pp} rc={rcs} timeout={tos}', flush=True)
                bad = []
                for p in pp:
                    solo, _, rcp, top = run_pages(exe, path, [p], pref, env=env, preexec=preexec)
                    if rcp < 0 or top:
                        print(f'WARN: {name} solo p{p} rc={rcp} timeout={top}', flush=True)
                    if seq.get(p) != solo.get(p):
                        bad.append(p)
                return (name, bad) if bad else 0

            with C.ThreadPoolExecutor(4) as pool:
                res = list(pool.map(check_one, enumerate(files)))
            wrong = [r for r in res if r]
            multi = sum(r is not None for r in res)
            print(multi, 'files with several pages,', len(wrong), 'wrong', wrong[:30], flush=True)
            if wrong:
                ok = False

        sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
