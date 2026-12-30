"""Makes src/pgb_cmap_tables.c out of the CMaps of https://github.com/adobe-type-tools/cmap-resources

    python3 make_cmaps.py folder/of/cmap-resources > src/pgb_cmap_tables.c
"""
import glob
import os
import re
import sys
import zlib

SETS = {
    "GB1": "UniGB-UTF16 UniGB-UCS2 GBK-EUC GBKp-EUC GBK2K GB-EUC GBpc-EUC",
    "CNS1": "UniCNS-UTF16 UniCNS-UCS2 ETen-B5 ETenms-B5 B5pc HKscs-B5 CNS-EUC",
    "Japan1": "UniJIS-UTF16 UniJIS2004-UTF16 UniJIS-UCS2 UniJIS-UCS2-HW 90ms-RKSJ 90msp-RKSJ 90pv-RKSJ 83pv-RKSJ Add-RKSJ Ext-RKSJ EUC H",
    "Korea1": "UniKS-UTF16 UniKS-UCS2 KSCms-UHC KSCms-UHC-HW KSC-EUC KSCpc-EUC",
}
HEX = r"<([0-9a-fA-F]+)>"


def load(files, name, memo):
    """Codespace ranges, {(bytes, code): CID} and writing mode"""
    if name in memo:
        return memo[name]
    text = re.sub(r"%[^\n]*", "", open(files[name], encoding="latin-1").read())
    space, cids = [], {}
    parent = re.search(r"/(\S+)\s+usecmap", text)
    if parent:
        s, c, _ = load(files, parent.group(1), memo)
        space, cids = list(s), dict(c)
    mode = re.search(r"/WMode\s+(\d)\s+def", text)
    for part in re.findall(r"begincodespacerange(.*?)endcodespacerange", text, re.S):
        space += [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in re.findall(HEX + r"\s*" + HEX, part)]
    for part in re.findall(r"begincidrange(.*?)endcidrange", text, re.S):
        for a, b, cid in re.findall(HEX + r"\s*" + HEX + r"\s*(\d+)", part):
            for code in range(int(a, 16), int(b, 16) + 1):
                cids[len(a) // 2, code] = int(cid) + code - int(a, 16)
    for part in re.findall(r"begincidchar(.*?)endcidchar", text, re.S):
        for a, cid in re.findall(HEX + r"\s*(\d+)", part):
            cids[len(a) // 2, int(a, 16)] = int(cid)
    memo[name] = space, cids, int(mode.group(1)) if mode else 0
    return memo[name]


def pack(cids):
    """Ranges in order: how far from the end of the one before (and whether it has more than a code), how many more, and
    how much the CID leaps. A 0 announces another number of bytes"""
    ranges = []
    for n, code in sorted(cids):
        cid = cids[n, code]
        if ranges and ranges[-1][0] == n and ranges[-1][2] == code - 1 and ranges[-1][3] + code - ranges[-1][1] == cid:
            ranges[-1][2] = code
        else:
            ranges.append([n, code, code, cid])
    out = bytearray()

    def put(x):
        while x > 127:
            out.append(x & 127 | 128)
            x >>= 7
        out.append(x)

    bytes_was = code_was = cid_was = 0
    for n, lo, hi, cid in ranges:
        if n != bytes_was:
            put(0)
            put(n)
            bytes_was, code_was = n, 0
        put((lo - code_was) * 2 + (hi > lo) + 1)
        if hi > lo:
            put(hi - lo)
        put((cid - cid_was) * 2 if cid >= cid_was else (cid_was - cid) * 2 - 1)
        code_was, cid_was = hi + 1, cid + hi - lo + 1
    return bytes(out), len(ranges)


def main(root):
    files = {os.path.basename(f): f for f in glob.glob(os.path.join(root, "Adobe-*", "CMap", "*"))}
    memo, rows, blobs, at = {}, [], bytearray(), 0
    for order, names in SETS.items():
        done = []
        for name in names.split():
            for mode in "HV":
                full = mode if name == "H" else name + "-" + mode
                if full not in files:
                    continue
                space, cids, vertical = load(files, full, memo)
                best = None
                for k, (other, theirs) in [(-1, (None, {}))] + list(enumerate(done)):
                    diff = {c: v for c, v in cids.items() if theirs.get(c, 0) != v}
                    diff.update({c: 0 for c in theirs if c not in cids})
                    raw, n = pack(diff)
                    if best is None or len(raw) < len(best[1]):
                        best = k, raw, n
                k, raw, n = best
                z = zlib.compress(raw, 9)
                rows.append((full, order, -1 if k < 0 else at + k, vertical, space, len(blobs), len(z), len(raw), n))
                blobs += z
                done.append((full, cids))
        at += len(done)
    print("/* The predefined CMaps (ISO 32000-1, Table 118), from codes to CIDs. Made by tests/make_cmaps.py out of the CMap Resources\n"
          " * of Adobe: licenses/adobe-cmaps.txt. Each has only what is not as in the one it starts from */")
    print('#include "pgb_internal.h"\n\nstatic const uint8_t k_packed[] = {')
    line = ""
    for b in blobs:
        if len(line) + 4 > 118:
            print(line)
            line = ""
        line += "%d," % b
    print(line + "\n};\n\nconst pgb_cmap_entry pgb_cmap_entries[] = {")
    for full, order, parent, vertical, space, off, zlen, rawlen, n in rows:
        cs = ", ".join("{ {%s}, {%s}, %d }" % (",".join(str(b) for b in a), ",".join(str(b) for b in c), len(a)) for a, c in space)
        print('    { "%s", "%s", %d, %d, %d, { %s }, k_packed + %d, %d, %d, %d },' % (full, order, parent, vertical, len(space), cs, off, zlen, rawlen, n))
    print("};\nconst int pgb_cmap_entries_len = %d;" % len(rows))
    sys.stderr.write("%d CMaps, %d bytes\n" % (len(rows), len(blobs)))


main(sys.argv[1])
