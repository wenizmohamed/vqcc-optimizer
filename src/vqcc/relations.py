"""Relation layouts for the dfthcsos (FeMoCo DFTHC) circuit factorization.

The two layout strings below are copied verbatim from the author's Kaggle
kernels (REL_G10_LEAF9 from kernels/cpu_v9_c44_g10_leaf9.py, REL_G10_WIRES50
from kernels/cpu_w4v7_c43_g10_wires50.py). They are written in the relation
file format consumed by the competition tools: one relation per line,

    <loader k> | <col>:<bit> [<col>:<bit> ...] | <target col or F:<id>>

A line whose right-hand side is a plain column number is a bit-0 wire.
A line whose right-hand side is F:<id> is a bit-1 relation.
"""

REL_G10_LEAF9 = '2 | 0:0 | 93\n2 | 1:0 | 114\n2 | 2:0 | 21\n2 | 3:0 | 109\n2 | 4:0 | 3\n3 | 0:0 | 10\n3 | 1:0 | 10\n3 | 2:0 | 94\n3 | 3:0 | 62\n3 | 4:0 | 62\n4 | 0:0 | 27\n4 | 1:0 | 111\n4 | 2:0 | 91\n4 | 3:0 | 81\n4 | 4:0 | 14\n6 | 0:0 | 66\n6 | 1:0 | 42\n6 | 2:0 | 38\n6 | 3:0 | 22\n6 | 4:0 | 79\n8 | 0:0 | 101\n8 | 1:0 | 110\n8 | 2:0 | 5\n8 | 3:0 | 99\n8 | 4:0 | 49\n9 | 0:0 | 44\n9 | 1:0 | 20\n9 | 2:0 | 4\n9 | 3:0 | 125\n9 | 4:0 | 62\n10 | 0:0 | 16\n10 | 1:0 | 125\n10 | 2:0 | 119\n10 | 3:0 | 63\n10 | 4:0 | 52\n12 | 0:0 | 106\n12 | 1:0 | 53\n12 | 2:0 | 121\n12 | 3:0 | 113\n12 | 4:0 | 67\n13 | 0:0 | 93\n13 | 1:0 | 93\n13 | 2:0 | 93\n13 | 3:0 | 21\n13 | 4:0 | 21\n14 | 0:0 | 74\n14 | 1:0 | 61\n14 | 2:0 | 70\n14 | 3:0 | 41\n14 | 4:0 | 54\n8 | 0:1 2:1 4:1 | F:8150\n8 | 3:1 2:1 1:1 | F:8151\n9 | 3:1 0:1 4:1 2:1 1:1 | F:9150\n10 | 0:1 1:1 3:1 4:1 2:1 | F:10150\n12 | 0:1 1:1 4:1 2:1 3:1 | F:12150\n13 | 4:1 2:1 0:1 | F:13150\n13 | 1:1 2:1 3:1 | F:13151\n14 | 4:1 2:1 3:1 | F:14150\n14 | 0:1 2:1 1:1 | F:14151\n'


REL_G10_WIRES50 = '2 | 0:0 | 93\n2 | 1:0 | 114\n2 | 2:0 | 21\n2 | 3:0 | 109\n2 | 4:0 | 3\n3 | 0:0 | 10\n3 | 1:0 | 10\n3 | 2:0 | 94\n3 | 3:0 | 62\n3 | 4:0 | 62\n4 | 0:0 | 27\n4 | 1:0 | 111\n4 | 2:0 | 91\n4 | 3:0 | 81\n4 | 4:0 | 14\n6 | 0:0 | 66\n6 | 1:0 | 42\n6 | 2:0 | 38\n6 | 3:0 | 22\n6 | 4:0 | 79\n8 | 0:0 | 101\n8 | 1:0 | 110\n8 | 2:0 | 5\n8 | 3:0 | 99\n8 | 4:0 | 49\n9 | 0:0 | 44\n9 | 1:0 | 20\n9 | 2:0 | 4\n9 | 3:0 | 125\n9 | 4:0 | 62\n10 | 0:0 | 16\n10 | 1:0 | 125\n10 | 2:0 | 119\n10 | 3:0 | 63\n10 | 4:0 | 52\n12 | 0:0 | 106\n12 | 1:0 | 53\n12 | 2:0 | 121\n12 | 3:0 | 113\n12 | 4:0 | 67\n13 | 0:0 | 93\n13 | 1:0 | 93\n13 | 2:0 | 93\n13 | 3:0 | 21\n13 | 4:0 | 21\n14 | 0:0 | 74\n14 | 1:0 | 61\n14 | 2:0 | 70\n14 | 3:0 | 41\n14 | 4:0 | 54\n'


def parse_relations(text):
    """Parse a relation layout string into a list of dicts.

    Each entry: {"k": int, "terms": [(col, bit), ...], "target": str,
    "kind": "wire" (bit-0) or "relation" (bit-1, target is F:<id>)}.
    """
    out = []
    for line in text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        left, terms_s, target = [p.strip() for p in line.split("|")]
        terms = []
        for tok in terms_s.split():
            col, bit = tok.split(":")
            terms.append((int(col), int(bit)))
        kind = "relation" if target.startswith("F:") else "wire"
        out.append({"k": int(left), "terms": terms, "target": target, "kind": kind})
    return out


def summarize(text):
    rels = parse_relations(text)
    wires = [r for r in rels if r["kind"] == "wire"]
    bit1 = [r for r in rels if r["kind"] == "relation"]
    loaders = sorted({r["k"] for r in rels})
    cols = sorted({c for r in rels for c, _ in r["terms"]})
    return {
        "lines": len(rels),
        "bit0_wires": len(wires),
        "bit1_relations": len(bit1),
        "loaders": loaders,
        "term_columns": cols,
    }
