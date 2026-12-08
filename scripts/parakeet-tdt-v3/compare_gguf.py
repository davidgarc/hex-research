import sys, hashlib
from gguf import GGUFReader
a, b = GGUFReader(sys.argv[1]), GGUFReader(sys.argv[2])
ta = {t.name: t for t in a.tensors}; tb = {t.name: t for t in b.tensors}
print("tensors:", len(ta), len(tb), "names equal:", set(ta) == set(tb))
diffs = 0
for n in ta:
    x, y = ta[n], tb.get(n)
    if y is None or x.tensor_type != y.tensor_type or x.data.tobytes() != y.data.tobytes():
        diffs += 1; print("DIFF", n)
print(f"identical tensors: {len(ta)-diffs}/{len(ta)} diffs={diffs}")
def kv(r):
    out = {}
    for k, f in r.fields.items():
        try: out[k] = f.contents()
        except Exception: out[k] = bytes(f.parts[-1]).hex()[:64]
    return out
ka, kb = kv(a), kv(b)
for k in sorted(set(ka) | set(kb)):
    if ka.get(k) != kb.get(k):
        va, vb = str(ka.get(k))[:120], str(kb.get(k))[:120]
        print(f"KV DIFF {k}: ours={va!r} theirs={vb!r}")
