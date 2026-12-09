"""pkgclosure.py -- the module closure a packaged entry point actually needs, derived not listed.

WHY THIS EXISTS.  `mkpackage.py` carried CODE as a HAND-WRITTEN list and filtered it with
`if os.path.exists(...)` and no assert, so the shipped module set could only ever shrink quietly.
It did: the bundle omitted `bandpass.py`, `sharednoise.py` and `train_cnn.py` while the shipped
`embed_cnn.py` imports two of them at TOP LEVEL and `deployall.py` subprocess-runs `embed_cnn.py`.
Every in-tree gate passed anyway, because every gate ran the SOURCE tree, whose siblings are
complete.  A package that cannot import is worth exactly zero on a private holdout, so the list
is now DERIVED and asserted equal to the closure.

WHAT IT FOLLOWS.  Two edge kinds, because the deploy path uses both:
  * `import X` / `from X import ...` at ANY depth (module level, inside a function, inside a
    try) -- `ast.walk` does not care, which is the point: a lazily-imported module is still a
    hard dependency of the run.
  * subprocess argv targets -- any string literal ending in `.py` whose basename names a local
    module.  `deployall.run([py, os.path.join(HERE, "features.py"), ...])` is a real dependency
    that no import graph can see.

It deliberately over-approximates (a `.py` string in a comment-like constant pulls a module in).
Over-shipping a module costs bytes; under-shipping one costs the whole submission.
"""
import ast
import os

__all__ = ["local_modules", "direct_needs", "closure"]


def local_modules(src_dir):
    """The set of module names importable from `src_dir` (its top-level *.py basenames)."""
    return {f[:-3] for f in os.listdir(src_dir) if f.endswith(".py") and not f.startswith(".")}


def direct_needs(path, avail):
    """Local modules directly needed by one file: imports at any depth + subprocess .py targets."""
    tree = ast.parse(open(path).read(), filename=path)
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                m = a.name.split(".")[0]
                if m in avail:
                    out.add(m)
        elif isinstance(n, ast.ImportFrom):
            # level > 0 is a relative import; this tree is flat, so only absolute ones can name
            # a sibling module.
            if n.level == 0 and n.module:
                m = n.module.split(".")[0]
                if m in avail:
                    out.add(m)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.endswith(".py"):
            m = os.path.basename(n.value)[:-3]
            if m in avail:
                out.add(m)
    return out


def closure(src_dir, entries):
    """Transitive closure of `entries` (module names) over `direct_needs`, entries included."""
    avail = local_modules(src_dir)
    for e in entries:
        assert e in avail, f"entry {e!r} is not a module in {src_dir}"
    seen, stack = set(), list(entries)
    while stack:
        m = stack.pop()
        if m in seen:
            continue
        seen.add(m)
        for d in direct_needs(os.path.join(src_dir, m + ".py"), avail):
            if d not in seen:
                stack.append(d)
    return seen


if __name__ == "__main__":
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    ents = sys.argv[1:] or ["deployall"]
    for m in sorted(closure(here, ents)):
        print(m + ".py")
