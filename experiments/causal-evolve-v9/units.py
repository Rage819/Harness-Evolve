"""v9. Keep patches relative to their proposal parent. Compose siblings using line
ownership, replay generations in order and validate applied units after building.
All edits of one file participate in the same removal group (interventions.py).
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

X = Path(__file__).resolve().parent
CHG_RE = re.compile(r"\bchg-\d+\b", re.I)


# ------------------------------------------------------------------ git helpers
def _dec(b: bytes) -> str:
    return b.decode("utf-8", "surrogateescape")


def _enc(s: str) -> bytes:
    return s.encode("utf-8", "surrogateescape")


def git(cwd, *args, check=True, inp=None) -> str:
    """git with byte-exact output (no newline translation: CRLF files keep their CR in diffs and patches)."""
    r = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, input=None if inp is None else _enc(inp))
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])}: {_dec(r.stderr).strip()[:300]}")
    return _dec(r.stdout)


def parse_diff(text: str) -> list:
    """[{file, header, hunks: [{text, old: (start, len), new: (start, len)}], whole: bool}] of a git diff."""
    out = []
    for block in re.split(r"(?m)^(?=diff --git )", text):
        if not block.startswith("diff --git "):
            continue
        m = re.match(r"diff --git a/(\S+) b/(\S+)", block)
        fn = m.group(2) if m else "?"
        if "/dev/null" in block.split("\n@@", 1)[0] and "+++ /dev/null" in block:
            fn = m.group(1)
        parts = re.split(r"(?m)^(?=@@ )", block)
        header, hunks = parts[0], []
        for h in parts[1:]:
            hm = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", h)
            hunks.append({"text": h, "old": (int(hm.group(1)), int(hm.group(2) or 1)),
                          "new": (int(hm.group(3)), int(hm.group(4) or 1))})
        whole = not hunks or "new file mode" in header or "deleted file mode" in header or "GIT binary patch" in block \
            or "rename from" in header
        out.append({"file": fn, "header": header, "hunks": hunks, "whole": whole, "block": block})
    return out


def hunk_owners(ws, base: str, head: str, f: dict, h: dict | None, commit_ids: dict, man_files: dict) -> set:
    """Change ids owning one hunk (h None = the whole file block)."""
    commits = set()
    if h is not None and h["new"][1] > 0:
        s, n = h["new"]
        out = git(ws, "blame", "-l", "-s", "-L", f"{s},{s + n - 1}", f"{base}..{head}", "--", f["file"], check=False)
        new_lines = [ln for ln in h["text"].split("\n")[1:] if ln[:1] in (" ", "+")]
        for k, ln in enumerate(out.split("\n")):
            if k >= len(new_lines) or not new_lines[k].startswith("+") or ln.startswith("^"):
                continue   # context line, or a line older than the round's base
            sha = ln.split(" ", 1)[0]
            if sha:
                commits.add(sha)
    if not commits:
        out = git(ws, "log", "--format=%H", f"{base}..{head}", "--", f["file"], check=False)
        commits = {x for x in out.split() if x}
    ids = set()
    for sha in commits:
        ids |= commit_ids.get(sha, set())
    if not ids:
        ids = set(man_files.get(f["file"], set()))
    return ids or {"_unlisted"}


class UF:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def added_lines(patch: str) -> list:
    return [ln[1:] for ln in patch.split("\n") if ln.startswith("+") and not ln.startswith("+++")]


def leak(texts: list, task_ids, task_content) -> str | None:
    """None when clean, else the first offending text (cut)."""
    low_ids = [t.lower() for t in task_ids if t and len(str(t)) >= 4]
    for t in texts:
        s = str(t)
        if task_content.search(s):
            return f"TASK_CONTENT: {s.strip()[:120]}"
        sl = s.lower()
        for tid in low_ids:
            if tid in sl:
                return f"task name: {s.strip()[:120]}"
    return None


def apply_check(ws_dir: Path, patch: str, apply: bool = False) -> str | None:
    """None if the patch applies cleanly to the directory (and is applied when apply=True), else git's message."""
    if not patch.strip():
        return None
    for args in ([["--check"]] + ([[]] if apply else [])):
        r = subprocess.run(["git", "apply", *args, "--whitespace=nowarn", "-"], cwd=str(ws_dir), input=_enc(patch),
                           capture_output=True)
        if r.returncode != 0:
            return _dec(r.stderr or r.stdout).strip()[:300] or f"git apply {' '.join(args)} failed"
    return None


def copy_plain(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"), symlinks=True)


# ------------------------------------------------------------------ [FINAL5] line-level ownership and composition
BLOCK_RE = re.compile(r"\b(chg-\d+)\s+(begin|end)\b", re.I)


def _lines(b: bytes) -> list:
    """Byte-exact lines with their endings (join() gives b back)."""
    parts = b.split(b"\n")
    return [p + b"\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def _chg_num(cid: str):
    m = re.match(r"chg-(\d+)$", str(cid), re.I)
    return (0, int(m.group(1)), "") if m else (1, 0, str(cid))


def parse_u0(block: str) -> list:
    """Hunks of a -U0 file block: [{i1, i2, dels: [bytes], adds: [bytes], new_start}] (0-based base range [i1, i2)
    replaced by adds; '\\ No newline at end of file' handled byte-exactly)."""
    out = []
    for h in re.split(r"(?m)^(?=@@ )", block)[1:]:
        hm = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[^\n]*\n", h)
        s, n = int(hm.group(1)), int(hm.group(2) if hm.group(2) is not None else 1)
        ns = int(hm.group(3))
        dels, adds, last = [], [], None
        body = h[hm.end():]
        rows = body.split("\n")
        if rows and rows[-1] == "":
            rows = rows[:-1]
        for ln in rows:
            if ln.startswith("\\"):
                if last is not None and last[-1] and last[-1][-1].endswith(b"\n"):
                    last[-1][-1] = last[-1][-1][:-1]
                continue
            if ln[:1] == "-":
                dels.append(_enc(ln[1:]) + b"\n")
                last = (None, dels)
            elif ln[:1] == "+":
                adds.append(_enc(ln[1:]) + b"\n")
                last = (None, adds)
        i1 = s - 1 if n > 0 else s
        out.append({"i1": i1, "i2": i1 + n, "dels": dels, "adds": adds, "new_start": ns})
    return out


def compose(base: bytes, ops: list):
    """base with the ops applied; ops = [(i1, i2, [lines], order)] on base line indices. -> (bytes, None) or
    (None, conflict message). Insertions at one point keep `order`; a line replaced by two ops, or an insertion
    strictly inside a replaced range, is a conflict (= the same lines edited by two units)."""
    L = _lines(base)
    ops = sorted(ops, key=lambda o: (o[0], o[1] > o[0], o[3]))
    reps = sorted([o for o in ops if o[1] > o[0]], key=lambda o: o[0])
    for a, b in zip(reps, reps[1:]):
        if b[0] < a[1]:
            return None, f"lines {a[0] + 1}-{a[1]} and {b[0] + 1}-{b[1]} edited by two units"
    for o in ops:
        if o[1] == o[0] and any(r[0] < o[0] < r[1] for r in reps):
            return None, f"insertion at line {o[0]} inside a range another unit replaces"
        if o[1] > len(L) or o[0] > len(L):
            return None, f"op beyond the end of the file ({o[0]}..{o[1]} > {len(L)} lines)"
    out, k = [], 0
    for i1, i2, new, _o in ops:
        out += L[k:i1]
        out += list(new)
        k = max(k, i2)
    out += L[k:]
    return b"".join(out), None


def _blame_lines(ws, base, head, fn) -> list:
    """sha (or None = older than base) of each line of fn at head."""
    out = git(ws, "blame", "-l", "-s", f"{base}..{head}", "--", fn, check=False)
    res = []
    for ln in out.split("\n"):
        if not ln.strip():
            continue
        t = ln.split(" ", 1)[0]
        res.append(None if t.startswith("^") else t)
    return res


def _delim_owner(head_lines: list) -> list:
    """chg id owning each head line by the <!-- chg-N begin --> ... <!-- chg-N end --> delimiters (markers included)."""
    own, cur = [None] * len(head_lines), None
    for k, b in enumerate(head_lines):
        m = BLOCK_RE.search(_dec(b))
        if m and m.group(2).lower() == "begin":
            cur = m.group(1).lower()
            own[k] = cur
        elif m and m.group(2).lower() == "end":
            own[k] = m.group(1).lower() if cur is None else cur
            cur = None
        else:
            own[k] = cur
    return own


def _deleting_ids(ws, base, head, fn, i1, i2, commit_ids) -> set:
    """Change ids of the commits that deleted base lines [i1, i2) (reverse blame); empty if unknown."""
    out = git(ws, "blame", "--reverse", "-l", "-s", "-L", f"{i1 + 1},{i2}", f"{base}..{head}", "--", fn, check=False)
    revs = [x for x in git(ws, "rev-list", "--reverse", "--ancestry-path", f"{base}..{head}", check=False).split() if x]
    base_sha = git(ws, "rev-parse", base, check=False).strip()
    order = [base_sha] + revs
    ids = set()
    for ln in out.split("\n"):
        if not ln.strip():
            continue
        sha = ln.split(" ", 1)[0].lstrip("^")
        full = next((r for r in order if r.startswith(sha)), None)
        if full is None or order.index(full) + 1 >= len(order):
            return set()
        nxt = order[order.index(full) + 1]
        if len(commit_ids.get(nxt, set())) != 1:
            return set()
        ids |= commit_ids[nxt]
    return ids


def file_info(ws, base, head, fn) -> dict:
    """Head lines, delimiter owner and blame sha of every head line of one text file."""
    hl = _lines(_enc(git(ws, "show", f"{head}:{fn}", check=False)))
    return {"delim": _delim_owner(hl), "blame": _blame_lines(ws, base, head, fn)}


def multi_block_commits(infos: dict) -> set:
    """Commits that wrote lines inside the blocks of two or more different changes (one commit for several
    changes): for their lines the delimiters alone decide."""
    seen = defaultdict(set)
    for inf in infos.values():
        for d, sha in zip(inf["delim"], inf["blame"]):
            if d and sha:
                seen[sha].add(d)
    return {sha for sha, ds in seen.items() if len(ds) > 1}


def delim_owners(d: str, sha, commit_ids: dict, primary: dict, multi: set, low: dict) -> set:
    """Owners of an added line inside chg-d's block: d, plus the change of the commit that wrote it when that commit
    is another change editing d's block (a real overlap): its subject's leading id differs from d and it is not a
    one-commit-for-several-changes commit, or (no leading id) it does not name d at all."""
    o = {low[d]}
    cids = commit_ids.get(sha, set()) if sha else set()
    if not cids:
        return o
    p = primary.get(sha)
    if p:
        if p != low[d] and not (low[d] in cids and sha in multi):
            o.add(p)
    elif low[d] not in cids:
        o |= cids
    return o


def line_pieces(ws, base, head, f, commit_ids, man_files, low, info=None, primary=None, multi=None) -> list:
    """[(owners, op)] of one text file block: -U0 hunks split at change boundaries. Owner of an added line: its
    <!-- chg-N begin/end --> block first (+ the change of the commit that wrote it, when that commit names exactly one
    other change = a real overlap); else the change(s) of its commit (git blame); else the manifest changes listing
    the file. Whitespace-only lines outside blocks go with the next owned line of the hunk (else the previous one).
    A hunk that also deletes base lines: the deletion goes with the run of the change whose commit deleted them
    (reverse blame), runs before / after it become insertions before / after the deleted range; unknown -> one op
    owned by all its changes (merged)."""
    fn = f["file"]
    info = info or file_info(ws, base, head, fn)
    delim, blame = info["delim"], info["blame"]
    primary, multi = primary or {}, multi or set()
    fb_ids = set(man_files.get(fn, set())) or {"_unlisted"}
    out = []
    for h in parse_u0(f["u0"]):
        owners = []
        for j, _b in enumerate(h["adds"]):
            k = h["new_start"] - 1 + j
            d = delim[k] if k < len(delim) else None
            sha = blame[k] if k < len(blame) else None
            cids = commit_ids.get(sha, set()) if sha else set()
            if d and d in low:
                o = delim_owners(d, sha, commit_ids, primary, multi, low)
            elif d is None and not _b.strip():
                o = None   # attach later
            else:
                o = set(cids) or set(fb_ids)
            owners.append(o)
        for j in range(len(owners)):   # whitespace lines: next owned line, else previous
            if owners[j] is None:
                nxt = next((owners[x] for x in range(j + 1, len(owners)) if owners[x] is not None), None)
                prv = next((owners[x] for x in range(j - 1, -1, -1) if owners[x] is not None), None)
                owners[j] = nxt or prv
        runs = []   # [owners, [lines]]
        for o, b in zip(owners, h["adds"]):
            o = frozenset(o or fb_ids)
            if runs and runs[-1][0] == o:
                runs[-1][1].append(b)
            else:
                runs.append([o, [b]])
        i1, i2 = h["i1"], h["i2"]
        if i2 == i1:
            out += [(set(o), (i1, i1, ls)) for o, ls in runs]
            continue
        dids = _deleting_ids(ws, base, head, fn, i1, i2, commit_ids)
        if not runs:
            out.append((dids or set(fb_ids), (i1, i2, [])))
            continue
        hit = [k for k, (o, _ls) in enumerate(runs) if dids and set(o) == dids]
        if len(runs) == 1 or len(hit) != 1:
            allo = set().union(*[set(o) for o, _ls in runs]) | dids
            out.append((allo, (i1, i2, [b for _o, ls in runs for b in ls])))
            continue
        k0 = hit[0]
        for k, (o, ls) in enumerate(runs):
            op = (i1, i2, ls) if k == k0 else ((i1, i1, ls) if k < k0 else (i2, i2, ls))
            out.append((set(o), op))
    return out


def unit_patch(fn: str, base_b: bytes, new_b: bytes) -> str:
    """A git-format -U3 patch of one file from its two contents (byte-exact)."""
    with tempfile.TemporaryDirectory() as td:
        for side, b in (("a", base_b), ("b", new_b)):
            p = Path(td) / side / fn
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
        return git(td, "diff", "--no-index", "--no-prefix", "--binary", "-U3", f"a/{fn}", f"b/{fn}", check=False)


def unit_ops(pristine: Path, patch: str):
    """-> ({file: [(i1, i2, lines)]}, [whole-file blocks], None) of a unit's patch applied ALONE to the pristine files,
    or (None, None, git's message). Text files: line ops = difference pristine -> pristine + patch (difflib);
    new / deleted / binary / renamed files: their blocks (applied with git apply)."""
    import difflib
    ops, whole = {}, []
    files = parse_diff(patch or "")
    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        text = []
        for f in files:
            if f["whole"]:
                whole.append(f["block"] if f["block"].endswith("\n") else f["block"] + "\n")
                continue
            src = Path(pristine) / f["file"]
            if not src.is_file():
                return None, None, f"{f['file']} missing in the workspace"
            (w / f["file"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, w / f["file"])
            text.append(f)
        if text:
            why = apply_check(w, "".join(f["block"] if f["block"].endswith("\n") else f["block"] + "\n" for f in text),
                              apply=True)
            if why:
                return None, None, why
        for f in text:
            a = _lines((Path(pristine) / f["file"]).read_bytes())
            b = _lines((w / f["file"]).read_bytes())
            sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
            ops[f["file"]] = [(i1, i2, b[j1:j2]) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal"]
    return ops, whole, None


class Composer:
    """[FINAL5] Applies units to a workspace by composing their line ops on the PRISTINE files (the workspace before
    any unit): each unit's ops = its patch applied alone to the pristine copy (unit_ops), so adjacent blocks of
    different units (same insertion point) combine in unit order, any subset gives the same text as applying them in
    order, and only real overlaps (the same lines edited by two units) conflict. Whole-file blocks (new / deleted /
    binary files) are applied with git apply. add() is atomic: on a conflict nothing is written."""

    def __init__(self, pristine: Path):
        self.pristine = Path(pristine)
        self.ops = defaultdict(list)   # file -> [(i1, i2, lines, order)]
        self.whole_files = set()
        self.order = 0
        self._prev = None

    def add(self, target: Path, patch: str) -> str | None:
        ops, whole, why = unit_ops(self.pristine, patch)
        if why:
            return why
        wfiles = {f["file"] for f in parse_diff("".join(whole))}
        if wfiles & (set(self.ops) | self.whole_files) or set(ops) & self.whole_files:
            return f"whole-file change on a file another unit changes: {sorted(wfiles | set(ops))}"
        new = {}
        for fn, os_ in ops.items():
            cand = self.ops[fn] + [(i1, i2, ls, self.order + k) for k, (i1, i2, ls) in enumerate(os_)]
            b, why = compose((self.pristine / fn).read_bytes(), cand)
            if why:
                return f"{fn}: {why}"
            new[fn] = (b, cand)
        for blk in whole:
            why = apply_check(Path(target), blk, apply=False)
            if why:
                return why
        self._prev = ({k: list(v) for k, v in self.ops.items()}, set(self.whole_files), self.order)
        for blk in whole:
            why = apply_check(Path(target), blk, apply=True)
            if why:
                return why
        for fn, (b, cand) in new.items():
            (Path(target) / fn).write_bytes(b)
            self.ops[fn] = cand
        self.whole_files |= wfiles
        self.order += sum(len(v) for v in ops.values()) + 1
        return None

    def undo(self):
        """Forget the last add() (the caller restores the workspace files)."""
        if self._prev is not None:
            ops, wf, self.order = self._prev
            self.ops = defaultdict(list, ops)
            self.whole_files = wf
            self._prev = None


# ------------------------------------------------------------------ split
def split_units(ws: Path, base: str, head: str, manifest: dict, *, bench: str, plugin_file: str, task_ids,
                task_content, classes: set, harness: Path, max_units: int = 6) -> dict:
    """-> {"units": [unit dicts without eid], "rules": [rule change dicts], "rejected": [...], "hunks": n}.
    harness = a plain copy of the current harness (= the AHE workspace at base) for the clean-apply checks."""
    changes = [ch for ch in (manifest or {}).get("changes") or [] if isinstance(ch, dict)]
    rej, rules = [], []
    owned = {"v6_plugin.json", "v6_meta.json", "v6_units.json", plugin_file}
    ids = [str(ch.get("id") or f"chg-{k + 1}") for k, ch in enumerate(changes)]
    by_id = dict(zip(ids, changes))
    if len(ids) != len(by_id):
        raise ValueError("duplicate change id")
    for change in changes:
        deps = change.get("depends_on", [])
        if not isinstance(deps, list) or not all(isinstance(x, str) and x for x in deps):
            raise ValueError("depends_on must list nonempty IDs")
    man_files = defaultdict(set)
    for cid, ch in by_id.items():
        kind = str(ch.get("kind") or "").lower()
        if kind in ("situ", "check") or str(ch.get("constraint_level") or "").lower() == "plugin_rule":
            continue
        for fn in ch.get("files") or []:
            man_files[str(fn).lstrip("./").replace("workspace/", "", 1)].add(cid)
    commit_ids, primary = {}, {}
    low = {cid.lower(): cid for cid in ids}
    for ln in git(ws, "log", "--format=%H%x09%s%x09%b%x1e", f"{base}..{head}", check=False).split("\x1e"):
        ln = ln.strip()
        if not ln:
            continue
        sha, _, msg = ln.partition("\t")
        found = {m.lower() for m in CHG_RE.findall(msg)} | {cid.lower() for cid in ids if cid and cid in msg}
        commit_ids[sha] = {low[x] for x in found if x in low}
        pm = re.match(r"\s*(chg-\d+)\b", msg, re.I)   # [FINAL5] the subject's leading change id
        if pm and pm.group(1).lower() in low:
            primary[sha] = low[pm.group(1).lower()]
    # plugin rules: changes of kind situ / check (no workspace hunks of their own)
    for cid, ch in by_id.items():
        kind = str(ch.get("kind") or "").lower()
        if kind not in ("situ", "check") and str(ch.get("constraint_level") or "").lower() != "plugin_rule":
            continue
        g = str(ch.get("target_class") or "none")
        txt = str(ch.get("rule_text") or ch.get("text") or "").strip()
        why = None if g in classes else f"plugin rule needs a target_class from causal_graph.md (got {g!r})"
        why = why or (None if txt else "plugin rule without rule_text")
        why = why or leak([txt], task_ids, task_content)
        if why:
            rej.append({"chg_ids": [cid], "reason": why})
        else:
            rules.append({"chg_id": cid, "depends_on": ch.get("depends_on", []), "target": g, "text": txt, "wtype": ch.get("wtype") or None,
                          "why": str(ch.get("description") or "")[:400]})
    diff = git(ws, "diff", "--binary", "-U3", base, head)
    files = parse_diff(diff)
    u0 = {f["file"]: f["block"] for f in parse_diff(git(ws, "diff", "--binary", "-U0", base, head))}   # [FINAL5]
    infos = {f["file"]: file_info(ws, base, head, f["file"]) for f in files
             if f["file"] not in owned and not f["whole"] and f["file"] in u0}
    multi = multi_block_commits(infos)
    uf = UF()
    pieces = []   # (owners, file dict, op (i1, i2, lines, seq) or None = whole file block)
    seq = 0
    for f in files:
        if f["file"] in owned:
            rej.append({"file": f["file"], "reason": "plugin-owned file (pinned); plugin rules only as a situ/check "
                                                      "change with target_class"})
            continue
        if f["whole"] or f["file"] not in u0:
            pieces.append((hunk_owners(ws, base, head, f, None, commit_ids, man_files), f, None))
        else:   # [FINAL5] -U0 hunks split at change boundaries (delimiters first, then blame)
            for own, (i1, i2, ls) in line_pieces(ws, base, head, {**f, "u0": u0[f["file"]]}, commit_ids, man_files, low,
                                                 infos[f["file"]], primary, multi):
                pieces.append((own, f, (i1, i2, ls, seq)))
                seq += 1
        for own, _ff, _op in [p for p in pieces if p[1] is f]:
            o = sorted(own)
            for x in o[1:]:
                uf.union(o[0], x)
            uf.find(o[0])
    groups = defaultdict(list)
    for own, f, op in pieces:
        groups[uf.find(sorted(own)[0])].append((own, f, op))
    units = []
    for root, ps in groups.items():
        cids = sorted({x for own, _f, _op in ps for x in own}, key=_chg_num)
        per_file = defaultdict(list)
        for _own, f, op in ps:
            per_file[f["file"]].append((f, op))
        patch = ""
        for fn in sorted(per_file):
            f0 = per_file[fn][0][0]
            if any(op is None for _f, op in per_file[fn]):
                patch += f0["block"] if f0["block"].endswith("\n") else f0["block"] + "\n"
            else:   # [FINAL5] this unit's ops on the base file -> a normal -U3 patch (applies alone)
                base_b = _enc(git(ws, "show", f"{base}:{fn}"))
                new_b, why = compose(base_b, [op for _f, op in per_file[fn]])
                assert why is None, why   # pieces of one unit come from one diff: disjoint by construction
                patch += unit_patch(fn, base_b, new_b)
        chs = [by_id[c] for c in cids if c in by_id]
        tg = sorted({str(ch.get("target_class") or "none") for ch in chs} - {"none", "None", ""})
        target = tg[0] if len(tg) == 1 and tg[0] in classes else "none"
        u = {"chg_ids": cids, "depends_on": sorted({x for ch in chs for x in ch.get("depends_on", [])}),
             "files": sorted(per_file), "patch": patch, "n_hunks": len(ps),
             "target_class_raw": tg, "target": target,
             "text": " | ".join(str(ch.get("description") or "")[:300] for ch in chs)[:900] or "(not in the manifest)",
             "constraint_level": sorted({str(ch.get("constraint_level") or "") for ch in chs} - {""}),
             "added_lines": len(added_lines(patch))}
        if len(tg) == 1 and tg[0] not in classes:
            u["target_note"] = f"target_class {tg[0]!r} not a class of causal_graph.md -> none"
        elif len(tg) > 1:
            u["target_note"] = f"merged changes target different classes {tg} -> none"
        why = leak_patch(patch, task_ids, task_content)   # [12-11] prose vs code
        if not why:
            with tempfile.TemporaryDirectory() as td:
                copy_plain(harness, Path(td) / "w")
                why = apply_check(Path(td) / "w", patch)
                why = f"does not apply to the current harness: {why}" if why else None
        if why:
            rej.append({"chg_ids": cids, "files": u["files"], "reason": why})
        else:
            units.append(u)
    units.sort(key=lambda u: (u["chg_ids"][0] == "_unlisted", [_chg_num(x) for x in u["chg_ids"]]))
    for u in units[max_units:]:
        rej.append({"chg_ids": u["chg_ids"], "files": u["files"], "reason": f"over max_units {max_units}"})
    units = units[:max_units]
    if units:   # all accepted units together, in order, as UnitWS composes them (disjoint: should always hold)
        with tempfile.TemporaryDirectory() as td:
            w = Path(td) / "w"
            copy_plain(harness, w)
            copy_plain(harness, Path(td) / "pristine")
            comp = Composer(Path(td) / "pristine")
            keep = []
            for u in units:
                why = comp.add(w, u["patch"])
                if why:
                    rej.append({"chg_ids": u["chg_ids"], "files": u["files"], "reason": f"conflicts with earlier units: {why}"})
                else:
                    keep.append(u)
            units = keep
    return {"units": units, "rules": rules, "rejected": rej, "hunks": len(pieces), "files": [f["file"] for f in files]}


# ------------------------------------------------------------------ builder
class UnitWS:
    """The bench's workspace module with ON units applied after its build (see the module docstring)."""

    def __init__(self, W, bench: str):
        self.W, self.bench = W, bench

    def top_tools(self):
        return self.W.top_tools()

    def __getattr__(self, k):
        return getattr(self.W, k)

    def build(self, dst_root: Path, edits: list, spec: dict, rule_stats: dict, meta: dict, max_vetoes: int = 3) -> Path:
        us = sorted((e for e in edits if e.get("kind") == "unit"), key=lambda e: (e["round"], e["eid"]))
        if not us:
            return self.W.build(dst_root, edits, spec, rule_stats, meta, max_vetoes)
        import guard_units as GU
        import benches as B
        rest = [e for e in edits if e.get("kind") != "unit"]
        rest_ids = sorted(e["eid"] for e in rest)
        base = self.W.build(dst_root, rest, spec, rule_stats, {**meta, "on_edits": rest_ids,
                                                               "version": "units-base:" + ",".join(rest_ids)},
                            max_vetoes)
        files = {}
        tmp = Path(dst_root) / f".utmp-{hashlib.sha256(json.dumps([meta, [u['eid'] for u in us]], sort_keys=True, default=str).encode()).hexdigest()[:12]}"
        if tmp.exists():
            shutil.rmtree(tmp)
        copy_plain(base, tmp)
        rule_sha = hashlib.sha256((tmp / "v6_plugin.json").read_bytes()).hexdigest()
        applied, dropped, changed = [], [], set()

        def marker():
            (tmp / "v6_units.json").write_text(json.dumps(
                {"rule_table_sha": rule_sha, "base": base.name, "applied": applied, "dropped": dropped,
                 "files_changed": sorted(changed)}, indent=1,
                sort_keys=True))
        marker()
        owned = GU.owned(self.bench)
        pristine = Path(str(tmp) + ".pristine")   # [FINAL5] units compose on the workspace before any unit
        if pristine.exists():
            shutil.rmtree(pristine)
        shutil.copytree(tmp, pristine, symlinks=True)
        comp = Composer(pristine)
        previous_round = None
        for u in us:
            # Compose siblings on the SAME parent, then snapshot the result for the next generation.
            if previous_round is not None and previous_round != u["round"]:
                shutil.rmtree(pristine)
                copy_plain(tmp, pristine)
                comp = Composer(pristine)
            previous_round = u["round"]
            fs = set(u.get("files") or [])
            why = f"touches plugin-owned files {sorted(fs & owned)}" if fs & owned else None
            if not why:
                snap = Path(str(tmp) + ".snap")
                if snap.exists():
                    shutil.rmtree(snap)
                shutil.copytree(tmp, snap, symlinks=True)
                why = comp.add(tmp, u["patch"])
                if not why:
                    changed_before = set(changed)
                    changed |= fs
                    applied.append(u["eid"])
                    marker()
                    probs = GU.check(tmp, self.bench)
                    if probs:
                        why = f"guard: {probs[:3]}"
                        comp.undo()
                        applied.pop()
                        changed.clear()
                        changed |= changed_before
                if why:
                    shutil.rmtree(tmp)
                    snap.rename(tmp)
                else:
                    shutil.rmtree(snap)
            if why:
                dropped.append({"eid": u["eid"], "reason": why[:400]})
                marker()
        shutil.rmtree(pristine)
        m2 = {**meta, "units_applied": applied, "units_dropped": [d["eid"] for d in dropped]}
        (tmp / "v6_meta.json").write_text(json.dumps(m2, indent=1, sort_keys=True))
        marker()
        files = {str(p.relative_to(tmp)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(tmp.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
        vid = "v" + hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:12]
        dst = Path(dst_root) / vid
        if dst.exists():
            shutil.rmtree(tmp)
        else:
            tmp.rename(dst)
        probs = GU.check(dst, self.bench)
        assert not probs, f"guard_units: {dst}: {probs}"
        if dropped:
            with open(Path(dst_root) / "units_log.jsonl", "a") as fh:
                for d in dropped:
                    fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "ws": dst.name,
                                         "on_edits": meta.get("on_edits"), **d}) + "\n")
        _ = B
        return dst


def dropped_in(ws: Path) -> list:
    p = Path(ws) / "v6_units.json"
    if not p.exists():
        return []
    return [d["eid"] for d in json.loads(p.read_text()).get("dropped") or []]


# ------------------------------------------------------------------ untargeted units: own outcome test
def is_unit_rel(rid) -> bool:
    return isinstance(rid, str) and rid.startswith("U:")


PROSE_EXT = (".md", ".txt", ".rst", ".jinja", ".j2", ".tmpl")
CODE_CONTENT = re.compile(r"txn_|dsp_|\b[0-9a-f]{8,}\b|[\w.+-]+@[\w-]+\.[a-z]{2,}|(?<![\w.])\d{5,}(?![\w.])", re.I)
_STR_OR_COMMENT = re.compile(r"#[^\n]*$|\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'")


def added_by_file(patch: str) -> list:
    """[(path, added line)] from a unified diff."""
    out, cur = [], ""
    for ln in patch.split("\n"):
        if ln.startswith("+++ "):
            cur = ln[4:].strip()
            cur = cur[2:] if cur.startswith("b/") else cur
        elif ln.startswith("+") and not ln.startswith("+++"):
            out.append((cur, ln[1:]))
    return out


def leak_patch(patch: str, task_ids, task_content) -> str | None:
    """leak() for a unit patch: prose files -> full check; code files -> CODE_CONTENT on the line + full check on its
    comments / string literals that contain letters (where task text would sit)."""
    for path, ln in added_by_file(patch or ""):
        if path.lower().endswith(PROSE_EXT) or "systemprompt" in path.lower() or "tool_desc" in path.lower():
            why = leak([ln], task_ids, task_content)
        else:
            why = None
            if CODE_CONTENT.search(ln):
                why = f"code content: {ln.strip()[:120]}"
            else:
                lits = [m.group(0) for m in _STR_OR_COMMENT.finditer(ln) if re.search(r"[A-Za-z]{3,}", m.group(0))]
                why = leak(lits, task_ids, task_content) if lits else leak([], task_ids, task_content)
                if not why:   # task names anywhere in code
                    why = leak([re.sub(r"\d", "", ln)], task_ids, re.compile(r"(?!x)x"))
        if why:
            return f"{path}: {why}"
    return None

