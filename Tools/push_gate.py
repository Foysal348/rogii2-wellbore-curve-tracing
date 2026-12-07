"""PreToolUse hook (Bash / PowerShell): blocks Kaggle pushes and submissions without a filled PUSH_CHECKLIST.md.
- `kaggle kernels push -p <dir>`      -> <dir>/PUSH_CHECKLIST.md must exist, be newer than every .ipynb in <dir>,
                                         and every required field must be filled (not empty / TODO / ?).
- `kaggle competitions submit -f <f>` -> PUSH_CHECKLIST.md in the folder of <f>, same rules.
Exit 2 + stderr = block (reason goes back to Claude). Anything else passes."""
import json, os, re, shlex, sys

REQUIRED = ["experiment", "what changes", "proven source (file:line)", "measured vs guessed",
            "leakage check", "open gaps", "smoke / local test", "expected run time", "success criteria", "user OK"]

def block(msg):
    sys.stderr.write("PUSH GATE: " + msg + "\nFill PUSH_CHECKLIST.md (template: Tools/PUSH_CHECKLIST_TEMPLATE.md) and show it to the user first.\n")
    sys.exit(2)

def check(folder, newer_than):
    p = os.path.join(folder, "PUSH_CHECKLIST.md")
    if not os.path.isfile(p): block(f"no checklist: {p}")
    t = os.path.getmtime(p)
    for f in newer_than:
        if os.path.getmtime(f) > t: block(f"checklist is older than {os.path.basename(f)} (update it after the last change)")
    txt = open(p, encoding="utf-8").read()
    for k in REQUIRED:
        m = re.search(r"^\s*-\s*" + re.escape(k) + r"\s*:(.*)$", txt, re.M | re.I)
        if not m: block(f"field missing: '{k}'")
        v = m.group(1).strip()
        if not v or v.upper() in ("TODO", "?", "-", "TBD"): block(f"field empty: '{k}'")

def arg_after(tokens, flags):
    for i, t in enumerate(tokens):
        if t in flags and i + 1 < len(tokens): return tokens[i + 1]
        for f in flags:
            if t.startswith(f + "="): return t[len(f) + 1:]
    return None

def main():
    data = json.load(sys.stdin)
    cmd = (data.get("tool_input") or {}).get("command", "") or ""
    if "kaggle" not in cmd: return
    cwd = data.get("cwd") or os.getcwd()
    for part in re.split(r"&&|\|\||;|\n", cmd):
        try: tok = shlex.split(part, posix=True)
        except ValueError: tok = part.split()
        s = " ".join(tok)
        if tok and tok[0] in ("cd", "Set-Location", "pushd") and len(tok) > 1:   # follow cd inside the command
            p = tok[1]
            if re.match(r"^/[a-zA-Z]/", p): p = p[1].upper() + ":" + p[2:]     # Git Bash /d/... -> D:/...
            cwd = p if os.path.isabs(p) else os.path.join(cwd, p)
            continue
        if re.search(r"\bkernels\s+push\b", s):
            d = arg_after(tok, ("-p", "--path")) or "."
            d = d if os.path.isabs(d) else os.path.join(cwd, d)
            nbs = [os.path.join(d, f) for f in os.listdir(d)] if os.path.isdir(d) else []
            check(d, [f for f in nbs if f.endswith((".ipynb", ".py", "kernel-metadata.json"))])
        elif re.search(r"\bcompetitions\s+submit\b", s):
            f = arg_after(tok, ("-f", "--file"))
            if not f: block("submit without -f")
            f = f if os.path.isabs(f) else os.path.join(cwd, f)
            check(os.path.dirname(f), [f] if os.path.isfile(f) else [])

if __name__ == "__main__":
    main()
