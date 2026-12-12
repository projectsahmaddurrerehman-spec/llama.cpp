#!/usr/bin/env python3
"""Checks --mem-budget-mb against a normal run of the same model.

usage: mem-budget-test.py <directory with llama-completion> <model.gguf>

The budgets are chosen for Llama-3.2-3B-Instruct Q4_K_M (1.9 GB, 28 layers).
"""
import os, signal, subprocess, sys, tempfile, time

LOG = os.path.join(tempfile.gettempdir(), "mem-budget-test.log")

def run(args, timeout=1500):
    env = dict(os.environ)
    env.pop("LLAMA_MEM_BUDGET_MB", None)
    env["LLAMA_MEM_STATS_FILE"] = LOG
    if os.path.exists(LOG):
        os.remove(LOG)
    t0 = time.time()
    rss = None
    with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
        p = subprocess.Popen(args, stdout=fo, stderr=fe, env=env)
        if hasattr(os, "wait4"):
            while True:
                pid, status, ru = os.wait4(p.pid, os.WNOHANG)
                if pid:
                    break
                if time.time() - t0 > timeout:
                    os.kill(p.pid, signal.SIGKILL)
                    pid, status, ru = os.wait4(p.pid, 0)
                    break
                time.sleep(0.2)
            p.returncode = os.waitstatus_to_exitcode(status)
            rss = ru.ru_maxrss / (1048576.0 if sys.platform == "darwin" else 1024.0)
        else:
            p.wait(timeout)
        fo.seek(0)
        fe.seek(0)
        out, err = fo.read().decode("utf-8", "replace"), fe.read().decode("utf-8", "replace")
    log = open(LOG, encoding="utf-8", errors="replace").read() if os.path.exists(LOG) else ""
    return {"code": p.returncode, "out": out, "err": err, "rss": rss, "secs": time.time() - t0, "log": log}

def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    exe = os.path.join(sys.argv[1], "llama-completion" + (".exe" if os.name == "nt" else ""))
    threads = max(1, min(4, (os.cpu_count() or 2) - 1))
    base = [exe, "-m", sys.argv[2], "-t", str(threads), "-c", "512", "-n", "16", "--temp", "0", "--seed", "1",
            "-no-cnv", "-ngl", "0", "-p", "The capital of France is"]
    failed = []

    def check(name, ok, detail=""):
        print("  %-4s %s %s" % ("ok" if ok else "FAIL", name, detail), flush=True)
        if not ok:
            failed.append(name)

    def test(title, opts):
        print("\n== %s ==" % title, flush=True)
        r = run(base + opts)
        print("  exit code %d, %.0f s%s" % (r["code"], r["secs"], "" if r["rss"] is None else ", peak RSS %.0f MiB" % r["rss"]))
        for line in r["log"].splitlines():
            print("  | " + line)
        return r

    ref = test("reference: normal run with --no-repack", ["--no-repack"])
    check("reference run works", ref["code"] == 0 and ref["out"].strip() != "", repr(ref["out"][:80]))
    if failed:
        print(ref["err"][-2000:])
        return 1

    t1 = test("budget 950 MiB, -ub 64: most layers are streamed", ["--mem-budget-mb", "950", "-ub", "64"])
    check("950: text identical to the reference", t1["out"] == ref["out"])
    check("950: layers are streamed", "streaming layers" in t1["log"])
    check("950: no resyncs", " 0 resyncs" in t1["log"])
    if t1["rss"] is not None:
        if sys.platform == "darwin":
            print("  note peak RSS %.0f MiB (reported only on macOS)" % t1["rss"])
        else:
            check("950: peak RSS within the budget", t1["rss"] <= 950, "%.0f MiB" % t1["rss"])

    t2 = test("budget 3000 MiB: everything fits", ["--mem-budget-mb", "3000"])
    check("3000: text identical to the reference", t2["out"] == ref["out"])
    check("3000: all layers resident", "stay resident" in t2["log"])

    t3 = test("budget 300 MiB: must be refused", ["--mem-budget-mb", "300"])
    check("300: refused", t3["code"] != 0 and "too small" in t3["log"])

    print("\n%s" % ("ALL TESTS PASSED" if not failed else "FAILED: " + ", ".join(failed)))
    if failed:
        for r in (t1, t2, t3):
            print(r["err"][-1500:])
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
