"""Runs one build step. If its result comes out the same as before, the result keeps its old date, so nothing after it is built again.
keep_date.py RESULT 'shell command'      the result before this run stays in work/previous/"""

import sys, os, shutil, subprocess, filecmp

out, cmd = sys.argv[1:3]
old = os.path.join('work/previous', out.replace('/', '_'))
had = os.path.exists(out)
os.makedirs('work/previous', exist_ok=True)
if had:
    shutil.copy2(out, old)
code = subprocess.call(cmd, shell=True)
if had and not code and os.path.exists(out) and filecmp.cmp(out, old, shallow=False):
    t = os.stat(old)
    os.utime(out, ns=(t.st_atime_ns, t.st_mtime_ns))
sys.exit(code)
