#!/usr/bin/env python3
"""Prefix every output line (split on \n and tqdm's \r) with wall-clock time and seconds since start."""
import sys, time, re
t0 = time.time()
buf = b""
out = sys.stdout
while True:
    chunk = sys.stdin.buffer.read1(65536)
    if not chunk:
        break
    buf += chunk
    parts = re.split(rb"[\r\n]", buf)
    buf = parts.pop()
    for p in parts:
        if p.strip():
            now = time.time()
            out.write(f"[{time.strftime('%H:%M:%S', time.localtime(now))} +{now - t0:8.1f}s] {p.decode('utf-8', 'replace')}\n")
    out.flush()
if buf.strip():
    out.write(f"[end] {buf.decode('utf-8', 'replace')}\n")
