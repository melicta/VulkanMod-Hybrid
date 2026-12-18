#!/usr/bin/env python3
import os
import sys

FFX_SC = sys.argv[1]
raw_args = sys.argv[2:]

collapsed = []
i = 0
while i < len(raw_args):
    arg = raw_args[i]
    if arg.startswith("-D") and "=" in arg and "{" not in arg:
        key = arg.split("=", 1)[0]
        vals = [arg.split("=", 1)[1]]
        j = i + 1
        while j < len(raw_args) and raw_args[j].startswith(key + "="):
            vals.append(raw_args[j].split("=", 1)[1])
            j += 1
        if len(vals) > 1:
            collapsed.append(f"{key}={{{','.join(vals)}}}")
            i = j
            continue
    collapsed.append(arg)
    i += 1

os.execv(FFX_SC, [FFX_SC] + collapsed)
