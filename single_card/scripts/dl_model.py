#!/usr/bin/env python3
"""Download a model from the AtomGit mirror on a GitCode Notebook."""
import sys
from atomgit_hub import snapshot_download

repo = sys.argv[1]
dest = sys.argv[2]
print(snapshot_download(repo, local_dir=dest), flush=True)