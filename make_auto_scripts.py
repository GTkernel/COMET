"""Creates window_search_auto.py and seed_repeats_auto.py: copies of your two scripts that read a few
settings from environment variables (training fraction, folders, configs). Your originals are not touched."""
from pathlib import Path


def patch(src, dst, edits):
    s = Path(src).read_text()
    for old, new in edits:
        assert s.count(old) == 1, f"{src}: expected exactly one copy of: {old}"
        s = s.replace(old, new)
    Path(dst).write_text(s)
    print("wrote", dst)


FRAC = 'train_test_split=float(os.environ.get("TUNE_TRAIN_FRAC", "0.2"))'
patch("window_search.py", "window_search_auto.py", [
    ("import csv, glob, json, re, subprocess, sys, time", "import csv, glob, json, os, re, subprocess, sys, time"),
    ("train_test_split=0.2", FRAC),
    ('ROOT = Path("experiments/window_search")', 'ROOT = Path(os.environ.get("TUNE_WS_ROOT", "experiments/window_search"))'),
])
patch("seed_repeats.py", "seed_repeats_auto.py", [
    ("import glob, json, re, statistics as st, subprocess, sys, time", "import glob, json, os, re, statistics as st, subprocess, sys, time"),
    ("CONFIGS = [(120, 10), (90, 10)]", 'CONFIGS = [tuple(c) for c in json.loads(os.environ.get("TUNE_CONFIGS", "[[120, 10], [90, 10]]"))]'),
    ("NEW_RUNS = 2", 'NEW_RUNS = int(os.environ.get("TUNE_NEW_RUNS", "2"))'),
    ('PCT = "99.9"', 'PCT = os.environ.get("TUNE_PCT", "99.9")\nORIG_ROOT = os.environ.get("TUNE_ORIG_ROOT", "experiments/window_search")'),
    ("train_test_split=0.2", FRAC),
    ('ROOT = Path("experiments/seed_repeats")', 'ROOT = Path(os.environ.get("TUNE_CONFIRM_ROOT", "experiments/seed_repeats"))'),
    ("experiments/window_search/eval/w{w}_s{s}_p{PCT}", "{ORIG_ROOT}/eval/w{w}_s{s}_p{PCT}"),
])
