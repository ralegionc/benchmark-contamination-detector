#!/usr/bin/env bash
# Full pipeline, in order. Steps 1 and 1b must run in their own process:
# `datasets` pulls in pyarrow, which segfaults alongside torch on Windows.
set -e
python scripts/01_prepare_data.py
python scripts/01b_fetch_background.py
python scripts/02_contaminate.py                 # ~6 min per injected repetition on CPU
python scripts/03b_accuracy_sweep.py             # pick the accuracy-matched checkpoint
python scripts/03_score_model.py pythia-160m      EleutherAI/pythia-160m       --limit 150
python scripts/03_score_model.py SmolLM2-360M     HuggingFaceTB/SmolLM2-360M   --limit 150
python scripts/03_score_model.py contam-x4        models/pythia-160m-contam-x4 --limit 150
# dose-response arms (optional; ~15 min each)
python scripts/03_score_model.py contam-x2        models/pythia-160m-contam-x2 --limit 150
python scripts/03_score_model.py contam-x8        models/pythia-160m-contam-x8 --limit 150
python scripts/04_ngram_overlap.py               # network-bound; responses are cached
python scripts/06_examples.py                    # qualitative reconstruction samples
python scripts/05_kill_test.py
