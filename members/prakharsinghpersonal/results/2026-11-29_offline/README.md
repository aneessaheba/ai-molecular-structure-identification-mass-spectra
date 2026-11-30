# Completed offline inference tests — November 29, 2026

Both private Kaggle Save & Run All tests succeeded with **Accelerator None (CPU)** and **Internet OFF**.
They used competition ID 143318 and saved training output version ID 375587103 (training Version 2).
RDKit 2026.3.3 installed from the attached offline wheels on Python 3.13.18; PyTorch was 2.11.0+cpu.

| Model | Saved version | Runtime | CSV rows | Result |
|---|---|---|---|---|
| [E301](https://www.kaggle.com/code/prakharsinghsjsu/casmi-prakhar-e301-offline-inference-verified?scriptVersionId=376035989) | 1 | 648.2 s | 400 | Successful |
| [E302](https://www.kaggle.com/code/prakharsinghsjsu/casmi-prakhar-e302-offline-inference-verified?scriptVersionId=376035921) | 2 | 669.5 s | 400 | Successful |

Each notebook recomputed predictions from the mounted test data and passed the expected ID-set,
unique-ID, column, missing-value and 1–25 nonempty-guess assertions. The source builds its reference
from the mounted training data and supports hidden-test replacement.

The user uploaded E301 under notebook00f8a5e6d6 and E302 under the previously named E301 notebook.
Titles were corrected to match their actual MODEL_CHOICE values; use the version-specific links above.
E302's Version 1 contains the earlier E301 test, so use **Version 2** for E302.

Kaggle's Output tab contains submission.csv (approximately 382 kB) for each completed version.
Browser download attempts did not produce local CSV or executed-notebook copies. The local upload
notebooks remain one directory above this report; these are source notebooks, not downloaded executed copies.

At the initial offline-test checkpoint, no competition prediction had been submitted. The user later
confirmed two allocated Team B slots on November 29, and both versions were submitted. Hidden-test
reruns succeeded: E301 **0.130 public**, E302 **0.125 public**. See [official results](../2026-11-29_submission/README.md).
The original verification JSON records the earlier test-only phase.
Shared validation remains E301 0.648278 / E302 0.610927 versus library 0.891360.

Evidence: E301_logs.txt, E302_logs.txt, E301_success.jpg, E302_success.jpg, verification.json.
