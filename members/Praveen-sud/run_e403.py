"""
E403 - Blend classical library cosine with DreaMS similarity.

For each validation molecule:
    1. Obtain the standard mass-matched candidate table.
    2. Compute DreaMS candidate scores using the cached E401 embeddings.
    3. Take the existing classical library cosine score.
    4. Min-max normalize both score vectors within the candidate set.
    5. Sweep alpha:

       blended = (1 - alpha) * baseline + alpha * dreams

    6. Evaluate MRR@25 / Top-k on the shared 250-molecule validation set.
"""

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.validate import load_validation


# =========================================================
# LOAD EXISTING E401 SCORER
# =========================================================

module_path = Path(
    "members/Praveen-sud/dreams_e401.py"
)

spec = importlib.util.spec_from_file_location(
    "dreams_e401",
    str(module_path),
)

if spec is None or spec.loader is None:
    raise RuntimeError(
        f"Could not load {module_path.resolve()}"
    )

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

DreamsScorer = module.DreamsScorer


# =========================================================
# CONFIG
# =========================================================

K = 25

ALPHAS = np.round(
    np.arange(0.0, 1.01, 0.1),
    2,
)

OUT_DIR = Path(
    "members/Praveen-sud"
)

SCORES_PATH = (
    OUT_DIR / "e403_candidate_scores.csv"
)

SWEEP_PATH = (
    OUT_DIR / "e403_alpha_sweep.csv"
)

BEST_PATH = (
    OUT_DIR / "e403_best_results.csv"
)


# =========================================================
# HELPERS
# =========================================================

def minmax(x):

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    if len(x) == 0:
        return x

    lo = np.min(x)
    hi = np.max(x)

    if hi - lo <= 1e-12:
        return np.zeros_like(x)

    return (
        (x - lo)
        / (hi - lo)
    )


def metrics_from_ranks(df):

    return {
        "mrr": df["rr"].mean(),

        "top1":
            (df["rank"] == 1).mean(),

        "top10":
            (df["rank"] <= 10).mean(),

        "top25":
            df["rank"].notna().mean(),
    }


# =========================================================
# INITIALIZE
# =========================================================

print("=" * 72)
print("E403 - LIBRARY COSINE + DreaMS BLEND")
print("=" * 72)

scorer = DreamsScorer(
    batch_size=16,
    max_ref_per_struct=50,
)

print("\nLoading shared validation set...")

queries, candidate_tables = (
    load_validation()
)

print(
    "Validation molecules:",
    len(queries),
)

print(
    "Reference embeddings already cached:",
    f"{len(scorer.ref_cache):,}",
)


# =========================================================
# COMPUTE / CACHE CANDIDATE-LEVEL SCORES
# =========================================================

if SCORES_PATH.exists():

    print(
        "\nLoading existing E403 candidate-score cache:"
    )

    print(SCORES_PATH)

    all_scores = pd.read_csv(
        SCORES_PATH
    )

else:

    print(
        "\nComputing candidate-level scores..."
    )

    t0 = time.time()

    score_rows = []

    total_molecules = len(queries)

    for mol_idx, (mol, spectra) in enumerate(
        queries.items(),
        start=1,
    ):

        cands = (
            candidate_tables[mol]
            .copy()
            .reset_index(drop=True)
        )

        if len(cands) == 0:
            continue

        dreams_scores = scorer.score(
            spectra,
            cands,
        )

        baseline_scores = (
            cands["cosine"]
            .to_numpy(dtype=np.float64)
        )

        baseline_norm = minmax(
            baseline_scores
        )

        dreams_norm = minmax(
            dreams_scores
        )

        for i, row in enumerate(
            cands.itertuples(index=False)
        ):

            score_rows.append(
                {
                    "molecule":
                        mol,

                    "inchikey14":
                        row.inchikey14,

                    "struct_idx":
                        int(row.struct_idx),

                    "n_spectra":
                        int(row.n_spectra),

                    "baseline_score":
                        float(
                            baseline_scores[i]
                        ),

                    "dreams_score":
                        float(
                            dreams_scores[i]
                        ),

                    "baseline_norm":
                        float(
                            baseline_norm[i]
                        ),

                    "dreams_norm":
                        float(
                            dreams_norm[i]
                        ),
                }
            )

        if (
            mol_idx == 1
            or mol_idx % 10 == 0
            or mol_idx == total_molecules
        ):

            elapsed = (
                time.time() - t0
            )

            print(
                f"Processed "
                f"{mol_idx}/{total_molecules} "
                f"molecules | "
                f"{elapsed:.1f}s"
            )

            # Save progress so an interruption does
            # not destroy completed score work.
            pd.DataFrame(
                score_rows
            ).to_csv(
                SCORES_PATH,
                index=False,
            )


    all_scores = pd.DataFrame(
        score_rows
    )

    all_scores.to_csv(
        SCORES_PATH,
        index=False,
    )

    print(
        "\nCandidate score cache saved:"
    )

    print(SCORES_PATH)


# =========================================================
# ALPHA SWEEP
# =========================================================

print("\n" + "=" * 72)
print("ALPHA SWEEP")
print("=" * 72)

sweep_rows = []

best_alpha = None
best_mrr = -1
best_per_molecule = None


for alpha in ALPHAS:

    molecule_rows = []

    for mol, group in all_scores.groupby(
        "molecule",
        sort=False,
    ):

        group = group.copy()

        group["blend_score"] = (
            (1.0 - alpha)
            * group["baseline_norm"]
            +
            alpha
            * group["dreams_norm"]
        )

        # Match shared evaluator tie-breaking:
        # higher score, then more library spectra.
        group = group.sort_values(
            [
                "blend_score",
                "n_spectra",
            ],
            ascending=[
                False,
                False,
            ],
            kind="stable",
        )

        top_keys = list(
            group["inchikey14"]
            .head(K)
        )

        if mol in top_keys:

            rank = (
                top_keys.index(mol)
                + 1
            )

            rr = 1.0 / rank

        else:

            rank = np.nan
            rr = 0.0


        molecule_rows.append(
            {
                "molecule":
                    mol,

                "rank":
                    rank,

                "n_candidates":
                    len(group),

                "rr":
                    rr,
            }
        )


    per_molecule = pd.DataFrame(
        molecule_rows
    )

    metrics = metrics_from_ranks(
        per_molecule
    )

    sweep_rows.append(
        {
            "alpha":
                alpha,

            "baseline_weight":
                1.0 - alpha,

            "dreams_weight":
                alpha,

            "mrr":
                metrics["mrr"],

            "top1":
                metrics["top1"],

            "top10":
                metrics["top10"],

            "top25":
                metrics["top25"],
        }
    )


    print(
        f"alpha={alpha:.1f} | "
        f"MRR@25={metrics['mrr']:.4f} | "
        f"top1={metrics['top1']:.3f} | "
        f"top10={metrics['top10']:.3f} | "
        f"top25={metrics['top25']:.3f}"
    )


    if metrics["mrr"] > best_mrr:

        best_mrr = metrics["mrr"]
        best_alpha = alpha
        best_per_molecule = (
            per_molecule.copy()
        )


# =========================================================
# SAVE RESULTS
# =========================================================

sweep_df = pd.DataFrame(
    sweep_rows
)

sweep_df.to_csv(
    SWEEP_PATH,
    index=False,
)

best_per_molecule.to_csv(
    BEST_PATH,
    index=False,
)


best_row = (
    sweep_df[
        sweep_df["alpha"]
        == best_alpha
    ]
    .iloc[0]
)


print("\n" + "=" * 72)
print("E403 BEST BLEND")
print("=" * 72)

print(
    f"Best alpha         : "
    f"{best_alpha:.1f}"
)

print(
    f"Baseline weight    : "
    f"{1.0 - best_alpha:.1f}"
)

print(
    f"DreaMS weight      : "
    f"{best_alpha:.1f}"
)

print(
    f"MRR@25             : "
    f"{best_row['mrr']:.4f}"
)

print(
    f"Top-1              : "
    f"{best_row['top1']:.3f}"
)

print(
    f"Top-10             : "
    f"{best_row['top10']:.3f}"
)

print(
    f"Top-25             : "
    f"{best_row['top25']:.3f}"
)


print("\nReference results:")
print("Mass-only          : 0.8237")
print("Library cosine     : 0.8970")
print("E401 DreaMS        : 0.8635")
print("E402 fingerprint   : 0.4981")

print("\nSaved:")
print(" ", SCORES_PATH)
print(" ", SWEEP_PATH)
print(" ", BEST_PATH)

print("=" * 72)