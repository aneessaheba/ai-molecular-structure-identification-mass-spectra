import importlib.util
import time
from pathlib import Path

from src.evaluation.validate import evaluate


# ---------------------------------------------------------
# Load E401 scorer
# ---------------------------------------------------------
module_path = Path("members/Praveen-sud/dreams_e401.py")

if not module_path.exists():
    raise FileNotFoundError(
        f"E401 scorer not found: {module_path.resolve()}"
    )

spec = importlib.util.spec_from_file_location(
    "dreams_e401",
    str(module_path),
)

if spec is None or spec.loader is None:
    raise RuntimeError(
        f"Could not create module loader for {module_path.resolve()}"
    )

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

DreamsScorer = module.DreamsScorer


def main():

    print("=" * 70)
    print("E401 - FULL DreaMS EMBEDDING SIMILARITY SEARCH")
    print("=" * 70)

    scorer = DreamsScorer(
        batch_size=16,
        max_ref_per_struct=50,
    )

    print("\nRunning FULL 250-molecule validation...")
    print("Persistent reference cache will be reused.\n")

    start = time.time()

    # No limit = complete shared validation set
    result = evaluate(
        scorer
    )

    elapsed = time.time() - start

    print("\n" + "=" * 70)
    print("E401 FULL 250-MOLECULE RESULTS")
    print("=" * 70)

    print(f"MRR@25 : {result['mrr']:.4f}")
    print(f"Top-1  : {result['top1']:.3f}")
    print(f"Top-10 : {result['top10']:.3f}")
    print(f"Top-25 : {result['top25']:.3f}")
    print(f"Runtime: {elapsed:.1f} seconds")

    output_path = (
        "members/Praveen-sud/e401_full_results.csv"
    )

    result["per_molecule"].to_csv(
        output_path,
        index=False,
    )

    print(f"\nSaved: {output_path}")

    print("\nBaseline comparison:")
    print("Mass-only MRR@25      : 0.8237")
    print("Library cosine MRR@25 : 0.8970")
    print(
        f"DreaMS E401 MRR@25    : "
        f"{result['mrr']:.4f}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()