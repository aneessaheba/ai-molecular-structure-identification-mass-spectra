import importlib.util
import time
from pathlib import Path

from src.evaluation.validate import evaluate


module_path = Path(
    "members/Praveen-sud/dreams_e402.py"
)

spec = importlib.util.spec_from_file_location(
    "dreams_e402",
    str(module_path),
)

if spec is None or spec.loader is None:
    raise RuntimeError(
        f"Could not load {module_path.resolve()}"
    )

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

DreamsFingerprintScorer = (
    module.DreamsFingerprintScorer
)


def main():

    print("=" * 70)
    print("E402 - DreaMS FINGERPRINT RETRIEVAL")
    print("=" * 70)

    scorer = DreamsFingerprintScorer(
        batch_size=16,
    )

    print(
        "\nRunning full 250-molecule validation..."
    )

    t0 = time.time()

    result = evaluate(
        scorer
    )

    elapsed = time.time() - t0

    print("\n" + "=" * 70)
    print("E402 FULL RESULTS")
    print("=" * 70)

    print(f"MRR@25 : {result['mrr']:.4f}")
    print(f"Top-1  : {result['top1']:.3f}")
    print(f"Top-10 : {result['top10']:.3f}")
    print(f"Top-25 : {result['top25']:.3f}")
    print(f"Runtime: {elapsed:.1f} seconds")

    output = (
        "members/Praveen-sud/"
        "e402_full_results.csv"
    )

    result["per_molecule"].to_csv(
        output,
        index=False,
    )

    print("\nSaved:", output)

    print("\nComparison:")
    print("Mass-only          : 0.8237")
    print("Library cosine     : 0.8970")
    print("E401 DreaMS cosine : 0.8635")
    print(
        f"E402 fingerprint   : "
        f"{result['mrr']:.4f}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()