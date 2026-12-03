# choose_threshold.py picks the confidence threshold for the collect-or-skip rule.
# Run it after training:  python choose_threshold.py
#
# Why a threshold?  Collecting a WRONG digit ends the run in failure,
# but skipping a digit costs nothing. So the robot only collects when the
# network is confident enough, and skips everything else.
#
# How we choose it (on the DEV set only, never on the test images):
#   for every candidate threshold t, look at the dev images with confidence >= t
#     coverage = what fraction of dev images we would collect
#     error    = what fraction of those collected images would be WRONG
#   pick the LOWEST t whose error is at most MAX_ERROR.
#   (Lowest, because a lower threshold lets the robot collect more digits.)

import json
import os
import numpy as np
import matplotlib.pyplot as plt

from digit_data import load_train_and_dev, images_to_tensor
from digit_model import load_trained_model, predict_with_confidence

MAX_ERROR = 0.002                      # at most 0.2% of collected digits may be wrong
THRESHOLD_PATH = "models/threshold.json"
FIGURE_PATH = "figures/threshold_dev.png"
CANDIDATES = np.round(np.arange(0.50, 1.0, 0.001), 3)  # 0.500, 0.501, ... 0.999


def coverage_and_error(correct, confidences, threshold):
    # correct[i] is True when dev image i was predicted right
    collected = confidences >= threshold
    coverage = collected.mean()
    if collected.sum() == 0:
        return coverage, 0.0
    error = 1 - correct[collected].mean()
    return coverage, error


def choose_threshold():
    _, (dev_images, dev_labels) = load_train_and_dev()
    model = load_trained_model()
    predictions, confidences = predict_with_confidence(model, images_to_tensor(dev_images))
    correct = predictions == dev_labels
    print(f"Dev accuracy with no threshold: {correct.mean():.4f}")

    coverages = []
    errors = []
    for threshold in CANDIDATES:
        coverage, error = coverage_and_error(correct, confidences, threshold)
        coverages.append(coverage)
        errors.append(error)

    # The first (lowest) candidate that meets the error limit
    chosen = None
    for threshold, coverage, error in zip(CANDIDATES, coverages, errors):
        if error <= MAX_ERROR:
            chosen = (float(threshold), float(coverage), float(error))
            break
    if chosen is None:
        raise RuntimeError("No threshold reaches the error limit; train longer or raise MAX_ERROR")

    threshold, coverage, error = chosen
    print(f"Chosen threshold: {threshold}")
    print(f"  dev coverage: {coverage:.1%} of digits would be collected")
    print(f"  dev error among collected: {error:.2%}")

    os.makedirs("models", exist_ok=True)
    with open(THRESHOLD_PATH, "w") as file:
        json.dump({"threshold": threshold, "max_error": MAX_ERROR,
                   "dev_coverage": coverage, "dev_error": error}, file, indent=2)
    print("Saved to", THRESHOLD_PATH)

    plot_tradeoff(coverages, errors, threshold)


def plot_tradeoff(coverages, errors, chosen_threshold):
    # Left: how many digits we collect. Right: how many of those are wrong.
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

    left.plot(CANDIDATES, np.array(coverages) * 100)
    left.set_xlabel("confidence threshold")
    left.set_ylabel("dev digits collected (%)")
    left.set_title("Higher threshold -> fewer digits collected")

    right.plot(CANDIDATES, np.array(errors) * 100)
    right.axhline(MAX_ERROR * 100, color="gray", linestyle="--", label=f"limit {MAX_ERROR:.1%}")
    right.set_xlabel("confidence threshold")
    right.set_ylabel("wrong among collected (%)")
    right.set_title("Higher threshold -> fewer mistakes")
    right.legend()

    for ax in (left, right):
        ax.axvline(chosen_threshold, color="red", linestyle=":")

    plt.tight_layout()
    os.makedirs(os.path.dirname(FIGURE_PATH), exist_ok=True)
    plt.savefig(FIGURE_PATH, dpi=150)
    print("Saved plot to", FIGURE_PATH)


# Runs only when we type the command python choose_threshold.py
if __name__ == "__main__":
    choose_threshold()
