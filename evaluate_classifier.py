# evaluate_classifier.py gives the FINAL score on the 10,000 test images.
# Run it once, after the threshold is chosen:  python evaluate_classifier.py
#
# It reports:
#   1. accuracy on all test images (no threshold)
#   2. with the threshold: how many digits are collected and how many of those are wrong
#   3. accuracy for each digit 0..9
# and saves two figures for the slides:
#   figures/confusion_matrix.png        which digits get mistaken for which
#   figures/low_confidence_examples.png the test images the robot would skip

import json
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from digit_data import load_test, images_to_tensor
from digit_model import load_trained_model, predict_with_confidence
from choose_threshold import THRESHOLD_PATH

RESULTS_PATH = "results/classifier_test_results.json"


def evaluate():
    test_images, test_labels = load_test()
    model = load_trained_model()
    with open(THRESHOLD_PATH) as file:
        threshold = json.load(file)["threshold"]

    predictions, confidences = predict_with_confidence(model, images_to_tensor(test_images))
    correct = predictions == test_labels
    collected = confidences >= threshold

    results = {
        "test_images": int(len(test_labels)),
        "accuracy_all": float(correct.mean()),
        "threshold": threshold,
        "coverage_at_threshold": float(collected.mean()),
        "error_among_collected": float(1 - correct[collected].mean()),
        "wrong_but_collected": int((collected & ~correct).sum()),
        "accuracy_per_digit": {},
    }
    for digit in range(10):
        is_digit = test_labels == digit
        results["accuracy_per_digit"][digit] = float(correct[is_digit].mean())

    print(f"Test accuracy (all images):       {results['accuracy_all']:.4f}")
    print(f"Threshold {threshold}: collects {results['coverage_at_threshold']:.1%} of test digits")
    print(f"  wrong among collected:          {results['error_among_collected']:.2%} "
          f"({results['wrong_but_collected']} images)")
    print("Accuracy per digit:")
    for digit, value in results["accuracy_per_digit"].items():
        print(f"  {digit}: {value:.4f}")

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    with open(RESULTS_PATH, "w") as file:
        json.dump(results, file, indent=2)
    print("Saved numbers to", RESULTS_PATH)

    os.makedirs("figures", exist_ok=True)
    plot_confusion_matrix(test_labels, predictions)
    plot_low_confidence(test_images, test_labels, predictions, confidences)


def plot_confusion_matrix(labels, predictions):
    # Row = true digit, column = predicted digit; off-diagonal cells are mistakes
    matrix = confusion_matrix(labels, predictions)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=range(10)).plot(ax=ax, colorbar=False)
    ax.set_title("Test set: true digit vs predicted digit")
    plt.tight_layout()
    plt.savefig("figures/confusion_matrix.png", dpi=150)
    print("Saved figures/confusion_matrix.png")


def plot_low_confidence(images, labels, predictions, confidences, count=12):
    # Show the least confident test images: these are the ones the robot skips
    least_confident = np.argsort(confidences)[:count]
    fig, axes = plt.subplots(2, count // 2, figsize=(12, 4.5))
    for ax, i in zip(axes.flat, least_confident):
        ax.imshow(images[i], cmap="gray")
        ax.set_title(f"true {labels[i]}, said {predictions[i]}\nconf {confidences[i]:.2f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Least confident test images (the robot would skip these)")
    plt.tight_layout()
    plt.savefig("figures/low_confidence_examples.png", dpi=150)
    print("Saved figures/low_confidence_examples.png")


# Runs only when we type the command python evaluate_classifier.py
if __name__ == "__main__":
    evaluate()
