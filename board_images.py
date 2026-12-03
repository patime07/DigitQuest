# board_images.py puts one handwritten digit image on every cell that needs one.
#
# Game rule: every cell except the start, the exit and the 3 prohibited cells gets
# one random MNIST image (6 x 6 = 36 cells, minus 5 = 31 images). The images stay
# fixed for the whole game. The exact-total and most-copies missions use them;
# in the fewest-steps mission they are still on the board but the robot ignores them.
#
# Images come from the MNIST TEST set, which the classifier never trained on.
# Each image is a 28 x 28 numpy array of integers 0..255 (see digit_data.py).
#
# WHO MAY SEE WHAT:
#   images[cell]      -> the robot may look at this, but only while standing on cell
#   true_labels[cell] -> the hidden answer; only the simulator may read it
#                        (to check whether a "collect" was correct)

import random
import matplotlib.pyplot as plt

from board import GRID_ROWS, GRID_COLS, START, EXIT, generate_board, get_alarm_cells
from digit_data import load_test

# The test set is loaded once and then reused (loading it again every game is slow)
_test_set = None


def get_test_set():
    global _test_set
    if _test_set is None:
        _test_set = load_test()
    return _test_set


def cells_that_get_images(prohibited_cells):
    # Every cell that is not the start, the exit, or prohibited
    cells = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            cell = (row, col)
            if cell != START and cell != EXIT and cell not in prohibited_cells:
                cells.append(cell)
    return cells  # 31 cells on every valid board


def generate_board_images(prohibited_cells, seed=None):
    # Pick a different random test image for each cell
    # Returns two dictionaries: images[cell] and true_labels[cell]
    rng = random.Random(seed)  # same seed gives the same images on the same cells
    test_images, test_labels = get_test_set()

    cells = cells_that_get_images(prohibited_cells)
    # rng.sample picks distinct positions, so no image appears twice on one board
    picked = rng.sample(range(len(test_images)), len(cells))

    images = {}
    true_labels = {}
    for cell, index in zip(cells, picked):
        images[cell] = test_images[index]
        true_labels[cell] = int(test_labels[index])
    return images, true_labels


def count_copies(true_labels, digit):
    # How many cells hold the given digit (the best possible score for most-copies)
    # Simulator/evaluation only: it reads the hidden labels
    return sum(1 for label in true_labels.values() if label == digit)


def show_board_with_images(prohibited_cells, images, title="", save_path=None):
    # Draw the board with each cell's digit image, plus prohibited and alarm cells
    alarm_cells = get_alarm_cells(prohibited_cells)
    fig, axes = plt.subplots(GRID_ROWS, GRID_COLS, figsize=(7, 7.4))

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            ax = axes[row][col]
            cell = (row, col)
            ax.set_xticks([])
            ax.set_yticks([])

            if cell in images:
                ax.imshow(images[cell], cmap="gray")
            elif cell == START:
                ax.text(0.5, 0.5, "START", ha="center", va="center", transform=ax.transAxes)
            elif cell == EXIT:
                ax.text(0.5, 0.5, "EXIT", ha="center", va="center", transform=ax.transAxes)
            elif cell in prohibited_cells:
                ax.set_facecolor("salmon")
                ax.text(0.5, 0.5, "X", ha="center", va="center", fontsize=20, transform=ax.transAxes)

            # A gold frame marks alarm cells
            if cell in alarm_cells:
                for spine in ax.spines.values():
                    spine.set_edgecolor("gold")
                    spine.set_linewidth(4)

    fig.suptitle(title)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
        print("Saved", save_path)
    plt.show()


# Runs only when we type the command python board_images.py
if __name__ == "__main__":
    import os
    os.makedirs("figures", exist_ok=True)

    seed = 7
    prohibited_cells, alarm_cells = generate_board(seed)
    images, true_labels = generate_board_images(prohibited_cells, seed)

    print("Prohibited cells:", sorted(prohibited_cells))
    print("Images placed:", len(images))
    print("Hidden labels by row (simulator only):")
    for row in range(GRID_ROWS):
        print("  ", [true_labels.get((row, col), "-") for col in range(GRID_COLS)])
    print("Copies of 1 on this board:", count_copies(true_labels, 1))

    show_board_with_images(prohibited_cells, images,
                           title=f"Board {seed} with its digit images (gold frame = alarm)",
                           save_path="figures/board_with_digits.png")
