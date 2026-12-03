# plot_board.py draws a board: prohibited cells, alarms and the shortest safe route

import random
import textwrap
import matplotlib.pyplot as plt
from board import GRID_ROWS, GRID_COLS, START, EXIT, get_alarm_cells, find_alarm_free_path, sample_grid, check_grid_is_valid
from board import generate_board_with_images, count_copies

# Draw one board on a matplotlib axes (ax)
def draw_board(ax, prohibited_cells, title):
    alarm_cells = get_alarm_cells(prohibited_cells)

    # Color and label cells by type
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            if (row, col) == START:
                color, label = "lightgreen", "START"
            elif (row, col) == EXIT:
                color, label = "lightblue", "EXIT"
            elif (row, col) in prohibited_cells:
                color, label = "salmon", "PROHIBITED"
            elif (row, col) in alarm_cells:
                color, label = "gold", "ALARM"
            else:
                color, label = "white", ""

            # 1x1 square: x is the column, y is the row
            ax.add_patch(plt.Rectangle((col, row), 1, 1, facecolor=color, edgecolor="black"))
            ax.text(col + 0.5, row + 0.5, str((row, col)) + "\n" + label, ha="center", va="center", fontsize=8)

    # Draw the shortest alarm-free route (if any) as a line through the cell centers
    route = find_alarm_free_path(prohibited_cells, alarm_cells)
    if route is not None:
        ax.plot([cell[1] + 0.5 for cell in route], [cell[0] + 0.5 for cell in route], color="green", linewidth=3, alpha=0.5)

    ax.set_xlim(0, GRID_COLS)
    ax.set_ylim(GRID_ROWS, 0)  # row 0 at the top, so (0, 0) is the top-left corner
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)

# we sample random grids until we find one accepted and one rejected then plot them
# title = the reason returned by check_grid_is_valid
def show_accepted_and_rejected(seed=None):
    
    rng = random.Random(seed)  # same seed gives the same two boards
    accepted = None  # will hold the tuple (prohibited_cells, reason)
    rejected = None

    while accepted is None or rejected is None:
        prohibited_cells = sample_grid(rng)
        is_valid, reason = check_grid_is_valid(prohibited_cells)
        if is_valid and accepted is None:
            accepted = (prohibited_cells, reason)
        elif not is_valid and rejected is None:
            rejected = (prohibited_cells, reason)

    # textwrap.fill splits the long reason into lines of at most 50 characters
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    draw_board(axes[0], accepted[0], textwrap.fill(accepted[1], 50))
    draw_board(axes[1], rejected[0], textwrap.fill(rejected[1], 50))
    plt.tight_layout()
    plt.show()

# Draw a board with each cell's digit image, plus prohibited and alarm cells
# (shows the hidden map, so it is for us, not for the robot)
def show_board_with_images(prohibited_cells, images, title="", save_path=None):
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


# Build one full board with digits, print its hidden labels and draw it
def show_example_board_with_images(seed=7):
    prohibited_cells, alarm_cells, images, true_labels = generate_board_with_images(seed)

    print("Prohibited cells:", sorted(prohibited_cells))
    print("Images placed:", len(images))
    print("Hidden labels by row (simulator only):")
    for row in range(GRID_ROWS):
        print("  ", [true_labels.get((row, col), "-") for col in range(GRID_COLS)])
    print("Copies of 1 on this board:", count_copies(true_labels, 1))

    show_board_with_images(prohibited_cells, images,
                           title=f"Board {seed} with its digit images (gold frame = alarm)",
                           save_path="figures/board_with_digits.png")


# Runs only when we type the command python plot_board.py
if __name__ == "__main__":
    show_accepted_and_rejected(seed=7)
    show_example_board_with_images(seed=7)
