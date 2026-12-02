# plot_board.py draws a board: prohibited cells, alarms and the shortest safe route

import random
import textwrap
import matplotlib.pyplot as plt
from board import GRID_ROWS, GRID_COLS, START, EXIT, get_alarm_cells, find_alarm_free_path, sample_grid, check_grid_is_valid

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

# Runs only when we type the command python plot_board.py 
if __name__ == "__main__":
    show_accepted_and_rejected(seed=7)
