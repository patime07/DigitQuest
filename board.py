# board.py build the hidden board

import random

# A cell is written as (row, col)
GRID_ROWS = 6          # number of rows
GRID_COLS = 6          # number of columns
START = (0, 0)         # the robot starts in (0,0) => start + neighbors are not prohibited
EXIT = (5, 5)          # the robot must arrive to (5,5) => exit + neighbors are not prohibited
N_PROHIBITED = 3     # number of prohibited cells on every board

# The four allowed moves.
DIRECTIONS = {
    "N": (-1, 0),  # north
    "S": (1, 0),   # south
    "E": (0, 1),   # east
    "W": (0, -1),  # west
}

def get_neighbors(cell):
    # Returns a list of the cells directly north, south, east and west of the given cell
    # Cells outside the grid are left out
    row = cell[0]
    col = cell[1]
    neighbors = []

    # Try each of the four directions N, S, E and W
    for direction in DIRECTIONS: 
        change = DIRECTIONS[direction]
        new_row = row + change[0]
        new_col = col + change[1]
        # Keep the neighbor that are not outside the board 
        if 0 <= new_row < GRID_ROWS and 0 <= new_col < GRID_COLS:
            neighbors.append((new_row, new_col))
    return neighbors


# A safe cell triggers an alarm if and only if at least one of its neighbors is prohibited
def get_alarm_cells(prohibited_cells):
    # a cell next to two prohibited cells is only counted once
    alarm_cells = set() 

    # Every neighbor of a prohibited cell gets an alarm
    for prohibited in prohibited_cells:
        for neighbor in get_neighbors(prohibited):
            # A prohibited cell is not safe, so it never gets an alarm
            if neighbor not in prohibited_cells:
                alarm_cells.add(neighbor)
    return alarm_cells # Returns the set of safe cells that have an alarm


# Constraint 1: Place exactly 3 prohibited cells
def prohibited_cells_count(prohibited_cells):
    # the same cell listed twice must only counts once
    different_cells = set(prohibited_cells)
    return len(different_cells) == N_PROHIBITED # return True if the constraint holds


# Constraint 2: The start, exit, and their neighbors are not prohibited cells
def check_endpoints_safe(prohibited_cells):
    #  start + exit + their neighbors cells are safe
    protected_cells = [START, EXIT] + get_neighbors(START) + get_neighbors(EXIT)
    # If any protected cell is prohibited, the constraint is broken
    for cell in protected_cells:
        if cell in prohibited_cells:
            return False
    return True # return True if the constraint holds


# Constraint 3: There is at least one route from start to exit made only of safe, alarm-free cells
# Uses BFS (breadth-first search), so the route it finds is also the shortest one

def find_alarm_free_path(prohibited_cells, alarm_cells):
    # The route must not start on a prohibited or alarm cell
    if START in prohibited_cells or START in alarm_cells:
        return None

    # The queue holds the routes waiting to be explored
    # Each route is a list of cells that begins at START
    queue = [[START]]

    # visited remembers the cells already reached, so we never explore a cell twice
    visited = set()
    visited.add(START)

    while len(queue) > 0:
        # Take the oldest route first (FIFO Queue for BFS)
        route = queue.pop(0)
        current = route[-1] # the last cell of the route is where we are now

        # We reached the exit and this route satisfies the constraint
        if current == EXIT:
            return route

        # Extend the route by one step in every possible direction
        for neighbor in get_neighbors(current):
            is_blocked = neighbor in prohibited_cells or neighbor in alarm_cells
            if not is_blocked and neighbor not in visited:
                visited.add(neighbor)
                queue.append(route + [neighbor])

    return None # return the route as a list of cells, or None if there is no route


# Check a layout/grid against the 3 constraints in order and stops at the first one that fails
def check_grid_is_valid(prohibited_cells):
    # Constraint 1: exactly 3 prohibited cells
    if not prohibited_cells_count(prohibited_cells):
        return False, "Constraint 1 violated: there must be exactly 3 different prohibited cells"

    # Constraint 2: start, exit and their neighbors are not prohibited
    if not check_endpoints_safe(prohibited_cells):
        return False, "Constraint 2 violated: a prohibited cell is the start, the exit, or one of their neighbors"

    # Constraint 3: an alarm-free route from start to exit exists
    alarm_cells = get_alarm_cells(prohibited_cells)
    route = find_alarm_free_path(prohibited_cells, alarm_cells)
    if route is None:
        return False, "Constraint 3 violated: prohibited and alarm cells block every route from start to exit"

    # All 3 constraints hold
    steps = len(route) - 1 # a route of 11 cells takes 10 moves
    return True, "Grid Accepted: all 3 constraints hold (shortest alarm-free route: " + str(steps) + " moves)"
    # return True or False, and a message explaining the reason

# Pick a random candidate grid with 3 different cells chosen from the whole grid
# use the check_grid_is_valid to decide if it is accepted or rejected
def sample_grid(rng):
    # Make a list of all 36 cells of the grid
    all_cells = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            all_cells.append((row, col))

    # rng.sample picks N_PROHIBITED cells with no repeats
    chosen_cells = rng.sample(all_cells, N_PROHIBITED)
    return set(chosen_cells) # return the set of prohibited cells


def generate_board(seed=None): #With seed=None, every call gives a different board.
    rng = random.Random(seed) # to reproduce results so every run gives the same grid

    while True: 
        # generate a random candidate and test it against the 3 constraints
        prohibited_cells = sample_grid(rng)
        is_valid, reason = check_grid_is_valid(prohibited_cells)

        # Accepted: compute the alarms for this board and return it
        if is_valid:
            alarm_cells = get_alarm_cells(prohibited_cells)
            return prohibited_cells, alarm_cells