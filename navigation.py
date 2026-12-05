
from dataclasses import dataclass, field
import heapq

from board import DIRECTIONS, EXIT, GRID_COLS, GRID_ROWS, START

MAX_MOVES = 40


def manhattan_distance(position_a, position_b):
    """Return the four-direction grid distance between two cells."""
    row_a, column_a = position_a
    row_b, column_b = position_b
    return abs(row_a - row_b) + abs(column_a - column_b)


def a_star(start, goal, known_safe):
    # shortest four-direction route through known-safe cells
    safe = set(known_safe)
    safe.add(start)
    if goal not in safe:
        return None

    frontier = [(manhattan_distance(start, goal), 0, start)]
    came_from = {}
    cost = {start: 0}
    while frontier:
        _, steps, current = heapq.heappop(frontier)
        if steps != cost.get(current):
            continue
        if current == goal:
            route = [goal]
            while route[-1] != start:
                route.append(came_from[route[-1]])
            return list(reversed(route))

        row, col = current
        for dr, dc in DIRECTIONS.values():
            neighbor = (row + dr, col + dc)
            if not (0 <= neighbor[0] < GRID_ROWS and 0 <= neighbor[1] < GRID_COLS):
                continue
            if neighbor not in safe:
                continue
            new_cost = steps + 1
            if new_cost < cost.get(neighbor, float("inf")):
                cost[neighbor] = new_cost
                came_from[neighbor] = current
                heapq.heappush(frontier, (
                    new_cost + manhattan_distance(neighbor, goal),
                    new_cost,
                    neighbor,
                ))
    return None


@dataclass
class RobotState:
    position: tuple = START
    moves_used: int = 0
    observations: dict = field(default_factory=dict)
    known_safe_cells: set = field(default_factory=lambda: {START})
    collected_cells: set = field(default_factory=set)
    mission_state: object = None
    status: str = "running"


"""Move toward the exit using cells the safety logic

At each visited cell, observe it, update the known-safe cells, and
replan the route. Stop when the mission ends or the move limit is reached
"""
def run_robot(classifier, certified_safe_cells, observe, mission_update,
              start=START, exit_cell=EXIT, max_moves=MAX_MOVES):
    #Run using  callbacks, returning the final RobotState.

    state = RobotState(position=start)

    def report(event):
        state.mission_state, state.status = mission_update(state.mission_state, event)

    def visit(cell):
        revealed = observe(cell)
        state.observations[cell] = revealed
        state.known_safe_cells = set(certified_safe_cells(state.observations)) | {start}
        report({"type": "observe", "cell": cell, "observation": revealed,
                "position": state.position, "moves_used": state.moves_used})
        if state.status != "running" or not isinstance(revealed, dict) or "image" not in revealed:
            return
        digit, confidence = classifier.predict(revealed["image"])
        collect = classifier.should_collect(confidence)
        if collect:
            state.collected_cells.add(cell)
        report({"type": "collect" if collect else "skip", "cell": cell,
                "digit": digit, "confidence": confidence,
                "position": state.position, "moves_used": state.moves_used})

    visit(start)
    while state.status == "running":
        if state.position == exit_cell:
            visit(exit_cell)
            if state.status != "running":
                break
            report({"type": "exit", "position": state.position,
                    "moves_used": state.moves_used})
            break
        route = a_star(state.position, exit_cell, state.known_safe_cells)
        if route is None:
            report({"type": "early_stop", "position": state.position,
                    "moves_used": state.moves_used})
            break
        if state.moves_used >= max_moves:
            report({"type": "timeout", "position": state.position,
                    "moves_used": state.moves_used})
            break

        # Move one step, observe, and plan again so fresh inference can change the route.
        state.position = route[1]
        state.moves_used += 1
        if state.position == exit_cell:
            visit(exit_cell)
            if state.status != "running":
                break
            report({"type": "exit", "position": state.position,
                    "moves_used": state.moves_used})
            break
        visit(state.position)
        if state.status == "running" and state.moves_used >= max_moves:
            report({"type": "timeout", "position": state.position,
                    "moves_used": state.moves_used})
    return state
