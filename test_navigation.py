"""Small navigation tests that do not load or retrain the digit model."""

from navigation import a_star, run_robot


def test_a_star_uses_only_certified_safe_cells():
    safe = {(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)}
    assert a_star((0, 0), (2, 2), safe) == [
        (0, 0), (0, 1), (1, 1), (1, 2), (2, 2)
    ]
    assert a_star((0, 0), (2, 2), {(0, 0), (0, 1)}) is None


class FakeClassifier:
    def predict(self, image):
        return image, 0.8

    def should_collect(self, confidence):
        return confidence >= 0.75


def test_robot_collects_confident_images_and_can_exit_at_move_limit():
    start, middle, exit_cell = (0, 0), (0, 1), (0, 2)
    observed = []
    events = []

    def observe(cell):
        observed.append(cell)
        return {"image": 7} if cell == middle else None

    def safe_cells(_observations):
        return {start, middle, exit_cell}

    def mission_update(mission_state, event):
        events.append(event)
        return mission_state, "success" if event["type"] == "exit" else "running"

    state = run_robot(FakeClassifier(), safe_cells, observe, mission_update,
                      start=start, exit_cell=exit_cell, max_moves=2)

    assert state.status == "success"
    assert state.position == exit_cell
    assert state.moves_used == 2
    assert state.collected_cells == {middle}
    assert observed == [start, middle, exit_cell]
    assert any(event["type"] == "collect" and event["digit"] == 7 for event in events)


def test_robot_skips_low_confidence_image_without_collecting():
    class LowConfidenceClassifier(FakeClassifier):
        def predict(self, image):
            return image, 0.2

    start, middle, exit_cell = (0, 0), (0, 1), (0, 2)
    events = []

    def mission_update(mission_state, event):
        events.append(event)
        return mission_state, "success" if event["type"] == "exit" else "running"

    state = run_robot(
        LowConfidenceClassifier(), lambda _: {start, middle, exit_cell},
        lambda cell: {"image": 4} if cell == middle else None,
        mission_update, start=start, exit_cell=exit_cell, max_moves=2,
    )

    assert state.status == "success"
    assert not state.collected_cells
    assert any(event["type"] == "skip" for event in events)


def test_robot_reports_timeout_at_configured_move_limit():
    events = []

    def mission_update(mission_state, event):
        events.append(event)
        if event["type"] == "timeout":
            return mission_state, "timeout"
        return mission_state, "running"

    # This certified corridor needs 10 moves, so a 9-move limit times out.
    corridor = {(0, col) for col in range(6)} | {(row, 5) for row in range(1, 6)}
    state = run_robot(
        FakeClassifier(), lambda _: corridor,
        lambda _cell: None, mission_update, max_moves=9,
    )

    assert state.moves_used == 9
    assert state.status == "timeout"
    assert events[-1]["type"] == "timeout"
