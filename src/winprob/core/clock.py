def objective_clock(
    elapsed_ms: int,
    plant_ms: int | None,
    round_sec: int,
    bomb_sec: int,
) -> tuple[bool, int, int]:
    """(planted, seconds left before the plant, seconds left after it)."""
    r_sec = elapsed_ms // 1000
    if plant_ms is None or elapsed_ms < plant_ms:
        return False, int(max(0, round_sec - r_sec)), 0
    return True, 0, int(max(0, bomb_sec - (r_sec - plant_ms // 1000)))
