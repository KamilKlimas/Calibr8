import pytest
from pydantic import ValidationError

from winprob.core.events import EventType, RoundEvent, Side

BASE = {
    "id_match": 1,
    "id_round": 0,
    "id_game": 1,
    "round_time_ms": 1000,
    "r_step_idx": 1,
}


def make_event(**overrides):
    data = {**BASE, **overrides}
    return RoundEvent(**data)


def test_kill_valid_builds():
    event = make_event(
        event_type=EventType.KILL,
        actor_id="76561198000000001",
        victim_id="76561198000000002",
        actor_side=Side.ATTACKERS,
    )
    assert event.event_type is EventType.KILL


def test_kill_without_actor_raises():
    with pytest.raises(ValidationError):
        make_event(
            event_type=EventType.KILL,
            victim_id="76561198000000002",
            actor_side=Side.ATTACKERS,
        )


def test_death_no_actor_valid_builds():
    event = make_event(
        event_type=EventType.DEATH_NO_ACTOR,
        victim_id="76561198000000002",
    )
    assert event.actor_id is None
    assert event.actor_side is None


def test_death_no_actor_without_victim_raises():
    with pytest.raises(ValidationError):
        make_event(event_type=EventType.DEATH_NO_ACTOR)


def test_death_no_actor_with_actor_raises():
    with pytest.raises(ValidationError):
        make_event(
            event_type=EventType.DEATH_NO_ACTOR,
            victim_id="76561198000000002",
            actor_id="76561198000000001",
        )


def test_plant_with_victim_raises():
    with pytest.raises(ValidationError):
        make_event(
            event_type=EventType.PLANT,
            actor_id="76561198000000001",
            actor_side=Side.ATTACKERS,
            victim_id="76561198000000002",
        )


def test_plant_valid_builds():
    event = make_event(
        event_type=EventType.PLANT,
        actor_id="76561198000000001",
        actor_side=Side.ATTACKERS,
    )
    assert event.event_type is EventType.PLANT


def test_plant_without_side_raises():
    with pytest.raises(ValidationError):
        make_event(
            event_type=EventType.PLANT,
            actor_id="76561198000000001",
        )


def test_defuse_valid_builds():
    event = make_event(
        event_type=EventType.DEFUSE,
        actor_id="76561198000000001",
        actor_side=Side.DEFENDERS,
    )
    assert event.event_type is EventType.DEFUSE


def test_defuse_without_actor_raises():
    with pytest.raises(ValidationError):
        make_event(
            event_type=EventType.DEFUSE,
            actor_side=Side.DEFENDERS,
        )


def test_explode_with_actor_raises():
    with pytest.raises(ValidationError):
        make_event(
            event_type=EventType.EXPLODE,
            actor_id="76561198000000001",
        )


def test_explode_valid_builds():
    event = make_event(event_type=EventType.EXPLODE)
    assert event.event_type is EventType.EXPLODE


def test_event_type_outside_enum_raises():
    with pytest.raises(ValidationError):
        make_event(event_type="FLASH")


def test_negative_time_raises():
    with pytest.raises(ValidationError):
        make_event(event_type=EventType.EXPLODE, round_time_ms=-1)
