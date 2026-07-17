from demoparser2 import DemoParser

parser = DemoParser(
    r"C:\Users\kamil\Desktop\WakacjeProjekt\demo\ninjas-in-pyjamas-vs-k27-m1-ancient.dem"
)

events = parser.parse_events(
    [
        "round_start",
        "round_end",
        "bomb_planted",
        "bomb_defused",
        "bomb_exploded",
        "player_death",
        "team_num",
        "is_alive",
        "current_equipment_value",
    ]
)

print(events)

deaths = parser.parse_event("player_death")
print(deaths)

round_ends = parser.parse_event("round_end")
print(round_ends)

ticks = parser.parse_ticks(
    [
        "round_start",
        "round_end",
        "bomb_planted",
        "bomb_defused",
        "bomb_exploded",
        "player_death",
        "team_num",
        "is_alive",
        "current_equipment_value",
    ]
)
print(ticks.columns)
print(ticks.head(20))
