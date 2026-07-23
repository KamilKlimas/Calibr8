from demoparser2 import DemoParser

p = DemoParser(
    r"C:\Users\kamil\Desktop\WakacjeProjekt\demo\arch-vs-fire-flux-m1-mirage.dem"
)
ev = dict(p.parse_events(["player_death"]))
print(ev["player_death"].columns.tolist())
