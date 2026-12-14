IDS = [f'P{i:02d}' for i in range(1, 13)]
SEEDS = (42, 123, 2026)

def inner_group(index):
    return [IDS[(index + offset) % 12] for offset in (1, 5, 9)]
