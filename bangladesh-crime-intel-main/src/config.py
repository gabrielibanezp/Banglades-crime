from dataclasses import dataclass

@dataclass
class IntelConfig:
    random_state:int = 42
    test_size:float = 0.2
    horizon_months:int = 6
    topk_hotspots:int = 10
