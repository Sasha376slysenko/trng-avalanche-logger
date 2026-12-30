from pathlib import Path
from dataclasses import dataclass

@dataclass
class Config:
    here: Path = Path(__file__).parent
    data_dir: Path = here / "data"
    output_dir: Path = here / "results"