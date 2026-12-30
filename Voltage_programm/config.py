from pathlib import Path
from dataclasses import dataclass

@dataclass
class Config:
    here: Path = Path(__file__).parent.parent
    data_dir: Path = here / "data" / "Voltage_programm"
    output_dir: Path = here / "reports" / "03_voltage_programm"