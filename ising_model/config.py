from pathlib import Path
from dataclasses import dataclass

@dataclass
class Config:
    db: float = 1e-1              # Крок по магнітній індукції (Тл)
    dt: float = 1.0               # Крок по температурі (К)
    T_max: float = 300.0          # Максимальна температура зразка (K)
    T_min: float = 5.0            # Мінімальна температура зразка (К)
    B: float = 10.0               # Максимальна магнітна індукція (Тл)
    grid_size: int = 12                # Розмір зразка (ґратки) N x N
    J: float = 6.0e-22            # Обміна інтегральна стала (дж), Tc ~ 98 K
    k: float= 1.38e-23            # Стала Больцмана (Дж/К)
    h: float= 1.054e-34           # Зведена стала Планка (Дж*с)
    m_e: float= 9.1e-31           # Маса електрона (кг)
    q_e: float = 1.6e-19          # Заряд електрона (Кл)
    number_monte_karlo: int = 30      # Кількість кроків Монте-Карло (MCS)

    csv_path: Path = Path(__file__).parent.parent / "data"
    csv_path = csv_path / "central_opto_6n137_battery_dual_kt315_kt361" / "TRNG_00.CSV"
