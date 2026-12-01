import numpy as np
from vpython import *
from model import Model
from config import Config
from numpy.typing import NDArray


class IsingVisualizer:
    FPS: int = 60
    FRAMES: int = 240

    def __init__(self) -> None:
        self.model: Model = Model()
        self.config: Config = Config()
        self.n: int = self.model.n
        self.B: float = self.config.B
        self.T_min: float = self.config.T_min

        # Object Vpython:
        self.scene: canvas | None = None
        self.cells: list[list[list[box | None]]] = []

        # Arrays Numpy:
        # Declaration
        self.s: NDArray[np.int8]


    def run_visualizer_paramagnet(self) -> None:
        self._create_scene()
        self._create_grid()
        self._update_grid()
        self._animate_paramagnet()


    def run_visualizer_ferromagnet(self) -> None:
        self._create_scene()
        self._create_grid()
        self._update_grid()
        self._animate_ferromagnet()


    def _create_scene(self) -> None:
        self.scene = canvas(
            title="3D Ising Model - TRNG",
            width=800,
            height=800,
            background=color.gray(0.15)
        )


    def _create_grid(self) -> None:
        box_size: float = 0.8
        
        for i in range(self.n):
            total_rows = []
            for j in range(self.n):
                row = []
                for k in range(self.n):
                    call: box = box(
                        pos=vector(i - self.n / 2, j - self.n / 2, k - self.n / 2),
                        size=vector(box_size, box_size, box_size),
                        color=color.blue
                    )
                    row.append(call)
                total_rows.append(row)
            self.cells.append(total_rows)


    def _update_grid(self):
        target_color: color | None = None
        self.s = self.model.get_array_s()

        for i in range(self.n):
            for j in range(self.n):
                for k in range(self.n):
                    if self.s[i, j, k] == 1:
                        target_color = color.blue
                    else:
                        target_color = color.red
                    
                    if self.cells[i][j][k].color != target_color:
                        self.cells[i][j][k].color = target_color


    def _animate_ferromagnet(self) -> None:
        self.model.init_grid(mag_induct_vec=self.B, temp=self.T_min)
        self._update_grid()

        # Declaration
        half_idx: int
        phase_ferromagnet: str
        temp_cycle: NDArray[np.float64]

        # Initialization
        temp_cycle = self.model.get_temperature_cycle()
        half_idx = len(temp_cycle) // 2

        for idx, t in enumerate(temp_cycle):
            rate(self.FPS)

            if idx < half_idx:
                phase_ferromagnet = "Heating"
            else:
                phase_ferromagnet = "Cooling"

            # UPDATE SCENE
            self.scene.title = f"3D Ferromagnet {phase_ferromagnet}"
            self.model.step_ferromagnet(temp=float(t), b_field=0.0)
            self._update_grid()


    def _animate_paramagnet(self) -> None:
        # Declaration
        temps:NDArray[np.float64]

        # Initialization
        temps = self.model.get_par_temperature_array()

        for t in temps:
            rate(self.FPS)

            # UPDATE SCENE
            self.model.step_paramagnet(temp=float(t), b_field=self.B)
            self._update_grid()
