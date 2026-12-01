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

        # Object Vpython:
        self.scene: canvas | None = None
        self.cells: list[listlis[[box | None]]] = []

        # Arrays Numpy:
        # Declaration
        self.s: NDArray[np.int8]


    def run_visualizer(self) -> None:
        self._create_scene()
        self._crete_grid()
        self._update_grid()
        self._animate_relaxation()


    def _create_scene(self) -> None:
        self.scene = canvas(
            title="2D Ising Model - TRNG",
            width=800,
            height=800,
            background=color.gray(0.15)
        )


    def _crete_grid(self) -> None:
        box_size: int = 0.8
        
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
                        target_color = color.red
                    else:
                        target_color = color.blue
                    
                    if self.cells[i][j][k].color != target_color:
                        self.cells[i][j][k].color = target_color


    def _animate_relaxation(self) -> None:
        current_temp = self.config.T_min
        self.model.init_grid(mag_induct_vec=0.0, temp=current_temp)
        self._update_grid()

        for _ in range(self.FRAMES):
            rate(self.FPS)
            self.model.thermodynamics_relaxation()
            self._update_grid()
