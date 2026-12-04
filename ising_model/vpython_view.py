import numpy as np
from vpython import *
from model import Model
from typing import Tuple
from config import Config
from numpy.typing import NDArray


class IsingVisualizer:
    FPS: int = 60
    WIDTH_SCENE: int = 1900
    HEIGHT_SCENE: int = 480
    WIDTH_GRAPH: int = 628
    HEIGHT_GRAPH: int = 400
    WIDTH_GRAPH_HYSTERESIS: int = WIDTH_GRAPH
    HEIGHT_GRAPH_HYSTERESIS: int = WIDTH_GRAPH

    def __init__(self) -> None:
        self.model: Model = Model()
        self.config: Config = Config()
        self.n: int = self.model.n
        self.B: float = self.config.B
        self.T_min: float = self.config.T_min

        # Declaration
        self.cels_prng: np.ndarray
        self.cels_trng_xor: np.ndarray
        self.cels_seeded_prng: np.ndarray
        self.SOURCE: Tuple[str, str, str]
        self.mode_types: Tuple[str, str, str]
        self.dict_graphs: dict[str, dict[str, graph]]
        self.dict_grids: dict[str, NDArray[np.object_]]
        self.dict_curves: dict[str, dict[str, Tuple[gcurve, ...]]]

        # Initialization
        self.SOURCE = ("prng", "trng_xor", "seeded_prng")
        self.mode_types = ("paramagnet", "ferromagnet", "hysteresis")
        self._cels_prng = np.empty((self.n, self.n, self.n), dtype="object")
        self._cels_trng_xor = np.empty((self.n, self.n, self.n), dtype="object")
        self._cels_seeded_prng = np.empty((self.n, self.n, self.n), dtype="object")

        # Object vpython:
        self.scene: canvas

        # DICT_GRIDS
        self.dict_grids = {
            "prng": self._cels_prng,
            "trng_xor": self._cels_trng_xor,
            "seeded_prng": self._cels_seeded_prng
        }

        # DICT_GRAPHS
        self.dict_graphs = {
            "prng": {},
            "trng_xor": {},
            "seeded_prng": {}
        }

        # DICT_CURVES
        self.dict_curves = {
            "prng": {},
            "trng_xor": {},
            "seeded_prng": {}
        }

        # Arrays Numpy:
        # Declaration
        self.s: NDArray[np.int8]


    def _create_basic_elements(self, mode_type: str) -> None:
        self._create_scene()
        self._create_grid()
        self._update_grid()
        self._create_graphs(mode_type)
        self._create_curves(mode_type)


    def run_visualizer_paramagnet(self) -> None:
        self._create_basic_elements("paramagnet")
        self._animate_paramagnet()


    def run_visualizer_ferromagnet(self) -> None:
        self._create_basic_elements("ferromagnet")
        self._animate_ferromagnet()


    def run_visualizer_hysteresis(self) -> None:
        self._create_basic_elements("hysteresis")
        self._animate_hysteresis(temp=175)


    def _create_scene(self) -> None:
        self.scene = canvas(
            title="3D Ising Model - TRNG",
            width=self.WIDTH_SCENE,
            height=self.HEIGHT_SCENE,
            background=color.gray(0.15)
        )


    def _create_graphs(self, mode_type: str) -> None:
        graphs_specs: dict[str, Tuple[str, str, str]] = {
            "paramagnet": (
                "Paramagnet dependence x(T) and T_MMS(T)",
                "T (K)",
                "X and T_MMS"
            ),
            "ferromagnet": (
                "Ferromagnet: M(T) -> Heating vs Cooling",
                "T (K)",
                "M (j/T)"
            ),
            "hysteresis": (
                "Magnetic Hysteresis M (B)",
                "B (T)",
                "M (J/T)"
            )
        }
        title, x_label, y_label = graphs_specs[mode_type]

        for source in self.SOURCE:
            self.dict_graphs[source][mode_type] = graph(
                title=f"{title} ({source})",
                xtitle=x_label,
                ytitle=y_label,
                width=self.WIDTH_GRAPH,
                height=self.HEIGHT_GRAPH,
                align="left"
            )


    def _create_curves(self, mode_type: str) -> None:
        curves_spec: dict[str, tuple[tuple[vector, str], ...]] = {
            "paramagnet": (
                (color.orange, "x(T)"),
                (color.black, "temp_MMS(T)")
            ),
            "ferromagnet": (
                (color.red, "Heating"),
                (color.blue, "Cooling")
            ),
            "hysteresis": (
                (color.purple, "M(B)"),
            )
        }
        specs = curves_spec[mode_type]

        for source in self.SOURCE:
            target_graph: graph = self.dict_graphs[source][mode_type]
            self.dict_curves[source][mode_type] = tuple(
                gcurve(graph=target_graph, color=c, label=lbl)
                for c, lbl in specs
            )


    def _create_grid(self) -> None:
        box_size: float = 0.8
        x_step: float = self.n + 3.0

        for idx, grid in enumerate(self.dict_grids.values()):
            x_offset: float = (idx - 1) * x_step
            for i in range(self.n):
                for j in range(self.n):
                    for k in range(self.n):
                        call: box = box(
                            pos=vector(
                                x_offset + i - self.n / 2,
                                j - self.n / 2,
                                k - self.n / 2
                            ),
                            size=vector(box_size, box_size, box_size),
                            color=color.blue
                        )
                        grid[i, j, k] = call


    def _update_grid(self):
        target_color: color

        for source, grid in self.dict_grids.items():
            self.s = self.model.get_array_s(source=source)
            for i in range(self.n):
                for j in range(self.n):
                    for k in range(self.n):
                        if self.s[i, j, k] == 1:
                            target_color = color.red
                        else:
                            target_color = color.blue

                        if grid[i, j, k].color != target_color:
                            grid[i, j, k].color = target_color


    def _animate_ferromagnet(self) -> None:
        for source in self.SOURCE:
            self.model.init_grid(
                mag_induct_vec=self.B,
                temp=self.T_min,
                source=source
            )
        self._update_grid()

        # Declaration
        m_val: float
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

            for source in self.SOURCE:
                m_val = self.model.step_ferromagnet(
                    temp=float(t),
                    b_field=0.0,
                    source=source
                )
                heat_curve, cool_curve = self.dict_curves[source]["ferromagnet"]

                if idx < half_idx:
                    heat_curve.plot(t, m_val)
                else:
                    cool_curve.plot(t, m_val)

            # UPDATE SCENE
            if idx == 0 or idx == half_idx:
                self.scene.title = f"3D Ferromagnet {phase_ferromagnet}"
            self._update_grid()


    def _animate_paramagnet(self) -> None:
        # Declaration
        temps:NDArray[np.float64]

        # Initialization
        temps = self.model.get_par_temperature_array()

        for idx_t, t in enumerate(temps):
            rate(self.FPS)

            for source in self.SOURCE:
                m_val, x_i, temp_i = (self.model.step_paramagnet(
                    idx_t=idx_t,
                    temp=float(t),
                    source=source
                ))

                x_curve, t_curve = self.dict_curves[source]["paramagnet"]
                x_curve.plot(t, x_i)
                t_curve.plot(t, temp_i)

            # UPDATE SCENE
            self._update_grid()


    def _animate_hysteresis(self, temp: float) -> None:
        for source in self.SOURCE:
            self.model.init_grid(
                mag_induct_vec=0.0,
                temp=temp,
                source=source
            )
        self._update_grid()

        # Declaration
        m_val: float

        for b_val in self.model.get_b_cycle():
            rate(self.FPS)

            for source in self.SOURCE:
                m_val = self.model.step_ferromagnet(
                    temp=temp,
                    b_field=float(b_val),
                    source=source
                )
                (hysteresis_curve,) = self.dict_curves[source]["hysteresis"]
                hysteresis_curve.plot(b_val, m_val)

            # UPDATE SCENE
            self._update_grid()
