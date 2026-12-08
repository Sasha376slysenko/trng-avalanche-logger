import numpy as np
from vpython import *
from model import Model
from typing import Tuple
from config import Config
from numpy.typing import NDArray


class IsingVisualizer:
    FPS: int = 60
    WIDTH_SCENE: int = 1740
    HEIGHT_SCENE: int = 480
    WIDTH_GRAPH: int = 560
    HEIGHT_GRAPH: int = 380
    WIDTH_GRAPH_TOTAL: int = 1740
    HEIGHT_GRAPH_TOTAL: int = 500

    def __init__(self) -> None:
        self.model: Model = Model()
        self.config: Config = Config()
        self.n: int = self.model.n
        self.B: float = self.config.B
        self.T_min: float = self.config.T_min

        # Declaration
        self.graphs_total: graph
        self.cels_prng: np.ndarray
        self.cels_trng_xor: np.ndarray
        self.cels_seeded_prng: np.ndarray
        self.SOURCE: Tuple[str, str, str]
        self.mode_types: Tuple[str, str, str]
        self.dict_graphs: dict[str, dict[str, graph]]
        self.dict_grids: dict[str, NDArray[np.object_]]
        self.dict_curves: dict[str, dict[str, Tuple[gcurve, ...]]]
        self.dict_curves_total: dict[str, dict[str, Tuple[gcurve, ...]]]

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
        self.dict_curves_total = {
            "prng": {},
            "trng_xor": {},
            "seeded_prng": {}
        }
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


    def _rgb(self, r: int, g: int, b: int) -> vector:
        return vector(r, g, b) / 256


    def _create_graphs(self, mode_type: str) -> None:
        background: vector = vector(0.153, 0.176, 0.282)
        foreground: color = color.black
        font: str = "20px"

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

        # SET GRAPHS STYLES
        for source in self.SOURCE:
            self.dict_graphs[source][mode_type] = graph(
                title=f"{title} ({source})",
                xtitle=x_label,
                ytitle=y_label,
                width=self.WIDTH_GRAPH,
                height=self.HEIGHT_GRAPH,
                align="left",
                foreground=foreground,
                background=background
            )
        self.graphs_total = graph(
            title=title,
            xtitle=x_label,
            ytitle=y_label,
            width=self.WIDTH_GRAPH_TOTAL,
            height=self.HEIGHT_GRAPH_TOTAL,
            align="left"
        )

        # SET GRAPHS FONT
        for source in self.SOURCE:
            self.dict_graphs[source][mode_type].font = font
        self.graphs_total.font = font


    def _create_curves(self, mode_type: str) -> None:
        curves_spec: dict[str, tuple[tuple[vector, str], ...]] = {
            "paramagnet": (
                (color.orange, "x(T)"),
                (color.cyan, "temp_MMS(T)")
            ),
            "ferromagnet": (
                (color.orange, "Heating"),
                (color.cyan, "Cooling")
            ),
            "hysteresis": (
                (color.orange, "M(B)"),
            )
        }
        curve_spec_total: dict[str, tuple[tuple[vector, str], ...]] = {
            "paramagnet": (
                (self._rgb(255, 155, 5), "x(T)"),
                (self._rgb(255, 222, 5), "x(T)"),
                (self._rgb(5, 255, 34), "x(T)"),
                (self._rgb(5, 9, 255), "temp_MMS(T)"),
                (self._rgb(230, 5, 255), "temp_MMS(T)"),
                (self._rgb(2, 0, 3), "temp_MMS(T)")
            ),
            "ferromagnet": (
                (self._rgb(255, 30, 5), "Heating"),
                (self._rgb(255, 163, 5), "Heating"),
                (self._rgb(9, 255, 5), "Heating"),
                (self._rgb(42, 111, 219), "Cooling"),
                (self._rgb(18, 44, 145), "Cooling"),
                (self._rgb(152, 84, 203), "Cooling")
            ),
            "hysteresis": (
                (self._rgb(29, 78, 216), "M(B)"),
                (self._rgb(15, 118, 110), "M(B)"),
                (self._rgb(109, 40, 217), "M(B)"),
            )
        }

        width_l: int = 3
        specs = curves_spec[mode_type]
        specs_total = curve_spec_total[mode_type]
        len_specs_total: int = len(specs_total)
        half_total: int = len(specs_total) // 2
        flag_specs_total: bool = len_specs_total == 6

        # SEPARATES GRAPHS
        for source in self.SOURCE:
            target_graph: graph = self.dict_graphs[source][mode_type]
            self.dict_curves[source][mode_type] = tuple(
                gcurve(graph=target_graph, color=c, label=lbl, width=width_l)
                for c, lbl in specs
            )

        # TOTAL GRAPHS
        for idx, source in enumerate(self.SOURCE):
            if flag_specs_total:
                c_1, lbl_1 = specs_total[idx]
                c_2, lbl_2 = specs_total[idx + half_total]

                lbl_1 = f"{lbl_1} {source}"
                lbl_2 = f"{lbl_2} {source}"

                self.dict_curves_total[source][mode_type] = (
                    gcurve(graph=self.graphs_total, color=c_1, label=lbl_1, width=width_l),
                    gcurve(graph=self.graphs_total, color=c_2, label=lbl_2, width=width_l),
                )
            else:
                c, lbl = specs_total[idx]
                lbl = f"{lbl} {source}"

                self.dict_curves_total[source][mode_type] = (
                    gcurve(graph=self.graphs_total, color=c, label=lbl, width=width_l),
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
        dict_results: dict[str, float]

        # Initialization
        temp_cycle = self.model.get_temperature_cycle()
        half_idx = len(temp_cycle) // 2
        dict_results = {}

        for idx, t in enumerate(temp_cycle):
            rate(self.FPS)
            flag: bool = idx < half_idx

            if flag:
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
                dict_results[source] = m_val

                if flag:
                    heat_curve.plot(t, m_val)
                else:
                    cool_curve.plot(t, m_val)

            for source, m_val in dict_results.items():
                heat_curve_ttl, cool_curve_ttl = self.dict_curves_total[source]["ferromagnet"]

                if flag:
                    heat_curve_ttl.plot(t, m_val)
                else:
                    cool_curve_ttl.plot(t, m_val)

            # UPDATE SCENE
            if idx == 0 or idx == half_idx:
                self.scene.title = f"3D Ferromagnet {phase_ferromagnet}"
            self._update_grid()


    def _animate_paramagnet(self) -> None:
        # Declaration
        temps:NDArray[np.float64]
        dict_results: dict[str, Tuple[float, float, float]]

        # Initialization
        dict_results = {}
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
                dict_results[source] = (m_val, x_i, temp_i)
                x_curve.plot(t, x_i)
                t_curve.plot(t, temp_i)

            for source, (m_val, x_i, temp_i) in dict_results.items():
                x_curve_ttl, t_curve_ttl = self.dict_curves_total[source]["paramagnet"]
                x_curve_ttl.plot(t, x_i)
                t_curve_ttl.plot(t, temp_i)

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
        dict_results: dict[str, float]

        # Initialization
        dict_results = {}

        for b_val in self.model.get_b_cycle():
            rate(self.FPS)

            for source in self.SOURCE:
                m_val = self.model.step_ferromagnet(
                    temp=temp,
                    b_field=float(b_val),
                    source=source
                )

                (hysteresis_curve,) = self.dict_curves[source]["hysteresis"]
                dict_results[source] = m_val
                hysteresis_curve.plot(b_val, m_val)

            for source, m_val in dict_results.items():
                (hysteresis_curve_ttl,) = self.dict_curves_total[source]["hysteresis"]
                hysteresis_curve_ttl.plot(b_val, m_val)

            # UPDATE SCENE
            self._update_grid()
