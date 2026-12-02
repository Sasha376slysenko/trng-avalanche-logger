import numpy as np
from vpython import *
from model import Model
from config import Config
from numpy.typing import NDArray


class IsingVisualizer:
    FPS: int = 60
    WIDTH_SCENE: int = 1050
    HEIGHT_SCENE: int = 800
    WIDTH_GRAPH: int = 800
    HEIGHT_GRAPH: int = 350
    WIDTH_GRAPH_HYSTERESIS: int = WIDTH_GRAPH
    HEIGHT_GRAPH_HYSTERESIS: int = WIDTH_GRAPH

    def __init__(self) -> None:
        self.model: Model = Model()
        self.config: Config = Config()
        self.n: int = self.model.n
        self.B: float = self.config.B
        self.T_min: float = self.config.T_min

        # Object vpython:
        self.scene: canvas | None = None
        self.cells: list[list[list[box | None]]] = []

        # Object Hysteresis
        self.g_hysteresis: graph | None = None
        self.curve_hysteresis: gcurve | None = None

        # Object Ferromagnet
        self.g_temp_ferromagnet: graph | None = None
        self.curve_cool_ferromagnet: gcurve | None = None
        self.curve_heat_ferromagnet: gcurve | None = None

        # Object Paramagnet
        self.g_x_paramagnet: graph | None = None
        self.g_t_paramagnet: graph | None = None
        self.curve_x_paramagnet: gcurve | None = None
        self.curve_t_paramagnet: gcurve | None = None

        # Arrays Numpy:
        # Declaration
        self.s: NDArray[np.int8]


    def run_visualizer_paramagnet(self) -> None:
        self._create_scene()
        self._create_grid()
        self._update_grid()
        self._create_graphs_paramagnet()
        self._animate_paramagnet()


    def run_visualizer_ferromagnet(self) -> None:
        self._create_scene()
        self._create_grid()
        self._update_grid()
        self._create_graphs_ferromagnet()
        self._animate_ferromagnet()


    def run_visualizer_hysteresis(self) -> None:
        self._create_scene()
        self._create_grid()
        self._update_grid()
        self._create_graphs_hysteresis()
        self._animate_hysteresis(temp=175)


    def _create_scene(self) -> None:
        self.scene = canvas(
            title="3D Ising Model - TRNG",
            width=self.WIDTH_SCENE,
            height=self.HEIGHT_SCENE,
            align="left",
            background=color.gray(0.15)
        )


    def _create_graphs_paramagnet(self) -> None:
        self.g_x_paramagnet = graph(
            title="Paramagnet dependence x(T)",
            xtitle="T (K)",
            ytitle="X",
            width=self.WIDTH_GRAPH,
            height=self.HEIGHT_GRAPH,
            align="right"
        )
        self.g_t_paramagnet = graph(
            title="Experimental vs Modal Temp",
            xtitle="T (K)",
            ytitle="T_MMS",
            width=800,
            height=350,
            align="right"
        )

        self.curve_x_paramagnet = gcurve(
            graph=self.g_x_paramagnet,
            color=color.orange,
            label="x(T)"
        )
        self.curve_t_paramagnet = gcurve(
            graph=self.g_t_paramagnet,
            color=color.black,
            label="temp_MMMS(T)"
        )


    def _create_graphs_ferromagnet(self) -> None:
        self.g_temp_ferromagnet = graph(
            title="Ferromagnet: M(T) -> Heating vs Cooling",
            xtitle="T (K)",
            ytitle="M (J/T)",
            width=self.WIDTH_GRAPH,
            height=self.HEIGHT_GRAPH,
            align="right"
        )

        self.curve_heat_ferromagnet = gcurve(
            graph=self.g_temp_ferromagnet,
            color=color.red,
            label="Heating"
        )
        self.curve_cool_ferromagnet = gcurve(
            graph=self.g_temp_ferromagnet,
            color=color.blue,
            label="Cooling"
        )

    def _create_graphs_hysteresis(self) -> None:
        self.g_hysteresis = graph(
            title=f"Magnetic Hysteresis M(B)",
            xtitle="B (T)",
            ytitle="M (J/T)",
            width=self.WIDTH_GRAPH_HYSTERESIS,
            height=self.HEIGHT_GRAPH_HYSTERESIS,
            align="right"
        )

        self.curve_hysteresis = gcurve(
            graph=self.g_hysteresis,
            color=color.purple,
            label="M(B)"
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
                        target_color = color.red
                    else:
                        target_color = color.blue
                    
                    if self.cells[i][j][k].color != target_color:
                        self.cells[i][j][k].color = target_color


    def _animate_ferromagnet(self) -> None:
        self.model.init_grid(mag_induct_vec=self.B, temp=self.T_min)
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
            flag = False
            rate(self.FPS)
            m_val = self.model.step_ferromagnet(temp=float(t), b_field=0.0)

            if idx < half_idx:
                phase_ferromagnet = "Heating"
                self.curve_heat_ferromagnet.plot(t, m_val)
            else:
                phase_ferromagnet = "Cooling"
                self.curve_cool_ferromagnet.plot(t, m_val)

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
            m_val, x_i, temp_i = (self.model.step_paramagnet(
                idx_t=idx_t,
                temp=float(t)
            ))

            self.curve_x_paramagnet.plot(t, x_i)
            self.curve_t_paramagnet.plot(t, temp_i)

            # UPDATE SCENE
            self._update_grid()


    def _animate_hysteresis(self, temp: float) -> None:
        self.model.init_grid(mag_induct_vec=0.0, temp=temp)
        self._update_grid()

        # Declaration
        m_val: float

        for b_val in self.model.get_b_cycle():
            rate(self.FPS)
            m_val = self.model.step_ferromagnet(temp=temp, b_field=float(b_val))

            # UPDATE SCENE
            self.curve_hysteresis.plot(b_val, m_val)
            self._update_grid()
