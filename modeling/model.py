import numpy as np

from typing import Tuple
from config import Config
from numpy.typing import NDArray

class Model:
    def __init__(self) -> None:
        self.config = Config()
        self.q_e: float = Config.q_e
        self.m_e: float = Config.m_e
        self.rnd = np.random.default_rng()
        self.h: float = self.config.h
        self.k: float = self.config.k
        self.j: float = self.config.J
        self.B: float = self.config.B
        self.n: int = self.config.grid_size
        self.dt: float = self.config.dt
        self.db: float = self.config.db
        self.T_max: float = self.config.T_max
        self.T_min: float = self.config.T_min
        self.number_monte_karlo: int = self.config.number_monte_karlo

        # Born magneton and Keta
        self.mu: float = self.q_e * self.h / (2 * self.m_e)
        self.keta: float = self.mu * self.B / (self.k * self.T)

        # Declaration
        self.array_s: NDArray[np.int8]
        self.array_t: NDArray[np.float64]
        self.array_M_r: NDArray[np.float64]
        self.array_low_t: NDArray[np.float64]
        self.array_B_mas: NDArray[np.float64]
        self.array_M_mas: NDArray[np.float64]
        self.array_x_MMS: NDArray[np.float64]
        self.array_high_t: NDArray[np.float64]
        self.array_t_cycle: NDArray[np.float64]
        self.array_temp_MMS: NDArray[np.float64]

        # Initialization
        # Grid parameters
        self.array_t = np.arange(self.T_min, self.T_max + self.dt, self.dt, dtype=np.float64)
        self.array_B_mas = np.arange(0.0, self.B + self.db, self.db, dtype=np.float64)

        # High Temperature  => Low Temperature
        self.array_high_t = np.arange(self.T_min, self.T_max + self.dt, self.dt, dtype=np.float64)
        self.array_low_t = np.arange(self.T_max, self.T_min - self.dt, -self.dt, dtype=np.float64)
        self.array_t_cycle = np.concatenate([self.array_high_t, self.array_low_t])

        # Points array
        self.n_temp: int = len(self.array_t)
        self.n_b_vec: int = len(self.array_B_mas)

        self.array_M_r = np.zeros(self.n_b_vec, dtype=np.float64)
        self.array_M_mas = np.zeros(self.n_b_vec, dtype=np.float64)
        self.array_x_MMS = np.zeros(self.n_temp, dtype=np.float64)
        self.array_temp_MMS = np.zeros(self.n_temp, dtype=np.float64)
        self.array_s = np.zeros((self.n, self.n, self.n), dtype=np.int8)


    def _mms(self) -> Tuple[float, float]:
        """
        +-----------------------------+
        |MLS: Method of least squares|
        +----------------------------+
        :return: Tuple[Float, Float]
        """
        n: int = len(self.array_B_mas)
        sum_b: float = float(np.sum(self.array_B_mas))
        sum_m: float = float(np.sum(self.array_M_mas))
        sum_b2: float = float(np.sum(self.array_B_mas * self.array_B_mas))
        sum_bm: float = float(np.sum(self.array_B_mas * self.array_M_mas))

        denominator = n * sum_b2 - sum_b * sum_b
        if denominator == 0:
            return 0.0, 0.0

        x: float = (n * sum_bm - sum_b * sum_m) / denominator
        temp: float = (sum_m - x * sum_b) / n
        return x, temp


    def _init_grid (self,
            mag_induct_vec: float=0.0,
                    temp: float=0.0) -> None:
        """
        +-------------------------+
        |Algorithm A_1:           |
        |Initialization spins grid|
        +-------------------------+
        :return: None
        """
        # Possibility
        p: float

        if temp <= 0.0:
            if mag_induct_vec >= 0:
                p = 1.0
            else:
                p = 0.0
        else: 
            self.keta = self.mu * mag_induct_vec / (self.k * temp)

            if self.keta > 30:
                p = 1.0
            elif self.keta < -30:
                p = 0.0
            else:
                exp_keta: float = np.exp(self.keta)
                exp_keta_1: float = np.exp(-self.keta)
                p = float(exp_keta / (exp_keta_1 + exp_keta))

        rand_matrix = self.rnd.random(size=(self.n, self.n, self.n))
        self.array_s = np.where(rand_matrix < p, 1, -1).astype(np.int8)


    def _total_magnetization(self) -> float:
        """
        +---------------------------+
        |Algorithm A_2:             |
        |Compute total magnetization|
        +---------------------------+
        :return: Float
        """
        return float(np.sum(self.array_s) * self.mu)

    def _step_relaxation(self,
                                   b_field: float=0.0,
                                   temp:float=10.0) -> None:
        """
        +-----------------------------------------------------+
        |Algorithm A_3:                                       |
        |Glauber dynamics (default B=0, in accordance with A4)|
        +-----------------------------------------------------+
        :return:
        """
        n: int = self.n
        total_iters: int = n * n * n * self.number_monte_karlo

        rand_p = self.rnd.random(size=total_iters)
        rand_i = self.rnd.integers(0, self.n, total_iters)
        rand_j = self.rnd.integers(0, self.n, total_iters)
        rand_k = self.rnd.integers(0, self.n, total_iters)

        for step in range(total_iters):
            i: int = rand_i[step]
            j: int = rand_j[step]
            k: int = rand_k[step]
            p_i: float = rand_p[step]
            s_ij = self.array_s[i, j, k]

            neighbors_sum: int = int(
                self.array_s[(i - 1) % n, j, k] + self.array_s[(i + 1) % n, j, k] +
                self.array_s[i, (j - 1) % n, k] + self.array_s[i, (j + 1) % n, k] +
                self.array_s[i, j, (k - 1) % n] + self.array_s[i, j, (k + 1) % n]
            )

            u: float = - self.mu * b_field * s_ij - 0.5 * self.j * s_ij * neighbors_sum
            self.keta = -u / (self.k * temp)

            if self.keta > 60:
                prob = 0.0
            elif self.keta < -60:
                prob = 1.0
            else:
                prob = np.exp(self.keta) / (np.exp(self.keta) + np.exp(-self.keta))

            if p_i < prob:
                self.array_s[i, j] = -s_ij


    def _run_thermodynamics_relaxation(self,
                                       b_field: float,
                                       temp: float) -> float:
        """
        +-----------------------------+
        |Algorithm A_4:               |
        |B = 0                        |
        |Run thermodynamics relaxation|
        +-----------------------------+
        :return: None
        """
        self._step_relaxation(b_field=0.0, temp=temp)
        return self._total_magnetization()


    def _run_paramagnet(self) -> None:
        """
        +----------------------------------------------+
        |Algorithm A_5:                                |
        |Created grid step dt                          |
        |Paramagnet without interactions with neighbors|
        +----------------------------------------------+
        :return: None
        """
        for idx_t, t_i in enumerate(self.array_t):
            for idx_b, b_i in enumerate(self.array_B_mas):
                self._init_grid(mag_induct_vec=float(b_i), temp=float(t_i))
                self.array_M_mas[idx_b] = self._total_magnetization()

            # Compute MMS: M = x * B + temp
            x_i, temp_i = self._mms()
            self.array_x_MMS[idx_t] = x_i
            self.array_temp_MMS[idx_t] = temp_i


    def _run_ferromagnet(self) -> None:
        """
        +------------------------------+
        |Algorithm A_6:                |
        |magnetization of a ferromagnet|
        +------------------------------+
        :return: None
        """
        self._run_thermodynamics_relaxation(b_field=0.0, temp=self.T_min)

        for idx_b, b_i in enumerate(self.array_B_mas):
            self._step_relaxation(b_field=float(b_i), temp=self.T)
            self.array_M_r[idx_b] = self._total_magnetization()


    """
    +------------------------------------------------+
    |GETTING FUNCTIONS:                              |
    |1. Init grid.                                   |
    |2. RUN Paramagnet.                              |
    |3. RUN Ferromagnet.                             |
    |4. Get array_s -> Array[Int8]                   |
    |5. Get Array x_MMS -> Array[Float64]            |
    |6. Get Array temp_MMS -> Array[Float64]         |
    |7. Get Array M_r -> Array[Float64]              |
    |8. Get Total magnificent (M_mas)-> Float[Python]|
    +------------------------------------------------+
    """
    def get_temperature_cycle(self) -> NDArray[np.float64]:
        return self.array_t_cycle

    def get_par_temperature_array(self) -> NDArray[np.float64]:
        return self.array_t

    def step_paramagnet(self) -> None:
        self._run_paramagnet()

    def get_par_arra_x_mms(self) -> NDArray[np.float64]:
        return self.array_x_MMS

    def get_par_array_temp_mms(self) -> NDArray[np.float64]:
        return self.array_temp_MMS

    def get_par_array_m_mas(self) -> NDArray[np.float64]:
        return self.array_M_mas
