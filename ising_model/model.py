import numpy as np
from typing import Tuple
from pathlib import Path
from config import Config
from numpy.typing import NDArray


class CSVRandomExpo:
    def __init__(self, csv_path: Path | str) -> None:
        bits_pair = np.loadtxt(
            csv_path,
            delimiter=",",
            skiprows=1,
            usecols=(1, 6),
            dtype=np.int8
        )

        # Declaration
        n_bytes: int
        self.cursor: int
        self.n_floats: int
        self.bytes_data:NDArray[np.uint8]
        self.floats_data: NDArray[np.float64]

        # Initialization
        xor_bits = bits_pair[:, 0] ^ bits_pair[:, 1]
        n_bytes = len(xor_bits) // 8

        self.bytes_data = np.packbits(xor_bits[:n_bytes * 8])
        self.floats_data = self.bytes_data.astype(np.float64) / 256.0

        self.n_floats = len(self.floats_data)
        self.cursor = 0


    def get_seed(self, num_bytes: int = 8) -> int:
        """
        +---------------------------------------------------------+
        |The first 64 bits (8 bytes) as an integer seed for a PRNG|
        +---------------------------------------------------------+
        :param num_bytes:
        :return:
        """
        return int.from_bytes(self.bytes_data[:num_bytes].tobytes(), byteorder="big")


    def random(self, size: int | Tuple[int, ...]) -> NDArray[np.float64]:
        total: int = int(np.prod(size))
        indices = (np.arange(total) + self.cursor) % self.n_floats
        self.cursor = (self.cursor + total) % self.n_floats
        return self.floats_data[indices].reshape(size)


    def integers(self,
                 low: int, high: int,
                 size: int | Tuple[int, ...]) -> NDArray[np.int64]:
        u = self.random(size)
        return low + np.floor(u * (high - low)).astype(np.int64)


class Model:
    def __init__(self) -> None:
        # Create Object
        self.config = Config()
        self.csv_rng = CSVRandomExpo(self.config.csv_path)
        self.seed = self.csv_rng.get_seed()

        # Consts in Config
        self.q_e: float = Config.q_e
        self.m_e: float = Config.m_e
        self.h: float = self.config.h
        self.k: float = self.config.k
        self.J: float = self.config.J
        self.B: float = self.config.B
        self.n: int = self.config.grid_size
        self.dt: float = self.config.dt
        self.db: float = self.config.db
        self.T_max: float = self.config.T_max
        self.T_min: float = self.config.T_min
        self.number_monte_karlo: int = self.config.number_monte_karlo

        # Born magneton and Keta
        self.mu: float = self.q_e * self.h / (2 * self.m_e)
        self.keta: float = self.mu * self.B / (self.k * self.T_min)

        # Declaration
        self.b_up_1: NDArray[np.float64]
        self.b_up_2: NDArray[np.float64]
        self.b_down: NDArray[np.float64]
        self.array_t: NDArray[np.float64]
        self.array_M_r: NDArray[np.float64]
        self.array_low_t: NDArray[np.float64]
        self.array_B_mas: NDArray[np.float64]
        self.array_M_mas: NDArray[np.float64]
        self.array_x_MMS: NDArray[np.float64]
        self.array_high_t: NDArray[np.float64]
        self.array_B_cycle: NDArray[np.float64]
        self.array_t_cycle: NDArray[np.float64]
        self.array_temp_MMS: NDArray[np.float64]
        self.dict_s: dict[str, NDArray[np.int8]]

        # Initialization
        # Grid parameters
        self.array_t = np.arange(self.T_min, self.T_max + self.dt, self.dt, dtype=np.float64)
        self.array_B_mas = np.arange(0.0, self.B + self.db, self.db, dtype=np.float64)

        # High Temperature  => Low Temperature
        self.array_high_t = np.arange(self.T_min, self.T_max + self.dt, self.dt, dtype=np.float64)
        self.array_low_t = np.arange(self.T_max, self.T_min - self.dt, -self.dt, dtype=np.float64)
        self.array_t_cycle = np.concatenate([self.array_high_t, self.array_low_t])

        # High magnificent vector (B) => Low magnificent vector
        self.b_up_1 = np.arange(0.0, self.B + self.db, self.db, dtype=np.float64)
        self.b_down = np.arange(self.B - self.db, -self.B - self.db, -self.db, dtype=np.float64)
        self.b_up_2 = np.arange(-self.B + self.db, self.B + self.db, self.db, dtype=np.float64)
        self.array_B_cycle = np.concatenate([self.b_up_1, self.b_down, self.b_up_2])

        # Points array
        self.n_temp: int = len(self.array_t)
        self.n_b_vec: int = len(self.array_B_mas)
        self.array_M_r = np.zeros(self.n_b_vec, dtype=np.float64)
        self.array_M_mas = np.zeros(self.n_b_vec, dtype=np.float64)
        self.array_x_MMS = np.zeros(self.n_temp, dtype=np.float64)
        self.array_temp_MMS = np.zeros(self.n_temp, dtype=np.float64)

        # Sources random digit and Dict spins array
        self.rng_sources = {
            "prng": np.random.default_rng(),
            "trng_xor": self.csv_rng,
            "seeded_prng": np.random.default_rng(self.seed)
        }
        self.dict_s = {
            src: np.zeros((self.n, self.n, self.n), dtype=np.int8)
            for src in self.rng_sources
        }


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
                    temp: float=0.0,
                    source: str="prng") -> None:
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

        rng = self.rng_sources[source]
        rand_matrix = rng.random(size=(self.n, self.n, self.n))
        self.dict_s[source] = np.where(rand_matrix < p, 1, -1).astype(np.int8)


    def _total_magnetization(self, source: str="prng") -> float:
        """
        +---------------------------+
        |Algorithm A_2:             |
        |Compute total magnetization|
        +---------------------------+
        :return: Float
        """
        return float(np.sum(self.dict_s[source]) * self.mu)


    def _step_relaxation(self,
                         b_field: float=0.0,
                         temp:float=10.0,
                         source: str="prng") -> None:
        """
        +-----------------------------------------------------+
        |Algorithm A_3:                                       |
        |Glauber dynamics (default B=0, in accordance with A4)|
        +-----------------------------------------------------+
        :return:
        """
        prob: float
        delta_e: float
        exponent: float

        n: int = self.n
        total_items: int = n * n * n * self.number_monte_karlo

        rng = self.rng_sources[source]
        s = self.dict_s[source]

        rand_p = rng.random(size=total_items)
        rand_i = rng.integers(0, self.n, total_items)
        rand_j = rng.integers(0, self.n, total_items)
        rand_k = rng.integers(0, self.n, total_items)

        for step in range(total_items):
            i: int = rand_i[step]
            j: int = rand_j[step]
            k: int = rand_k[step]
            p_i: float = rand_p[step]
            s_ij = s[i, j, k]

            neighbors_sum: int = int(
                s[(i - 1) % n, j, k] + s[(i + 1) % n, j, k] +
                s[i, (j - 1) % n, k] + s[i, (j + 1) % n, k] +
                s[i, j, (k - 1) % n] + s[i, j, (k + 1) % n]
            )

            if temp <= 0:
                delta_e = 2.0 * s_ij * (self.mu * b_field + self.J * neighbors_sum)
                if delta_e < 0.0:
                    prob = 1.0
                else:
                    prob = 0.0
            else:
                delta_e = 2.0 * s_ij * (self.mu * b_field + self.J * neighbors_sum)
                exponent = delta_e / (self.k * temp)

                if exponent > 60.0:
                    prob = 0.0
                elif exponent < -60.0:
                    prob = 1.0
                else:
                    prob = 1.0 / (1.0 + np.exp(exponent))

            if p_i < prob:
                s[i, j, k] = -s_ij


    def _run_thermodynamics_relaxation(self,
                                       b_field: float,
                                       temp: float,
                                       source:str="prng") -> float:
        """
        +-----------------------------+
        |Algorithm A_4:               |
        |B = 0                        |
        |Run thermodynamics relaxation|
        +-----------------------------+
        :return: None
        """
        self._step_relaxation(b_field=b_field, temp=temp, source=source)
        return self._total_magnetization(source=source)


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


    def _run_ferromagnet(self, temp: float) -> None:
        """
        +------------------------------+
        |Algorithm A_6:                |
        |magnetization of a ferromagnet|
        +------------------------------+
        :return: None
        """
        self._init_grid(mag_induct_vec=0.0, temp=temp)
        self._run_thermodynamics_relaxation(b_field=0.0, temp=temp)

        for idx_b, b_i in enumerate(self.array_B_mas):
            self._step_relaxation(b_field=float(b_i), temp=temp)
            self.array_M_r[idx_b] = self._total_magnetization()


    """
    +--------------------------------------------------------+
    |GETTING FUNCTIONS:                                      |
    |1. Get array s.                                         |
    |2. Init grid.                                           |
    |3. Get temperature cycle -> NDArray[float64].           |
    |4. Get paramagnet temperature array -> NDArray[float64].|
    |5. Total paramagnet -> None.                            |
    |6. Total ferromagnet -> None.                           |
    |7. Step ferromagnet -> None.                            |
    |8. Step paramagnet -> None.                             |
    |9. Get paramagnet array x_MMS -> NDArray[float64].      |
    |10. Get paramagnet array temp_MMS -> NDArray[float64].  |
    |11. Get paramagnet array m_MMS -> NDArray[float64].     |
    +--------------------------------------------------------+
    """
    def get_array_s(self, source: str="prng") -> NDArray[np.int8]:
        return self.dict_s[source]

    def init_grid(self,
                  mag_induct_vec: float,
                  temp: float,
                  source: str="prng") -> None:
        self._init_grid(
            mag_induct_vec=mag_induct_vec,
            temp=temp,
            source=source
        )

    def get_temperature_cycle(self) -> NDArray[np.float64]:
        return self.array_t_cycle

    def get_par_temperature_array(self) -> NDArray[np.float64]:
        return self.array_t

    def total_paramagnet(self) -> None:
        self._run_paramagnet()

    def get_b_cycle(self) -> NDArray[np.float64]:
        return self.array_B_cycle

    def total_ferromagnet(self, temp: float) -> None:
        self._run_ferromagnet(temp)

    def get_fer_array_m_r(self) -> NDArray[np.float64]:
        return self.array_M_r

    def get_array_b_mas(self) -> NDArray[np.float64]:
        return self.array_B_mas

    def step_ferromagnet(self,
                         b_field: float,
                         temp: float,
                         source: str="prng") -> float:
        self._run_thermodynamics_relaxation(
            b_field=b_field,
            temp=temp,
            source=source
        )
        return self._total_magnetization(source=source)

    def step_paramagnet(self,
                        idx_t: int,
                        temp: float,
                        source: str="prng") -> Tuple[float, float, float]:
        x_i: float = 0.0
        temp_i: float = 0.0

        for idx_b, b_i in enumerate(self.array_B_mas):
            self._init_grid(
                mag_induct_vec=float(b_i),
                temp=float(temp),
                source=source
            )
            self.array_M_mas[idx_b] = self._total_magnetization(
                source=source
            )

        x_i, temp_i = self._mms()
        self.array_x_MMS[idx_t] = x_i
        self.array_temp_MMS[idx_t] = temp_i
        return float(self.array_M_mas[-1]), x_i, temp_i

    def get_par_array_x_mms(self) -> NDArray[np.float64]:
        return self.array_x_MMS

    def get_par_array_temp_mms(self) -> NDArray[np.float64]:
        return self.array_temp_MMS

    def get_par_array_m_mas(self) -> NDArray[np.float64]:
        return self.array_M_mas
