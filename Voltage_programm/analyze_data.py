import numpy as np
import pandas as pd

from pathlib import Path
from config import Config
from numpy.typing import NDArray
from matplotlib import pyplot as plt

class DataReaderANDPlotsCreate:
    # Filters settings (current in mA, power in mW)
    MEDIAN_WINDOW: int = 31          # odd number of points
    KALMAN_R: float | None = None    # measurement noise variance (None -> estimate from data)
    KALMAN_Q: float | None = None    # process noise variance per point (None -> estimate)
    # tuned on VAH_15: R ~ 6.7e-5 mA^2 (sd 8.2 uA), Q ~ 3.7e-7 mA^2 (sd 0.61 uA)

    # Least squares settings
    V_T: float = 0.02585             # thermal voltage kT/q at ~27 C, V
    FW_FIT_I_MIN: float = 0.1        # mA, forward exponential region for Shockley fit
    FW_FIT_I_MAX: float = 5.0        # mA
    RV_FIT_U_MAX: float = -1.0       # V, reverse linear fit uses U_out < this
    FW_FIT_R2_MIN: float = 0.99      # below this the Shockley model does not fit (e.g. resistor)

    # Baseline settings
    BASELINE_REJECT: float = 2.0     # runs farther than this from the median (in robust SD) are rejected
    MAD_FLOOR_MA: float = 1e-4       # 0.1 uA, lower limit for robust SD (avoids division by ~0)

    # Declaration
    grid_fw: NDArray[np.float64]
    grid_rv: NDArray[np.float64]
    base_fw_mean: NDArray[np.float64]
    base_fw_sd: NDArray[np.float64]
    base_rv_mean: NDArray[np.float64]
    base_rv_sd: NDArray[np.float64]

    tuple_files: tuple[Path, ...]
    list_data_names: list[str]
    list_data_forward: list[NDArray[np.float64]]
    list_data_reverse: list[NDArray[np.float64]]
    list_consts_forward: list[NDArray[np.float64]]
    list_consts_reverse: list[NDArray[np.float64]]
    list_const_names: list[str]
    const_keep: NDArray[np.bool_]
    const_dist: NDArray[np.float64]
    const_fw_grid: NDArray[np.float64]
    const_rv_grid: NDArray[np.float64]
    list_corr_forward: list[NDArray[np.float64]]
    list_corr_reverse: list[NDArray[np.float64]]

    list_median_reverse: list[NDArray[np.float64]]
    list_kalman_reverse: list[NDArray[np.float64]]
    list_kalman_raw_reverse: list[NDArray[np.float64]]
    list_p_in: list[NDArray[np.float64]]
    list_kalman_p_in: list[NDArray[np.float64]]

    list_fit_forward: list[dict]
    list_fit_reverse: list[dict]
    list_fit_p_in: list[dict]

    def __init__(self) -> None:
        self.config = Config()
        self.data_dir: Path = self.config.data_dir
        self.output_dir: Path = self.config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialization
        self.tuple_files = ()
        self.list_data_names = []
        self.list_data_forward = []
        self.list_data_reverse = []
        self.list_consts_forward = []
        self.list_consts_reverse = []
        self.list_const_names = []
        self.list_corr_forward = []
        self.list_corr_reverse = []

        self.list_median_reverse = []
        self.list_kalman_reverse = []
        self.list_kalman_raw_reverse = []
        self.list_p_in = []
        self.list_kalman_p_in = []

        self.list_fit_forward = []
        self.list_fit_reverse = []
        self.list_fit_p_in = []

        self.grid_fw = np.array([])
        self.grid_rv = np.array([])
        self.base_fw_mean = np.array([])
        self.base_fw_sd = np.array([])
        self.base_rv_mean = np.array([])
        self.base_rv_sd = np.array([])

        self.const_keep = np.array([], dtype=bool)
        self.const_dist = np.array([])
        self.const_fw_grid = np.array([])
        self.const_rv_grid = np.array([])


    def _find_files(self) -> None:
        # only VAH_*.csv, sorted by number (VAH_2 before VAH_10)
        list_files = [p for p in self.data_dir.glob("VAH_*.csv") if p.is_file()]
        list_files.sort(key=lambda p: int(p.stem.split("_")[1]))
        self.tuple_files = tuple(list_files)


    def _is_baseline_fw(self, fw, i_max_mA=0.5, u_min_V=15) -> bool:
        return fw[:, 3].max() < i_max_mA and fw[:, 1].max() > u_min_V


    def _write_data(self) -> None:
        for p in self.tuple_files:
            df = pd.read_csv(p, skipinitialspace=True)
            df.columns = df.columns.str.strip()

            cols = ["U_in", "U_out", "I_in", "I_out"]
            fw = df.loc[df.Event == "FORWARD", cols].to_numpy(dtype=np.float64)
            rv = df.loc[df.Event == "REVERSE", cols].to_numpy(dtype=np.float64)

            if (self._is_baseline_fw(fw)):
                self.list_consts_forward.append(fw)
                self.list_consts_reverse.append(rv)
                self.list_const_names.append(p.stem)
            else:
                self.list_data_forward.append(fw)
                self.list_data_reverse.append(rv)
                self.list_data_names.append(p.stem)


    @staticmethod
    def _to_grid(arr: NDArray, grid: NDArray, step: float = 0.1) -> NDArray:
        U, I = arr[:, 1], arr[:, 3]
        bins = np.round(U / step) * step
        s = pd.Series(I).groupby(bins).median()
        return np.interp(grid, s.index.to_numpy(), s.to_numpy())


    def _compute_baseline(self) -> None:
        self.grid_fw = np.round(np.arange(0, 19.21, 0.1), 2)
        self.grid_rv = np.round(np.arange(-19.2, 0.001, 0.1), 2)

        fw = np.array([self._to_grid(a, self.grid_fw) for a in self.list_consts_forward])
        rv = np.array([self._to_grid(a, self.grid_rv) for a in self.list_consts_reverse])

        # 1. robust centre of all runs (reverse branch is the sensitive one)
        rv_med, rv_mad = self._median_mad(rv)

        # 2. how far each run is from the median, in units of robust SD
        self.const_dist = np.median(np.abs(rv - rv_med) / rv_mad, axis=1)
        self.const_keep = self.const_dist < self.BASELINE_REJECT
        if self.const_keep.sum() < 2:                 # safety: never throw away almost everything
            print("  warning: too many baselines rejected, using all of them")
            self.const_keep[:] = True

        for name, d, keep in zip(self.list_const_names, self.const_dist, self.const_keep):
            print(f"  baseline {name}: distance {d:.2f} -> {'ok' if keep else 'REJECTED'}")

        # 3. final baseline from the kept runs only: median and robust SD
        self.const_fw_grid, self.const_rv_grid = fw[self.const_keep], rv[self.const_keep]
        self.base_fw_mean, self.base_fw_sd = self._median_mad(self.const_fw_grid)
        self.base_rv_mean, self.base_rv_sd = self._median_mad(self.const_rv_grid)


    def _median_mad(self, curves: NDArray) -> tuple[NDArray, NDArray]:
        # median over runs and robust SD = 1.4826 * MAD (equals SD for normal noise)
        med = np.median(curves, axis=0)
        mad = 1.4826 * np.median(np.abs(curves - med), axis=0)
        return med, np.maximum(mad, self.MAD_FLOOR_MA)


    def _subtract_baseline(self) -> None:
        for fw, rv in zip(self.list_data_forward, self.list_data_reverse):
            fw_c, rv_c = fw.copy(), rv.copy()
            fw_c[:, 3] -= np.interp(fw[:, 1], self.grid_fw, self.base_fw_mean)
            rv_c[:, 3] -= np.interp(rv[:, 1], self.grid_rv, self.base_rv_mean)
            self.list_corr_forward.append(fw_c)
            self.list_corr_reverse.append(rv_c)


    # ---------------- Filters ----------------

    @staticmethod
    def _median_filter(z: NDArray, window: int) -> NDArray:
        # sliding median: each point -> median of `window` neighbours (spikes removed)
        return pd.Series(z).rolling(window, center=True, min_periods=1).median().to_numpy()


    @staticmethod
    def _estimate_kalman_params(z: NDArray, window: int) -> tuple[float, float]:
        # R: how far points jump around the slow trend (measurement noise)
        # Q: how much the slow trend itself changes from one point to the next
        trend = pd.Series(z).rolling(window, center=True, min_periods=1).median().to_numpy()
        R = float(np.var(z - trend))
        Q = float(np.var(np.diff(trend)))
        return Q, R


    @staticmethod
    def _kalman_filter(z: NDArray, Q: float, R: float, smooth: bool = True) -> NDArray:
        # 1D Kalman, model: x_k = x_{k-1} + w (var Q),  z_k = x_k + v (var R)
        n = len(z)
        x_f, P_f = np.empty(n), np.empty(n)      # after correction
        x_p, P_p = np.empty(n), np.empty(n)      # prediction
        x, P = z[0], R

        for k in range(n):
            # predict
            x_p[k], P_p[k] = x, P + Q
            # correct
            K = P_p[k] / (P_p[k] + R)            # Kalman gain, 0..1
            x = x_p[k] + K * (z[k] - x_p[k])
            P = (1 - K) * P_p[k]
            x_f[k], P_f[k] = x, P

        if not smooth:
            return x_f

        # backward pass (Rauch-Tung-Striebel): removes the lag of the forward filter
        x_s = x_f.copy()
        for k in range(n - 2, -1, -1):
            C = P_f[k] / P_p[k + 1]
            x_s[k] = x_f[k] + C * (x_s[k + 1] - x_p[k + 1])
        return x_s


    def _kalman_auto(self, z: NDArray) -> NDArray:
        Q, R = self._estimate_kalman_params(z, self.MEDIAN_WINDOW)
        if self.KALMAN_Q is not None: Q = self.KALMAN_Q
        if self.KALMAN_R is not None: R = self.KALMAN_R
        return self._kalman_filter(z, Q, R)


    def _apply_filters(self) -> None:
        for fw_r, rv_r, rv_c in zip(self.list_data_forward,
                                    self.list_data_reverse, self.list_corr_reverse):
            # reverse current
            z = rv_c[:, 3]                                   # sweep order, mA
            Q, R = self._estimate_kalman_params(z, self.MEDIAN_WINDOW)
            if self.KALMAN_Q is not None: Q = self.KALMAN_Q
            if self.KALMAN_R is not None: R = self.KALMAN_R

            self.list_median_reverse.append(self._median_filter(z, self.MEDIAN_WINDOW))
            self.list_kalman_reverse.append(self._kalman_filter(z, Q, R))
            self.list_kalman_raw_reverse.append(self._kalman_filter(rv_r[:, 3], Q, R))

            # power consumption over the whole run (own Q and R, in mW)
            all_data = np.vstack((fw_r, rv_r))
            p_in = all_data[:, 0] * all_data[:, 2]           # U_in * I_in, mW
            self.list_p_in.append(p_in)
            self.list_kalman_p_in.append(self._kalman_auto(p_in))


    # ---------------- Least squares ----------------

    @staticmethod
    def _least_squares(x: NDArray, y: NDArray, deg: int = 1) -> tuple[NDArray, float]:
        # solve  A @ c = y  in the least squares sense, A = [x^deg ... x 1]
        A = np.vander(x, deg + 1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        y_fit = A @ coef
        ss_res = np.sum((y - y_fit) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        return coef, float(r2)


    def _apply_least_squares(self) -> None:
        for name, fw_c, rv_c, rv_k, p_in, p_k in zip(
            self.list_data_names, self.list_corr_forward, self.list_corr_reverse,
            self.list_kalman_reverse, self.list_p_in, self.list_kalman_p_in
        ):
            # 1. Forward: Shockley  ln(I) = ln(Is) + U / (n*Vt)  -> straight line in (U, lnI)
            U, I = fw_c[:, 1], fw_c[:, 3]
            m = (I > self.FW_FIT_I_MIN) & (I < self.FW_FIT_I_MAX)
            fit_fw: dict = {"ok": False}
            if m.sum() >= 3:
                (k, b), r2 = self._least_squares(U[m], np.log(I[m]), 1)
                if r2 > self.FW_FIT_R2_MIN:           # model fits -> it is a diode
                    fit_fw = {"ok": True, "n": 1 / (k * self.V_T), "Is_mA": np.exp(b),
                              "k": k, "b": b, "r2": r2,
                              "U_min": U[m].min(), "U_max": U[m].max()}
                else:
                    fit_fw = {"ok": False, "r2": r2}
            self.list_fit_forward.append(fit_fw)

            # 2. Reverse: straight line I = G*U + I0 on Kalman-filtered corrected current
            U_rv = rv_c[:, 1]
            m = U_rv < self.RV_FIT_U_MAX
            (G, I0), r2 = self._least_squares(U_rv[m], rv_k[m], 1)
            fit_rv = {"G_mA_per_V": G, "I0_mA": I0, "r2": r2,
                      "R_kOhm": (1 / G) if G != 0 else np.inf}   # mA/V -> kOhm
            self.list_fit_reverse.append(fit_rv)

            # 3. Power: linear trend over point number on Kalman-filtered P_in
            idx = np.arange(len(p_k), dtype=np.float64)
            (kp, bp), r2 = self._least_squares(idx, p_k, 1)
            fit_p = {"slope_mW_per_point": kp, "p0_mW": bp, "r2": r2,
                     "drift_mW": kp * (len(p_k) - 1)}
            self.list_fit_p_in.append(fit_p)

            # report
            if fit_fw["ok"]:
                print(f"{name}: forward n = {fit_fw['n']:.2f}, Is = {fit_fw['Is_mA']:.2e} mA, "
                      f"R2 = {fit_fw['r2']:.4f}")
            elif "r2" in fit_fw:
                print(f"{name}: forward is not a diode (Shockley R2 = {fit_fw['r2']:.3f}), fit skipped")
            else:
                print(f"{name}: forward fit skipped (no points in {self.FW_FIT_I_MIN}-{self.FW_FIT_I_MAX} mA)")
            print(f"{'':{len(name)}}  reverse G = {G*1000:.3f} uA/V, I0 = {I0*1000:.2f} uA, "
                  f"R2 = {fit_rv['r2']:.3f}")
            print(f"{'':{len(name)}}  P_in drift = {fit_p['drift_mW']:.0f} mW over run, "
                  f"R2 = {fit_p['r2']:.3f}")


    # ---------------- Plots ----------------

    def _create_baseline_plot(self) -> None:
        title_names: tuple[str, ...] = ("Baseline forward", "Baseline reverse")
        grids: tuple[NDArray[np.float64], ...] = (self.grid_fw, self.grid_rv)
        means: tuple[NDArray[np.float64], ...] = (self.base_fw_mean, self.base_rv_mean)
        sds: tuple[NDArray[np.float64], ...] = (self.base_fw_sd, self.base_rv_sd)
        kept: tuple[NDArray[np.float64], ...] = (self.const_fw_grid, self.const_rv_grid)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")

        for axe_i, title_name_i, grid_i, mean_i, sd_i, kept_i in zip(
            axes, title_names, grids, means, sds, kept
        ):
            # every kept run as a thin grey line
            for curve in kept_i:
                axe_i.plot(grid_i, curve * 1000, color="0.7", lw=0.6)
            axe_i.plot([], [], color="0.7", lw=0.6, label="single runs")   # legend entry

            m_uA, s_uA = mean_i * 1000, sd_i * 1000          # mA -> uA
            axe_i.plot(grid_i, m_uA, color="black", lw=1.5, label="median")
            axe_i.fill_between(grid_i, m_uA - s_uA, m_uA + s_uA,
                               color="tab:blue", alpha=0.3, label="± robust SD")
            axe_i.axhline(0, color="gray", lw=0.6)
            axe_i.set_title(title_name_i, fontsize=18, fontweight="bold")
            axe_i.set_xlabel("U_out (V)", fontsize=16)
            axe_i.set_ylabel("I_out (uA)", fontsize=16)
            axe_i.grid(True, alpha=0.3)
            axe_i.legend(fontsize=12)

        fig.suptitle(f"Instrument baseline ({self.const_keep.sum()} of "
                     f"{len(self.const_keep)} runs used)",
                     fontsize=20, fontweight="bold")
        fig.savefig(self.output_dir / "baseline.png", dpi=200)
        plt.close(fig)


    def _create_baseline_runs_plot(self) -> None:
        # all baseline runs (reverse) with names: rejected ones in red
        rv_all = np.array([self._to_grid(a, self.grid_rv) for a in self.list_consts_reverse])

        fig, axe = plt.subplots(figsize=(12, 7), layout="constrained")
        for name, curve, keep, d in zip(self.list_const_names, rv_all,
                                        self.const_keep, self.const_dist):
            axe.plot(self.grid_rv, curve * 1000,
                     color="tab:blue" if keep else "red",
                     lw=0.8 if keep else 1.8,
                     label=f"{name} (d = {d:.1f}){'' if keep else ' REJECTED'}")
        axe.plot(self.grid_rv, self.base_rv_mean * 1000, color="black", lw=2.5, label="median")
        axe.axhline(0, color="gray", lw=0.6)
        axe.set_title("Baseline reverse: all runs", fontsize=18, fontweight="bold")
        axe.set_xlabel("U_out (V)", fontsize=16)
        axe.set_ylabel("I_out (uA)", fontsize=16)
        axe.grid(True, alpha=0.3)
        axe.legend(fontsize=9, ncols=2)
        fig.savefig(self.output_dir / "baseline_runs.png", dpi=200)
        plt.close(fig)


    def _create_plots(self, index: int) -> None:
        title_names: tuple[str, ...] = (
            "Forward", "Reverse", "Forward vs Reverse", "Consumption"
        )
        x_label_names: tuple[str, ...] = (
            "U_out (V)", "U_out (V)", "U_out (V)", "Point number"
        )
        y_label_names: tuple[str, ...] = (
            "I_out (mA)", "I_out (uA)", "I_out (mA)", "P_in (mW)"
        )

        name: str = self.list_data_names[index]
        fw_raw: NDArray[np.float64] = self.list_data_forward[index]
        rv_raw: NDArray[np.float64] = self.list_data_reverse[index]
        fw_corr: NDArray[np.float64] = self.list_corr_forward[index]
        rv_corr: NDArray[np.float64] = self.list_corr_reverse[index]
        rv_median: NDArray[np.float64] = self.list_median_reverse[index]
        rv_kalman: NDArray[np.float64] = self.list_kalman_reverse[index]
        rv_kalman_raw: NDArray[np.float64] = self.list_kalman_raw_reverse[index]
        p_in: NDArray[np.float64] = self.list_p_in[index]
        p_kalman: NDArray[np.float64] = self.list_kalman_p_in[index]
        fit_fw: dict = self.list_fit_forward[index]
        fit_rv: dict = self.list_fit_reverse[index]
        fit_p: dict = self.list_fit_p_in[index]

        fig, axes = plt.subplots(
            2, 2, figsize=(14, 12), layout="constrained"
        )
        axe_1 = axes[0, 0]
        axe_2 = axes[0, 1]
        axe_3 = axes[1, 0]
        axe_4 = axes[1, 1]
        axes_itr = [axe_1, axe_2, axe_3, axe_4]

        for axe_i, title_name_i, x_label_i, y_label_i in zip(
            axes_itr, title_names, x_label_names, y_label_names
        ):
            axe_i.set_title(title_name_i, fontsize=18, fontweight="bold")
            axe_i.set_xlabel(x_label_i, fontsize=16)
            axe_i.set_ylabel(y_label_i, fontsize=16)
            axe_i.grid(True, alpha=0.3)

        # 1. Forward + Shockley least squares fit
        axe_1.plot(fw_corr[:, 1], fw_corr[:, 3],
                   marker="o", markersize=6, markerfacecolor="white",
                   linewidth=3, color="blue", label="measured")
        if fit_fw["ok"]:
            u_fit = np.linspace(fw_corr[:, 1].min(), fw_corr[:, 1].max(), 200)
            i_fit = np.exp(fit_fw["b"] + fit_fw["k"] * u_fit)
            i_fit[i_fit > 1.2 * fw_corr[:, 3].max()] = np.nan      # do not run off the plot
            axe_1.plot(u_fit, i_fit, color="red", linestyle="--", linewidth=2,
                       label=f"LSQ Shockley: n = {fit_fw['n']:.2f}, "
                             f"Is = {fit_fw['Is_mA']:.1e} mA, R² = {fit_fw['r2']:.3f}")
            axe_1.axvspan(fit_fw["U_min"], fit_fw["U_max"], color="red", alpha=0.07,
                          label="fit region")

        # 2. Reverse: raw, corrected, median, Kalman, LSQ line (uA)
        axe_2.plot(rv_raw[:, 1], rv_raw[:, 3] * 1000,
                   marker=".", markersize=2, linestyle="none",
                   color="0.6", label="raw")
        axe_2.plot(rv_raw[:, 1], rv_kalman_raw * 1000,
                   color="black", linewidth=2, label="raw, Kalman")
        axe_2.plot(rv_corr[:, 1], rv_corr[:, 3] * 1000,
                   marker=".", markersize=2, linestyle="none",
                   color="orange", alpha=0.5, label="baseline subtracted")
        axe_2.plot(rv_corr[:, 1], rv_median * 1000,
                   color="saddlebrown", linewidth=1.5,
                   label=f"median ({self.MEDIAN_WINDOW} points)")
        axe_2.plot(rv_corr[:, 1], rv_kalman * 1000,
                   color="tab:blue", linewidth=2, label="Kalman (RTS)")
        u_line = np.array([rv_corr[:, 1].min(), self.RV_FIT_U_MAX])
        axe_2.plot(u_line, (fit_rv["G_mA_per_V"] * u_line + fit_rv["I0_mA"]) * 1000,
                   color="red", linestyle="--", linewidth=2,
                   label=f"LSQ: {fit_rv['G_mA_per_V']*1000:.2f} uA/V, R² = {fit_rv['r2']:.2f}")
        axe_2.axhline(0, color="black", linewidth=0.6)

        # 3. Forward vs Reverse
        axe_3.plot(rv_corr[:, 1], rv_corr[:, 3],
                   marker=".", markersize=2, linestyle="none",
                   color="orange", label="reverse")
        axe_3.plot(rv_corr[:, 1], rv_kalman,
                   color="tab:blue", linewidth=2, label="reverse, Kalman")
        axe_3.plot(fw_corr[:, 1], fw_corr[:, 3],
                   marker="o", markersize=3,
                   linewidth=2, color="blue",
                   label="forward")
        axe_3.axhline(0, color="black", lw=0.6)
        axe_3.axvline(0, color="black", lw=0.6)

        # 4. Power consumption: raw, Kalman, LSQ trend
        idx = np.arange(len(p_in))
        axe_4.plot(idx, p_in, lw=0.6, color="tab:green", alpha=0.5, label="raw")
        axe_4.plot(idx, p_kalman, lw=2, color="darkgreen", label="Kalman (RTS)")
        axe_4.plot(idx, fit_p["slope_mW_per_point"] * idx + fit_p["p0_mW"],
                   color="red", linestyle="--", linewidth=2,
                   label=f"LSQ: drift {fit_p['drift_mW']:.0f} mW, R² = {fit_p['r2']:.2f}")
        axe_4.axvline(len(fw_raw), color="gray", ls=":", lw=1, label="forward -> reverse")

        axe_1.legend(fontsize=11)
        axe_2.legend(fontsize=10, markerscale=4, ncols=2)
        axe_3.legend(fontsize=12)
        axe_4.legend(fontsize=12)

        fig.suptitle(name, fontsize=20, fontweight="bold")
        fig.savefig(self.output_dir / f"{name}_4panels.png", dpi=200)
        plt.close(fig)


    def _save_fit_table(self) -> None:
        rows = []
        for name, f, r, p in zip(self.list_data_names, self.list_fit_forward,
                                 self.list_fit_reverse, self.list_fit_p_in):
            rows.append({
                "name": name,
                "n": f.get("n", np.nan),
                "Is_mA": f.get("Is_mA", np.nan),
                "R2_forward": f.get("r2", np.nan),
                "G_rev_uA_per_V": r["G_mA_per_V"] * 1000,
                "I0_rev_uA": r["I0_mA"] * 1000,
                "R2_reverse": r["r2"],
                "P_in_drift_mW": p["drift_mW"],
                "R2_power": p["r2"],
            })
        pd.DataFrame(rows).to_csv(self.output_dir / "fit_results.csv", index=False)


    def run_analyze(self) -> None:
        self._find_files()
        self._write_data()

        print(f"Consts: {len(self.list_consts_forward)}")
        print(f"Samples: {len(self.list_data_names)}")

        self._compute_baseline()
        self._subtract_baseline()
        self._apply_filters()
        self._apply_least_squares()

        self._create_baseline_plot()
        self._create_baseline_runs_plot()
        for index in range(len(self.list_data_names)):
            self._create_plots(index)
        self._save_fit_table()