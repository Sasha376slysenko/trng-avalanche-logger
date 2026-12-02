#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Аналіз живлення генераторних модулів і мережевого журналу 220 В.

Запуск:
    python src/power_analysis.py --trng data/TRNG_00.CSV --log data/LOG_00.CSV --out results_power \
        --label "автономне живлення, гальванічна розв'язка"

Вхід:
    TRNG_00.CSV : time_ms, m1_*, m2_*, V1, I1, V2, I2   (V, I — напруга й струм живлення кожного модуля)
    LOG_00.CSV  : time_ms, voltage_rms_V, freq_Hz, pulse_us, event   (моніторинг мережі 220 В)

Що рахується:
  A) V і I живлення модулів: рівні, роздільність, стабільність у часі;
  B) періодичні епізоди підвищеного струму та зв'язок їхніх фронтів із викидами в кодах АЦП;
  C) мережа 220 В: напруга, частота, ширина імпульсу, спектр;
  D) зіставлення мережі з характеристиками генераторів (кореляція змін по блоках).

Припущення D: обидва файли записані за одним годинником (time_ms збігається за початком відліку).
Скрипт це не доводить, лише використовує; тривалості записів збігаються з точністю до ≈10 с.
Результати: графіки 09–12, power_metrics.json, summary_power.md.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import welch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import trng_analysis as ta  # той самий критерій викидів, що й в основному аналізі

plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False})

MODS = {"m1": "NG_1", "m2": "NG_2"}
COL = {"m1": "#0072B2", "m2": "#D55E00"}
TOL_S = 2.5          # допуск збігу викиду з фронтом струму, с (канали зчитуються асинхронно)
EP_THR_MA = 0.5      # епізод: струм вище медіани більш ніж на цю величину, мА
CORR_BLOCK_S = 60    # блок для кореляцій з мережею, с
MAX_LAG_BLOCKS = 5   # перевірка зсуву годинників між файлами: ±5 блоків (±5 хв)


def quantum(x):
    u = np.unique(np.round(np.asarray(x, dtype=float), 6))
    return float(np.diff(u).min()) if len(u) > 1 else float("nan")


def bimodal(x, bins=60):
    """Два помітні піки в гістограмі з провалом між ними -> [x1, x2], інакше None."""
    h, e = np.histogram(x, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    hs = np.convolve(h, np.ones(3) / 3, mode="same")
    i1 = int(np.argmax(hs))
    far = np.abs(np.arange(bins) - i1) >= bins // 6
    if not far.any():
        return None
    i2 = int(np.argmax(np.where(far, hs, -1)))
    lo, hi = sorted((i1, i2))
    valley = hs[lo:hi + 1].min()
    if hs[i2] > 0.5 * hs[i1] and valley < 0.4 * min(hs[i1], hs[i2]):
        return [float(c[lo]), float(c[hi])]
    return None


def episodes(t, cur, thr_ma=EP_THR_MA):
    """Інтервали, де струм вищий за медіану більш ніж на thr_ma. Повертає (початки, кінці) у секундах."""
    base = np.median(cur)
    hi = (cur > base + thr_ma / 1000).astype(int)
    ch = np.diff(np.r_[0, hi, 0])
    st, en = np.where(ch == 1)[0], np.where(ch == -1)[0] - 1
    return t[st], t[en]


def near_share(times, event_times, tol):
    """Частка моментів times, біля яких (±tol) є подія."""
    j = np.clip(np.searchsorted(event_times, times), 1, len(event_times) - 1)
    return float((np.minimum(abs(event_times[j] - times), abs(event_times[j - 1] - times)) <= tol).mean())


def nearest_sign(times, event_times, event_sign, tol):
    j = np.clip(np.searchsorted(event_times, times), 1, len(event_times) - 1)
    k = np.where(abs(event_times[j] - times) < abs(event_times[j - 1] - times), j, j - 1)
    ok = abs(event_times[k] - times) <= tol
    s = event_sign[k][ok]
    return int((s > 0).sum()), int((s < 0).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trng", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", default="results_power")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    suffix = f"  [{args.label}]" if args.label else ""
    P = lambda n: os.path.join(args.out, n)

    raw = pd.read_csv(args.trng)
    lg = pd.read_csv(args.log)
    t = (raw["time_ms"].to_numpy() - raw["time_ms"].iloc[0]) / 1000.0           # с від початку TRNG
    th = t / 3600.0
    M = {"label": args.label, "trng_file": os.path.basename(args.trng), "log_file": os.path.basename(args.log),
         "n_trng": int(len(raw)), "n_log": int(len(lg)), "duration_h": float(t[-1] / 3600), "modules": {}}

    # ======================================================= A) V, I живлення
    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    blk = 2000
    nb = len(raw) // blk
    for j, (m, name) in enumerate(MODS.items()):
        n = m[1:]
        V, I = raw[f"V{n}"].to_numpy(), raw[f"I{n}"].to_numpy() * 1000       # мА
        qv, qi = quantum(V), quantum(I)
        Vl = pd.Series(np.round(V, 4)).value_counts(normalize=True).sort_index()
        Vl = Vl[Vl >= 1e-4]
        Il = pd.Series(np.round(I, 3)).value_counts(normalize=True).sort_index()
        base_i = float(np.median(I))
        chg = np.where(np.abs(V - np.median(V)) > qv / 2)[0]
        M["modules"][m] = dict(V_first_change_h=float(th[chg[0]]) if len(chg) else None,
                               V_changed_share=float(len(chg) / len(V)), V_spread_mV=float((V.max() - V.min()) * 1000),name=name, V_mean=float(V.mean()), V_std=float(V.std(ddof=1)), V_min=float(V.min()),
                               V_max=float(V.max()), V_quantum=qv, V_levels={f"{k:.2f}": float(v) for k, v in Vl.items()},
                               I_median_mA=base_i, I_mean_mA=float(I.mean()), I_max_mA=float(I.max()), I_quantum_mA=qi,
                               I_levels_mA={f"{k:.0f}": float(v) for k, v in Il.items()},
                               I_elevated_share=float((I > base_i + EP_THR_MA).mean()))
        tt = th[: nb * blk].reshape(nb, blk)[:, blk // 2]
        ax = axes[0, j]
        ax.plot(tt, V[: nb * blk].reshape(nb, blk).mean(1), color=COL[m], lw=1.3)
        ax.set_ylim(V.min() - 2 * qv, V.max() + 2 * qv)
        ax.set_ylabel("V, В")
        ax.set_title(f"{name}: напруга живлення (блоки по {blk} відліків ≈ {blk / (len(raw) / t[-1]):.0f} с); "
                     f"квант {qv * 1000:.0f} мВ", fontsize=10)
        ax = axes[1, j]
        Ib = I[: nb * blk].reshape(nb, blk)
        ax.plot(tt, Ib.max(1), color="0.6", lw=0.8, label="максимум у блоці")
        ax.plot(tt, Ib.mean(1), color=COL[m], lw=1.3, label="середнє в блоці")
        ax.set_ylabel("I, мА")
        ax.set_title(f"{name}: струм живлення; базовий рівень {base_i:.0f} мА", fontsize=10)
        ax.legend(fontsize=8)
        ax = axes[2, j]
        ax.bar(Il.index, Il.values * 100, width=0.8, color=COL[m])
        ax.set_yscale("log")
        ax.set_xlabel("струм, мА")
        ax.set_ylabel("частка часу, % (лог.)")
        ax.set_title(f"{name}: рівні струму (над базовим {M['modules'][m]['I_elevated_share'] * 100:.1f} % часу)", fontsize=10)
    for ax in axes[:2].flat:
        ax.set_xlabel("година від початку запису")
    fig.suptitle("A) Живлення генераторних модулів: напруга і струм" + suffix, fontsize=14)
    fig.tight_layout()
    fig.savefig(P("09_supply_VI.png"), dpi=130)
    plt.close(fig)

    # ======================================================= B) епізоди струму і викиди
    ep, ev_t, ev_sign, ev_amp = {}, {}, {}, {}
    for m in MODS:
        d = ta.load(args.trng, m)
        q = ta.quiet_channels(d)
        idx = ta.detect_events(d, q)
        ev_t[m] = t[idx]
        x0 = d[q[0]].to_numpy().astype(float)
        ev_sign[m] = np.sign(x0[idx] - np.median(x0))
        ev_amp[m] = float(np.median(np.abs(x0[idx] - np.median(x0)))) if len(idx) else 50.0
        M["modules"][m].update(quiet=q, events=int(len(idx)), sign_channel=q[0])
    rng = np.random.default_rng(1)
    link = {}
    for I in ("I1", "I2"):
        s, e = episodes(t, raw[I].to_numpy())
        ep[I] = (s, e)
        link[I] = dict(n=int(len(s)), dur_median_s=float(np.median(e - s)), period_median_s=float(np.median(np.diff(s))),
                       period_p10=float(np.percentile(np.diff(s), 10)), period_p90=float(np.percentile(np.diff(s), 90)),
                       base_mA=float(np.median(raw[I]) * 1000),
                       elevated_mean_mA=float(raw[I][raw[I] > np.median(raw[I]) + EP_THR_MA / 1000].mean() * 1000))
        for m in MODS:
            te = ev_t[m]
            ctrl = np.mean([near_share(rng.uniform(60, t[-1] - 60, len(s)), te, TOL_S) for _ in range(100)])
            link[I][m] = dict(start=near_share(s, te, TOL_S), end=near_share(e, te, TOL_S), control=float(ctrl),
                              pol_start=nearest_sign(s, te, ev_sign[m], TOL_S), pol_end=nearest_sign(e, te, ev_sign[m], TOL_S))
    M["load"] = link

    # зсув між модулями: для кожного викиду m1 — найближчий викид m2
    off = []
    for a in ev_t["m1"]:
        j = np.searchsorted(ev_t["m2"], a)
        c = [ev_t["m2"][k] - a for k in (j - 1, j) if 0 <= k < len(ev_t["m2"])]
        k = min(c, key=abs)
        if abs(k) <= 5:
            off.append(k)
    off = np.array(off)
    M["module_offset"] = dict(n=int(len(off)), of=int(len(ev_t["m1"])),
                              p5=float(np.percentile(off, 5)), p50=float(np.median(off)), p95=float(np.percentile(off, 95)))

    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.7, 1])
    a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0], sharex=None)
    b1, b2 = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    s0 = ep["I1"][0][min(5, len(ep["I1"][0]) - 1)] - 20
    sel = (t >= s0) & (t <= s0 + 170)
    a1.plot(t[sel] - s0, raw["I1"].to_numpy()[sel] * 1000, color=COL["m1"], label="I1")
    a1.plot(t[sel] - s0, raw["I2"].to_numpy()[sel] * 1000, color=COL["m2"], label="I2", alpha=0.8)
    a1.set_ylabel("струм, мА")
    a1.set_title("Фрагмент запису: струм живлення модулів", fontsize=10)
    a1.legend(fontsize=8)
    for m in MODS:
        d = ta.load(args.trng, m)
        c = M["modules"][m]["sign_channel"]
        x = d[c].to_numpy().astype(float)
        a2.plot(t[sel] - s0, x[sel] - np.median(x), lw=0.8, color=COL[m], label=f"{MODS[m]}: {c} − медіана", alpha=0.85)
    a2.set_xlabel("час від початку фрагмента, с")
    a2.set_ylabel("відхилення, ЛСБ")
    lim = 4 * max(ev_amp.values())
    a2.set_ylim(-lim, lim)
    a2.set_title("Той самий фрагмент: коди АЦП (викиди на фронтах стрибка струму; "
                 "поодинокі збої читання «0» за межами осі)", fontsize=10)
    a2.legend(fontsize=8, loc="lower right")
    gaps_s = np.diff(ep["I1"][0])
    pm = link["I1"]["period_median_s"]
    b1.hist(gaps_s, bins=np.arange(pm - 5, pm + 5, 0.1), color="#444", lw=0)
    b1.set_xlim(pm - 5, pm + 5)
    b1.set_xlabel("інтервал між початками епізодів підвищеного струму (I1), с")
    b1.set_ylabel("кількість")
    b1.set_title(f"Період: медіана {link['I1']['period_median_s']:.2f} с; тривалість епізоду {link['I1']['dur_median_s']:.1f} с",
                 fontsize=10)
    lags = np.arange(-12, 12.1, 0.5)
    I1 = raw["I1"].to_numpy() * 1000
    for m in MODS:
        te = ev_t[m]
        eta = [np.mean(I1[np.clip(np.searchsorted(t, te + L_), 0, len(t) - 1)]) for L_ in lags]
        b2.plot(lags, eta, color=COL[m], label=f"навколо викидів {MODS[m]}")
    b2.axhline(link["I1"]["base_mA"], color="k", lw=0.8, ls="--", label="базовий рівень I1")
    b2.set_xlabel("зсув відносно викиду, с")
    b2.set_ylabel("середній I1, мА")
    b2.set_title("Струм навколо викидів (усереднення)", fontsize=10)
    b2.legend(fontsize=8)
    fig.suptitle("B) Періодичне підвищення струму та викиди в кодах АЦП" + suffix, fontsize=14)
    fig.tight_layout()
    fig.savefig(P("10_load_episodes_vs_spikes.png"), dpi=130)
    plt.close(fig)

    # ======================================================= C) мережа 220 В
    tl = lg["time_ms"].to_numpy() / 1000.0
    tlh = (tl - tl[0]) / 3600
    mains = {}
    fig, axes = plt.subplots(3, 2, figsize=(14, 10.5), gridspec_kw={"width_ratios": [1.7, 1]})
    spec = (("voltage_rms_V", "U_rms, В", "#0072B2"), ("freq_Hz", "f, Гц", "#009E73"), ("pulse_us", "імпульс, мкс", "#CC79A7"))
    for r, (c, lab, col) in enumerate(spec):
        x = lg[c].to_numpy()
        med = float(np.median(x))
        rs = float(1.4826 * np.median(np.abs(x - med)))
        f, Pw = welch(x - x.mean(), fs=1 / np.median(np.diff(tl)), nperseg=2048, detrend="linear")
        pk = np.argsort(Pw[1:])[-2:][::-1] + 1
        mains[c] = dict(first_hour_mean=float(x[tlh < 1].mean()), last_hour_mean=float(x[tlh > tlh.max() - 1].mean()),
                        bimodal=bimodal(x), mean=float(x.mean()), std=float(x.std(ddof=1)), min=float(x.min()), max=float(x.max()),
                        median=med, sigma_rob=rs,
                        psd_peaks=[dict(period_s=float(1 / f[i]), ratio_to_median=float(Pw[i] / np.median(Pw))) for i in pk],
                        psd_ratio_at_load_period=float(Pw[np.argmin(abs(f - 1 / link["I1"]["period_median_s"]))] / np.median(Pw)))
        ax = axes[r, 0]
        ax.plot(tlh, x, color=col, lw=0.6)
        ax.set_ylabel(lab)
        ax = axes[r, 1]
        ax.hist(x, bins=60, color=col, lw=0)
        ax.set_xlabel(lab)
        ax.set_ylabel("кількість")
    axes[0, 0].set_title(f"Мережа 220 В: журнал кожні {np.median(np.diff(tl)) * 1000:.0f} мс", fontsize=10)
    axes[2, 0].set_xlabel("година від початку журналу")
    fig.suptitle("C) Моніторинг мережі 220 В (канал PC817: напруга, частота, імпульс)" + suffix, fontsize=14)
    fig.tight_layout()
    fig.savefig(P("11_mains_log.png"), dpi=130)
    plt.close(fig)
    M["mains"] = mains
    M["mains"]["event_nonempty"] = int(lg["event"].notna().sum())
    M["mains"]["clock_check"] = dict(trng_start_s=float(raw["time_ms"].iloc[0] / 1000), trng_end_s=float(raw["time_ms"].iloc[-1] / 1000),
                                     log_start_s=float(tl[0]), log_end_s=float(tl[-1]),
                                     trng_dur_h=float((raw["time_ms"].iloc[-1] - raw["time_ms"].iloc[0]) / 3.6e6),
                                     log_dur_h=float((tl[-1] - tl[0]) / 3600))

    # ======================================================= D) мережа ↔ генератори
    ta_abs = raw["time_ms"].to_numpy() / 1000.0
    t0, t1 = max(ta_abs[0], tl[0]), min(ta_abs[-1], tl[-1])
    edges = np.arange(t0, t1, CORR_BLOCK_S)
    nbk = len(edges) - 1
    gen = {}
    for m in MODS:
        d = ta.load(args.trng, m)
        bi = np.digitize(ta_abs, edges) - 1
        ok = (bi >= 0) & (bi < nbk)
        for c in ta.CHANNELS:
            gen[f"{MODS[m]} {c} (медіана)"] = pd.Series(d[c].to_numpy()[ok]).groupby(bi[ok]).median().reindex(range(nbk)).to_numpy()
        gen[f"{MODS[m]} зміщення XOR"] = pd.Series(d["xor_bit"].to_numpy()[ok]).groupby(bi[ok]).mean().reindex(range(nbk)).to_numpy()
    bl = np.digitize(tl, edges) - 1
    okl = (bl >= 0) & (bl < nbk)
    mn = {lab: pd.Series(lg[c].to_numpy()[okl]).groupby(bl[okl]).mean().reindex(range(nbk)).to_numpy()
          for c, lab in (("voltage_rms_V", "U_rms мережі"), ("freq_Hz", "частота мережі"), ("pulse_us", "імпульс PC817"))}

    def corr_at(a, b, lag):
        da, db = np.diff(a), np.diff(b)
        if lag > 0:
            da, db = da[lag:], db[:-lag]
        elif lag < 0:
            da, db = da[:lag], db[-lag:]
        k = np.isfinite(da) & np.isfinite(db)
        return float(np.corrcoef(da[k], db[k])[0, 1]), int(k.sum())

    gl, ml = list(gen), list(mn)
    R = np.zeros((len(gl), len(ml)))
    best = (0.0, None, None, 0)
    for i, gname in enumerate(gl):
        for j2, mname in enumerate(ml):
            R[i, j2], nn = corr_at(gen[gname], mn[mname], 0)
            for lag in range(-MAX_LAG_BLOCKS, MAX_LAG_BLOCKS + 1):
                r_, _ = corr_at(gen[gname], mn[mname], lag)
                if abs(r_) > abs(best[0]):
                    best = (r_, gname + " ↔ " + mname, lag, nn)
    ntests = R.size
    tcrit = stats.t.ppf(1 - 0.05 / ntests / 2, nn - 2)
    rcrit = float(tcrit / np.sqrt(nn - 2 + tcrit ** 2))
    sig = [(gl[i], ml[j2], float(R[i, j2])) for i in range(len(gl)) for j2 in range(len(ml)) if abs(R[i, j2]) > rcrit]
    M["mains_vs_gen"] = dict(block_s=CORR_BLOCK_S, n_blocks=int(nbk), n_diffs=int(nn), n_tests=int(ntests), r_crit_bonferroni=rcrit,
                             max_abs_r_lag0=float(np.abs(R).max()), significant=sig,
                             best_over_lags=dict(r=best[0], pair=best[1], lag_blocks=best[2]),
                             overlap_s=[float(t0), float(t1)])
    fig, ax = plt.subplots(figsize=(8.5, 8))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-0.4, vmax=0.4, aspect="auto")
    ax.set_xticks(range(len(ml)))
    ax.set_xticklabels(ml, rotation=15)
    ax.set_yticks(range(len(gl)))
    ax.set_yticklabels(gl, fontsize=9)
    for i in range(len(gl)):
        for j2 in range(len(ml)):
            ax.text(j2, i, f"{R[i, j2]:+.2f}" + ("*" if abs(R[i, j2]) > rcrit else ""), ha="center", va="center", fontsize=8)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="кореляція змін між сусідніми блоками")
    ax.set_title(f"D) Мережа ↔ генератори, блоки по {CORR_BLOCK_S} с (n = {nn})\n"
                 f"* — |r| > {rcrit:.2f} (межа з поправкою Бонферроні)\n{args.label}", fontsize=10)
    fig.tight_layout()
    fig.savefig(P("12_mains_vs_generators.png"), dpi=130)
    plt.close(fig)

    with open(P("power_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(ta.to_py(M), f, ensure_ascii=False, indent=2)
    write_summary(P("summary_power.md"), M)
    print(open(P("summary_power.md"), encoding="utf-8").read())


def write_summary(path, M):
    L = []
    add = L.append
    ld = M["load"]
    add(f"# Підсумок: живлення генераторних модулів і мережа 220 В. {M['label']}")
    add("")
    add(f"- Файли: `{M['trng_file']}` ({M['n_trng']:,} рядків), `{M['log_file']}` ({M['n_log']:,} рядків)".replace(",", " "))
    add(f"- Тривалість запису генераторів {M['duration_h']:.2f} год")
    add("")
    # A
    add("## A. Живлення модулів (V, I)")
    add("")
    for m, d in M["modules"].items():
        lv = ", ".join(f"{k} В: {v * 100:.2f} %" for k, v in d["V_levels"].items())
        drift = ""
        if d["V_first_change_h"] is not None and d["V_changed_share"] >= 0.005:
            drift = (f" Відхилення від основного рівня з'являється з {d['V_first_change_h']:.1f} год "
                     f"({d['V_changed_share'] * 100:.1f} % часу).")
        add(f"- {d['name']}: напруга {d['V_mean']:.3f} В (σ = {d['V_std'] * 1000:.1f} мВ), рівні: {lv}.{drift} "
            f"Струм: базовий {d['I_median_mA']:.0f} мА, середній {d['I_mean_mA']:.2f} мА, максимум {d['I_max_mA']:.0f} мА; "
            f"вище базового {d['I_elevated_share'] * 100:.1f} % часу.")
    q = M["modules"]["m1"]
    add("")
    sp = "; ".join(f"{d['name']} {d['V_spread_mV']:.0f} мВ" for d in M["modules"].values())
    add(f"**Підсумок:** розкид напруги за {M['duration_h']:.1f} год: {sp} при кванті вимірювання "
        f"{q['V_quantum'] * 1000:.0f} мВ; струм має кванти {q['I_quantum_mA']:.0f} мА. "
        "Пульсацій або повільного дрейфу менших за цю роздільність цими даними не видно: вони не доводять відсутності "
        "завад на живленні, лише обмежують їх зверху. Графік — `09_supply_VI.png`.")
    add("")
    # B
    add("## B. Періодичні епізоди струму і викиди в кодах АЦП")
    add("")
    for I, d in ld.items():
        add(f"- {I}: {d['n']} епізодів підвищеного струму; тривалість медіана {d['dur_median_s']:.2f} с; "
            f"період (медіана) {d['period_median_s']:.2f} с (10–90 %: {d['period_p10']:.1f}–{d['period_p90']:.1f} с); "
            f"струм {d['base_mA']:.0f} → {d['elevated_mean_mA']:.1f} мА.")
    add("")
    add(f"Частка фронтів струму, біля яких (±{TOL_S} с) є викид у кодах АЦП (контроль: випадкові моменти):")
    add("")
    for I, d in ld.items():
        for m, nm in MODS.items():
            x = d[m]
            add(f"- {I} ↔ {nm}: початки епізодів {x['start'] * 100:.0f} %, кінці {x['end'] * 100:.0f} %, контроль {x['control'] * 100:.0f} %")
    add("")
    for m, nm in MODS.items():
        c = M["modules"][m]["sign_channel"]
        x = ld["I1"][m]
        add(f"- Полярність викиду в {nm} {c} на початках епізодів: + {x['pol_start'][0]} / − {x['pol_start'][1]}; "
            f"на кінцях: + {x['pol_end'][0]} / − {x['pol_end'][1]}.")
    o = M["module_offset"]
    add(f"- Для {o['n']} із {o['of']} викидів NG_1 є викид NG_2 у межах ±5 с; зсув у часі (NG_2 − NG_1): "
        f"5 %: {o['p5']:.1f} с, медіана {o['p50']:.1f} с, 95 %: {o['p95']:.1f} с.")
    add("")
    strong = max(ld[I][m]["start"] for I in ld for m in MODS)
    ctrl = np.mean([ld[I][m]["control"] for I in ld for m in MODS])
    if strong > 0.8:
        add(f"**Підсумок:** викиди в кодах АЦП розташовані на фронтах періодичного стрибка струму живлення "
            f"(частка збігів до {strong * 100:.0f} % проти ≈{ctrl * 100:.0f} % для випадкових моментів), причому на початку "
            "епізоду викид має один знак, а наприкінці протилежний. Це пояснює інтервали 5 с і ≈50 с між викидами: "
            "5 с — тривалість епізоду, ≈50 с — пауза. Що саме вмикає навантаження, цими даними не встановлено; "
            "розкид часу між каналами до ≈2 с вказує на асинхронне зчитування. Графік — `10_load_episodes_vs_spikes.png`.")
    else:
        add("**Підсумок:** чіткого збігу викидів із фронтами струму не виявлено. Графік — `10_load_episodes_vs_spikes.png`.")
    add("")
    # C
    add("## C. Мережа 220 В (журнал PC817)")
    add("")
    nm = {"voltage_rms_V": "U_rms, В", "freq_Hz": "частота, Гц", "pulse_us": "імпульс, мкс"}
    for c in nm:
        d = M["mains"][c]
        pk = ", ".join(f"≈{p['period_s']:.0f} с (×{p['ratio_to_median']:.0f} до медіани PSD)" for p in d["psd_peaks"])
        bm = (f" Розподіл двогорбий (піки ≈{d['bimodal'][0]:.2f} і ≈{d['bimodal'][1]:.2f}); для реальної мережі "
              "це малоймовірно, ймовірно, це особливість методу вимірювання, його варто перевірити."
              if d["bimodal"] else "")
        add(f"- {nm[c]}: середнє {d['mean']:.3f} (перша година {d['first_hour_mean']:.3f}, остання {d['last_hour_mean']:.3f}), "
            f"σ = {d['std']:.3f}, мін–макс {d['min']:.3f}–{d['max']:.3f}; "
            f"найсильніші періоди у спектрі: {pk}; на періоді струмових епізодів PSD у {d['psd_ratio_at_load_period']:.1f} разів вище медіани.{bm}")
    add(f"- Колонка `event` не містить жодного запису ({M['mains']['event_nonempty']} непорожніх).")
    cc = M["mains"]["clock_check"]
    add(f"- Тривалості: генератори {cc['trng_dur_h']:.3f} год, журнал мережі {cc['log_dur_h']:.3f} год; "
        f"початки на годиннику: {cc['trng_start_s']:.0f} с і {cc['log_start_s']:.0f} с.")
    add("")
    add("**Підсумок:** це опис стану мережі за 8 годин. За описом модулі живляться автономно від зарядної станції; "
        "чи була станція підключена до мережі під час запису, у даних не вказано. Журнал потрібен, щоб перевірити, "
        "чи не проникають зміни мережі в сигнали генераторів (розділ D). Графік — `11_mains_log.png`.")
    add("")
    # D
    d = M["mains_vs_gen"]
    add("## D. Мережа ↔ генератори")
    add("")
    add(f"Блоки по {d['block_s']} с ({d['n_blocks']} блоків), кореляція змін між сусідніми блоками (прибирає повільні тренди); "
        f"{d['n_tests']} пар, межа з поправкою Бонферроні |r| > {d['r_crit_bonferroni']:.2f}. "
        "Припущення: обидва файли записані за одним годинником.")
    add("")
    add(f"- Найбільша |r| при нульовому зсуві: {d['max_abs_r_lag0']:.2f}.")
    add(f"- Найбільша |r| при зсуві до ±{MAX_LAG_BLOCKS} блоків: {abs(d['best_over_lags']['r']):.2f} "
        f"({d['best_over_lags']['pair']}, зсув {d['best_over_lags']['lag_blocks']} блоків).")
    if d["significant"]:
        add("- Значущі пари: " + "; ".join(f"{a} ↔ {b}: r = {r:+.2f}" for a, b, r in d["significant"]) + ".")
        add("")
        add("**Підсумок:** є пари, що перевищують межу; це потребує перевірки (спільний годинник, спільна причина).")
    else:
        add("- Значущих пар немає.")
        add("")
        add("**Підсумок:** жодна характеристика генераторів не корелює зі змінами параметрів мережі на масштабі "
            f"{d['block_s']} с вище межі випадковості. Це не доводить відсутності впливу: тест виявляє лише лінійні "
            "зв'язки на цьому масштабі, а синхронність годинників припущена. Графік — `12_mains_vs_generators.png`.")
    add("")
    add("Обмеження: один запис; роздільність V (10 мВ) і I (1 мА) груба; кванти й асинхронність обмежують "
        "точність часових збігів.")
    add("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
