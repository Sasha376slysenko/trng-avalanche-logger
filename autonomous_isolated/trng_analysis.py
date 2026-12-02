#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Аналіз сирих даних фізичного ГВЧ: 4 канали АЦП (ADS1115) + біт xor_bit.

Запуск (формат ADS1115: timestamp_utc, ch1..ch4, xor_bit):
    python trng_analysis.py data/файл.csv --out results_умови1 --label "умови 1"

Запуск (формат STM32: time_ms, m1_*/m2_* для двох генераторних модулів, V1,I1,V2,I2):
    python trng_analysis.py data/TRNG_00.CSV --module m1 --out results_NG1 --label "NG_1"
    python trng_analysis.py data/TRNG_00.CSV --module m2 --out results_NG2 --label "NG_2"

Що рахується (нумерація збігається з переліком у завданні):
  1)  автокореляція до k=50 (біти; додатково коди АЦП і спектр потужності)
  2)  зміщення нулів і одиниць у кожному каналі ДО XOR
  3)  зміщення нулів і одиниць ПІСЛЯ XOR
  4)  еволюція кожного каналу в часі (+ дрейф зміщення біта)
  5)  гістограми сирих кодів АЦП (без обробки)
  6)  оцінка числа π методом Монте-Карло + відносна похибка
  7)  дисперсії (загальна і по вікнах у часі)
  +)  коректор фон Неймана після XOR (у метриках і summary.txt)
  +)  metrics.json — усі числа для порівняльної таблиці (див. compare_runs.py)

Припущення: «сирий біт» каналу = молодший розряд (LSB) коду АЦП.
Скрипт перевіряє це: XOR чотирьох LSB має збігатися зі стовпчиком xor_bit.

Залежності: numpy, pandas, scipy, matplotlib.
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
import matplotlib.dates as mdates
from scipy import stats
from scipy.signal import welch

# ----------------------------------------------------------------------------
# Параметри
# ----------------------------------------------------------------------------
CHANNELS = ["ch1", "ch2", "ch3", "ch4"]
MAX_LAG = 50          # до якого зсуву k рахуємо автокореляцію
PI_BITS = 16          # скільки біт іде на одну координату (x або y) у Монте-Карло
TIME_BLOCK = 1000     # блок усереднення для графіка еволюції каналів (відліків)
BIAS_BLOCK = 20000    # блок для дрейфу зміщення біта (відліків)
VAR_WINDOW = 5000     # вікно для дисперсії в часі (відліків)
RNG_SEED = 2026       # для еталонного програмного ГВЧ (відтворюваність)
QUIET_MAX_SIGMA = 20.0  # «тихий» канал: 0 < σ_роб ≤ цього значення (ЛСБ); на таких шукаємо спільні викиди
EVENT_THR = 8.0         # поріг викиду, в одиницях σ_роб (1.4826·MAD)
EVENT_MIN_CH = 2        # скільки «тихих» каналів мають одночасно перевищити поріг
RELATIVE_CLOCK = False  # True, якщо в файлі немає UTC-часу (лише мс від старту контролера)

COLORS = {"ch1": "#0072B2", "ch2": "#E69F00", "ch3": "#009E73",
          "ch4": "#D55E00", "XOR": "#CC79A7"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 100,
})


def fmt_int(v):
    return f"{v:,}".replace(",", " ")


# ----------------------------------------------------------------------------
# Завантаження та підготовка
# ----------------------------------------------------------------------------
def load(path, module=None):
    """Читає один із двох форматів і приводить до стовпчиків ch1..ch4, xor_bit, t.
    Формат 1 (ADS1115): timestamp_utc, ch1..ch4, xor_bit.
    Формат 2 (STM32):   time_ms, m1_*, m2_* (два модулі), V1, I1, V2, I2; потрібен --module m1|m2.
    У форматі 2 немає календарного часу: беремо мілісекунди від старту контролера."""
    global RELATIVE_CLOCK
    df = pd.read_csv(path)
    if "timestamp_utc" in df.columns:
        need = ["timestamp_utc", "xor_bit"] + CHANNELS
        miss = [c for c in need if c not in df.columns]
        if miss:
            sys.exit(f"У файлі немає стовпчиків: {miss}")
        # format="ISO8601": у рядках з нульовими мікросекундами дробової частини немає
        df["t"] = pd.to_datetime(df["timestamp_utc"], utc=True, format="ISO8601")
        RELATIVE_CLOCK = False
        return df
    if "time_ms" in df.columns:
        if module not in ("m1", "m2"):
            sys.exit("Файл у форматі STM32: вкажіть модуль --module m1 (NG_1) або --module m2 (NG_2)")
        mapping = {f"{module}_{c}": c for c in CHANNELS}
        mapping[f"{module}_xor_bit"] = "xor_bit"
        miss = [c for c in mapping if c not in df.columns]
        if miss:
            sys.exit(f"У файлі немає стовпчиків: {miss}")
        n = module[1:]
        out = df[["time_ms"] + list(mapping)].rename(columns=mapping)
        for src, dst in ((f"V{n}", "V"), (f"I{n}", "I")):
            if src in df.columns:
                out[dst] = df[src]
        out["t"] = (pd.Timestamp("2000-01-01", tz="UTC")
                    + pd.to_timedelta(out["time_ms"] - out["time_ms"].iloc[0], unit="ms"))
        RELATIVE_CLOCK = True
        return out
    sys.exit("Невідомий формат: немає ні timestamp_utc, ні time_ms")


def extract_bits(df):
    """Сирий біт каналу = LSB коду АЦП (для від'ємних чисел `& 1` теж дає молодший розряд).
    Потік XOR беремо з файлу (xor_bit): це біт, який справді сформувала апаратура.
    match — частка рядків, де він збігається з XOR логованих LSB."""
    bits = {c: (df[c].to_numpy() & 1).astype(np.uint8) for c in CHANNELS}
    xor_calc = bits["ch1"] ^ bits["ch2"] ^ bits["ch3"] ^ bits["ch4"]
    xor_file = df["xor_bit"].to_numpy().astype(np.uint8)
    match = float((xor_calc == xor_file).mean())
    bits["XOR"] = xor_file
    return bits, match


def code_granularity(v):
    """Найбільший степінь двійки g (1, 2, 4, …), якому кратні ≥ 99 % кодів.
    g > 1 означає, що молодші розряди майже завжди нульові (грубий крок квантування)."""
    v = np.asarray(v)
    g = 1
    for cand in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        if (v % cand == 0).mean() >= 0.99:
            g = cand
        else:
            break
    return g


def spectral_lines(df, ev, fs, thr=3.0, topn=3):
    """Вузькі спектральні лінії в кодах АЦП (не в бітах).
    Із кодів прибираємо спільні викиди та одиничні збої читання «0» (значення замінюються інтерполяцією),
    потім спектр Welch. Лінія = пік (f > 0.3 Гц), який у thr разів перевищує медіану спектра
    в околі ±1 Гц (без ±0.1 Гц навколо піка). Повертає {канал: [(частота, відношення), ...]}."""
    out = {}
    for c in CHANNELS:
        x = df[c].to_numpy().astype(float)
        bad = np.zeros(len(x), dtype=bool)
        bad[ev] = True
        if abs(np.median(x)) > 50:
            bad |= (x == 0)
        x[bad] = np.nan
        x = pd.Series(x).interpolate().bfill().ffill().to_numpy()
        f, P = welch(x - x.mean(), fs=fs, nperseg=8192, detrend="linear")
        lines = []
        for i in np.argsort(P)[::-1][:80]:
            if f[i] < 0.3:
                continue
            win = (np.abs(f - f[i]) < 1.0) & (np.abs(f - f[i]) > 0.1)
            r = float(P[i] / np.median(P[win]))
            if r >= thr and all(abs(f[i] - l[0]) > 0.15 for l in lines):
                lines.append((float(f[i]), r))
            if len(lines) >= topn:
                break
        out[c] = lines
    return out


def quiet_channels(df):
    """Канали з малим, але ненульовим робастним шумом: на них шукаємо спільні викиди."""
    q = []
    for c in CHANNELS:
        _, rs = robust_loc_scale(df[c].to_numpy().astype(float))
        if 0 < rs <= QUIET_MAX_SIGMA:
            q.append(c)
    return q


# ----------------------------------------------------------------------------
# Статистика
# ----------------------------------------------------------------------------
def acf(x, max_lag=MAX_LAG):
    """r_k = sum (x_t - m)(x_{t+k} - m) / sum (x_t - m)^2, k = 1..max_lag."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = np.dot(x, x)
    if denom == 0:                       # потік сталий: автокореляції немає
        return np.zeros(max_lag)
    return np.array([np.dot(x[:-k], x[k:]) / denom for k in range(1, max_lag + 1)])


def ljung_box(r, n):
    """Один загальний тест «усі r_k = 0» (враховує, що лагів багато)."""
    k = np.arange(1, len(r) + 1)
    q = n * (n + 2) * np.sum(r ** 2 / (n - k))
    return q, stats.chi2.sf(q, df=len(r))


def bias_stats(b):
    n = len(b)
    p1 = b.mean()
    z = (p1 - 0.5) / (0.5 / np.sqrt(n))
    return p1, z, 2 * stats.norm.sf(abs(z))


def von_neumann(b):
    """Коректор фон Неймана: беремо пари (b0, b1) без перекриття;
    10 -> 1, 01 -> 0, пари 00 і 11 відкидаємо. Прибирає зміщення, якщо біти
    незалежні (для залежних бітів — не гарантує)."""
    m = len(b) // 2
    pairs = b[: 2 * m].reshape(m, 2)
    keep = pairs[:, 0] != pairs[:, 1]
    return pairs[keep, 0].astype(np.uint8)


def to_py(o):
    """numpy -> звичайні типи Python (для json)."""
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def pi_running(bits, nbits=PI_BITS):
    """Біти -> точки (x, y) в [0,1)^2 -> частка точок усередині чверті кола."""
    m = len(bits) // (2 * nbits)
    b = bits[: m * 2 * nbits].reshape(m, 2, nbits).astype(float)
    w = 0.5 ** np.arange(1, nbits + 1)          # 1/2, 1/4, ... (двійковий дріб)
    xy = b @ w
    x, y = xy[:, 0], xy[:, 1]
    inside = (x * x + y * y) < 1.0
    npts = np.arange(1, m + 1)
    est = 4.0 * np.cumsum(inside) / npts
    return x, y, inside, npts, est


# ----------------------------------------------------------------------------
# Графіки
# ----------------------------------------------------------------------------
def time_axis(ax, start):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    if RELATIVE_CLOCK:
        ax.set_xlabel("Час від початку запису, год:хв (годинник контролера, календарного часу в файлі немає)")
    else:
        ax.set_xlabel(f"Час, UTC (запис почато {start:%Y-%m-%d %H:%M})")


def plot_acf_bits(bits, n, path, title_suffix):
    names = CHANNELS + ["XOR"]
    conf = 1.96 / np.sqrt(n)
    lags = np.arange(1, MAX_LAG + 1)
    res = {k: acf(bits[k]) for k in names}
    lb = {k: ljung_box(res[k], n) for k in names}

    ymax = max(1.4 * max(np.abs(r).max() for r in res.values()), 1.5 * conf)
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    for ax, k in zip(axes.flat, names):
        r = res[k]
        out = np.abs(r) > conf
        ax.axhspan(-conf, conf, color="0.85", zorder=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.vlines(lags, 0, r, color=COLORS[k], lw=1.4)
        ax.plot(lags, r, "o", ms=3.5, color=COLORS[k])
        ax.plot(lags[out], r[out], "o", ms=6, mfc="none", mec="red", mew=1.5)
        ax.set_ylim(-ymax, ymax)
        ax.set_xlim(0, MAX_LAG + 1)
        ax.set_title(f"{k} (LSB)" if k != "XOR" else "XOR (чотири LSB)")
        ax.set_xlabel("зсув k (відліків)")
        ax.set_ylabel("r(k)")
    # Підсумкова панель
    ax = axes.flat[5]
    ax.axis("off")
    lines = [f"Сіра смуга: 95 % межа для білого шуму, ±{conf:.5f}",
             f"(= 1.96/√N, N = {fmt_int(n)})",
             f"Червоні кола — лаги поза межею.",
             f"Випадково очікується ≈{0.05 * MAX_LAG:.1f} із {MAX_LAG}.", ""]
    bad = []
    for k in names:
        cnt = int((np.abs(res[k]) > conf).sum())
        q, p = lb[k]
        lines.append(f"{k:>3}: поза межею {cnt:>2}/{MAX_LAG}   Ljung–Box p = {p:.3f}")
        if p < 0.01:
            bad.append(k)
    lines.append("")
    if bad:
        lines.append("Є ознаки залежності бітів: " + ", ".join(bad))
    else:
        lines.append("Усі p > 0.01: ознак залежності між")
        lines.append(f"бітами на зсувах 1…{MAX_LAG} немає.")
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left",
            family="DejaVu Sans Mono", fontsize=9.5, transform=ax.transAxes)
    fig.suptitle(f"1) Автокореляція бітових потоків, k = 1…{MAX_LAG}{title_suffix}", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return res, lb, conf


def plot_acf_codes_psd(df, fs, path, title_suffix):
    n = len(df)
    conf = 1.96 / np.sqrt(n)
    lags = np.arange(1, MAX_LAG + 1)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    res = {}
    for j, c in enumerate(CHANNELS):
        x = df[c].to_numpy().astype(float)
        r = acf(x)
        res[c] = r
        ax = axes[0, j]
        ax.axhspan(-conf, conf, color="0.85", zorder=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.vlines(lags, 0, r, color=COLORS[c], lw=1.4)
        ax.plot(lags, r, "o", ms=3.5, color=COLORS[c])
        ax.set_xlim(0, MAX_LAG + 1)
        ax.set_title(f"{c}: автокореляція кодів АЦП")
        ax.set_xlabel("зсув k (відліків)")
        ax.set_ylabel("r(k)")

        f, P = welch(x - x.mean(), fs=fs, nperseg=4096, detrend="linear")
        ax = axes[1, j]
        ax.semilogy(f, P, color=COLORS[c], lw=1)
        for f0, ls in ((50, "--"), (100, ":")):
            fa = abs(f0 - round(f0 / fs) * fs)       # куди «складається» наводка 50/100 Гц
            ax.axvline(fa, color="k", ls=ls, lw=1,
                       label=f"аліас {f0} Гц → {fa:.1f} Гц")
        ax.set_xlim(0, fs / 2)
        ax.set_title(f"{c}: спектр потужності (Welch)")
        ax.set_xlabel("частота, Гц")
        ax.set_ylabel("PSD, ЛСБ²/Гц")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("1, додатково) Коди АЦП (не біти): автокореляція та спектр. "
                 f"fs ≈ {fs:.1f} Гц, тому k = {MAX_LAG} ≈ {MAX_LAG / fs:.2f} с{title_suffix}",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return res


def plot_bias(bits, n, path, title_suffix):
    names = CHANNELS + ["XOR"]
    p1 = {k: bits[k].mean() * 100 for k in names}
    z = {k: bias_stats(bits[k])[1] for k in names}
    ci = 1.96 * 50 / np.sqrt(n)                       # у відсоткових пунктах
    maxdev = max(abs(v - 50) for v in p1.values())
    lim = max(0.6, np.ceil(maxdev * 1.6 * 10) / 10)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6), sharey=True,
                                 gridspec_kw={"width_ratios": [4, 1.15], "wspace": 0.04})
    c0, c1 = "#E69F00", "#0072B2"
    for ax, group, ttl in ((a1, CHANNELS, "2) Сирі біти (LSB) кожного каналу — до XOR"),
                           (a2, ["XOR"], "3) Після XOR")):
        w = 0.36
        ax.axhspan(50 - ci, 50 + ci, color="0.85", zorder=0)
        ax.axhline(50, color="k", lw=0.8)
        for i, k in enumerate(group):
            one = p1[k]
            zero = 100 - one
            for xpos, val, col in ((i - w / 2, zero, c0), (i + w / 2, one, c1)):
                ax.bar(xpos, val - 50, w, bottom=50, color=col, zorder=3)
                off = 0.03 * lim
                ax.text(xpos, val + (off if val >= 50 else -off), f"{val:.2f} %",
                        ha="center", va="bottom" if val >= 50 else "top", fontsize=9)
        ax.set_xticks(range(len(group)))
        ax.set_xticklabels([f"{k}\nz = {z[k]:+.1f}" for k in group])
        ax.set_title(ttl)
        ax.set_ylim(50 - lim, 50 + lim)
        ax.grid(axis="x", visible=False)
    a1.set_ylabel("Частка в потоці, %  (стовпчики відкладено від рівня 50 %)")
    from matplotlib.patches import Patch
    a1.legend(handles=[Patch(color=c0, label="нулі"), Patch(color=c1, label="одиниці"),
                       Patch(color="0.85", label=f"95 % межа для ідеального ГВЧ (±{ci:.2f} п.п.)")],
              loc="upper right", fontsize=9)
    fig.suptitle(f"Зміщення нулів і одиниць, N = {fmt_int(n)} біт" + title_suffix,
                 fontsize=14)
    fig.text(0.5, 0.015, "z — відхилення частки «1» від 50 % в одиницях стандартної похибки; "
             "|z| > 2 вважаємо значущим", ha="center", fontsize=9.5)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.15)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return p1, z


def plot_evolution(df, bits, path, title_suffix):
    n = len(df)
    start = df["t"].iloc[0]
    tnum = df["t"].dt.tz_convert(None).to_numpy()

    nb = n // TIME_BLOCK
    tt = tnum[: nb * TIME_BLOCK].reshape(nb, TIME_BLOCK)[:, TIME_BLOCK // 2]
    fig, axes = plt.subplots(5, 1, figsize=(12, 15), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 1, 1.25]})
    stride = 100
    drift = {}
    for ax, c in zip(axes[:4], CHANNELS):
        x = df[c].to_numpy()
        a = x[: nb * TIME_BLOCK].reshape(nb, TIME_BLOCK)
        m = a.mean(axis=1)
        drift[c] = (m.min(), m.max())
        ax.plot(tnum[::stride], x[::stride], ".", ms=2, color=COLORS[c], alpha=0.3,
                label=f"відліки (кожен {stride}-й)")
        ax.plot(tt, m, color="k", lw=1.6, label=f"середнє в блоці по {TIME_BLOCK} відліків")
        lo, hi = np.percentile(x, [0.5, 99.5])
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel(f"{c}, код АЦП")
        ax.set_title(f"{c}: середнє в блоках змінюється від {m.min():.1f} до {m.max():.1f}",
                     fontsize=10, loc="left")
        ax.legend(loc="upper right", fontsize=8, ncol=2)

    ax = axes[4]
    nb2 = n // BIAS_BLOCK
    t2 = tnum[: nb2 * BIAS_BLOCK].reshape(nb2, BIAS_BLOCK)[:, BIAS_BLOCK // 2]
    ci = 1.96 * 50 / np.sqrt(BIAS_BLOCK)
    ax.axhspan(-ci, ci, color="0.85", zorder=0,
               label=f"95 % межа для ідеального ГВЧ (±{ci:.2f} п.п.)")
    ax.axhline(0, color="k", lw=0.8)
    bias_drift = {}
    for k in CHANNELS + ["XOR"]:
        dev = (bits[k][: nb2 * BIAS_BLOCK].reshape(nb2, BIAS_BLOCK).mean(axis=1) - 0.5) * 100
        bias_drift[k] = {"frac_out": float((np.abs(dev) > ci).mean()), "n_blocks": int(nb2),
                         "mean_dev_pp": float(dev.mean())}
        ax.plot(t2, dev, "-o", ms=3, lw=1.3 if k != "XOR" else 2.2, color=COLORS[k], label=k)
    ax.set_ylabel("зміщення, п.п.\n(частка «1» − 50 %)")
    ax.set_title(f"Дрейф зміщення біта в блоках по {BIAS_BLOCK} відліків "
                 f"(≈ {BIAS_BLOCK / (n / (df['t'].iloc[-1] - start).total_seconds()) / 60:.1f} хв)",
                 fontsize=10, loc="left")
    ax.legend(ncol=3, fontsize=8, loc="upper right")
    time_axis(ax, start)
    fig.suptitle("4) Еволюція кожного каналу в часі" + title_suffix, fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return drift, bias_drift


def robust_loc_scale(x):
    """Медіана та робастна σ = 1.4826·MAD (не залежить від поодиноких викидів)."""
    med = np.median(x)
    return med, 1.4826 * np.median(np.abs(x - med))


def plot_hist(df, path, title_suffix):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    info = {}
    for j, c in enumerate(CHANNELS):
        x = df[c].to_numpy()
        n = len(x)
        sd = x.std(ddof=1)
        med, rs = robust_loc_scale(x)
        info[c] = dict(med=med, rs=rs, sd=sd)
        g = code_granularity(x)
        w = max(1, int(round(rs / 40)), g)         # ширина стовпчика гістограми, ЛСБ
        edges = np.arange(x.min() - 0.5, x.max() + w + 0.5, w)
        counts, e = np.histogram(x, bins=edges)
        cen = e[:-1] + w / 2
        xs = np.linspace(x.min(), x.max(), 1500)
        has_rs = rs > 0
        pdf = n * w * stats.norm.pdf(xs, med, rs) if has_rs else None
        for i in range(2):
            ax = axes[i, j]
            ax.bar(cen, counts, width=w, color=COLORS[c], lw=0, label="дані")
            if has_rs:
                ax.plot(xs, pdf, "k--", lw=1.1, label="нормальний розподіл (медіана, σ_роб)")
            if i == 0:
                if has_rs:
                    ax.set_xlim(max(med - 6 * rs, x.min() - w), min(med + 6 * rs, x.max() + w))
                    ttl = f"{c}   медіана {med:.0f},  σ_роб = {rs:.2f}\n(σ разом із викидами = {sd:.2f})"
                else:
                    lo, hi = np.percentile(x, [0.5, 99.5])
                    ax.set_xlim(lo - 2 * w, hi + 2 * w)
                    ttl = (f"{c}   медіана {med:.0f},  σ_роб = 0\n"
                           f"крок кодів {g}; σ разом із викидами = {sd:.2f}")
                ax.set_title(ttl, fontsize=10)
                ax.set_ylabel("кількість (лінійна шкала)")
            else:
                ax.set_yscale("log")
                ax.set_ylim(0.5, counts.max() * 4)
                ax.set_ylabel("кількість (логарифмічна шкала)")
                ax.set_title(f"{c}: весь діапазон, лог. шкала", fontsize=10)
            ax.set_xlabel("код АЦП")
    h, l = [], []
    for ax_ in axes[0]:
        hh, ll = ax_.get_legend_handles_labels()
        if len(ll) > len(l):
            h, l = hh, ll
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=10)
    fig.suptitle("5) Розподіл сирих кодів АЦП (без обробки)" + title_suffix, fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return info


def plot_pi(bits, path, title_suffix):
    streams = {"XOR": bits["XOR"]}
    for c in CHANNELS:
        streams[f"{c} (LSB)"] = bits[c]
    rng = np.random.default_rng(RNG_SEED)
    streams["еталон: програмний ГВЧ"] = rng.integers(0, 2, size=len(bits["XOR"]), dtype=np.uint8)

    colors = {"XOR": COLORS["XOR"], "ch1 (LSB)": COLORS["ch1"], "ch2 (LSB)": COLORS["ch2"],
              "ch3 (LSB)": COLORS["ch3"], "ch4 (LSB)": COLORS["ch4"],
              "еталон: програмний ГВЧ": "0.45"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1, 1.5]})
    final = {}
    x0 = None
    for name, b in streams.items():
        x, y, ins, npts, est = pi_running(b)
        err = np.abs(est - np.pi) / np.pi * 100
        final[name] = (est[-1], err[-1], len(npts))
        if name == "XOR":
            x0, y0, ins0 = x, y, ins
        err = np.where(err > 0, err, np.nan)           # нуль не показується на лог-шкалі
        a2.loglog(npts, err, lw=1.2 if name != "XOR" else 2.0, color=colors[name],
                  label=f"{name}: π ≈ {est[-1]:.4f},  δ = {final[name][1]:.3f} %")
    M = final["XOR"][2]
    nn = np.arange(1, M + 1)
    sig = 100 * (4 / np.pi) * np.sqrt((np.pi / 4) * (1 - np.pi / 4) / nn)   # 1σ для ідеального ГВЧ
    a2.loglog(nn, sig, "k--", lw=1, label="1σ ≈ 0.52/√N (ідеальний ГВЧ)")
    a2.loglog(nn, 2 * sig, "k:", lw=1, label="2σ")
    a2.set_ylim(0.02, 150)
    a2.set_xlabel("кількість точок N")
    a2.set_ylabel("відносна похибка |π̂ − π| / π, %")
    a2.set_title(f"Збіжність: {PI_BITS} біт на координату, {2 * PI_BITS} біт на точку")
    a2.legend(fontsize=8.5, loc="lower left")

    k = 4000
    a1.scatter(x0[:k][ins0[:k]], y0[:k][ins0[:k]], s=3, color="#0072B2", label="всередині кола")
    a1.scatter(x0[:k][~ins0[:k]], y0[:k][~ins0[:k]], s=3, color="#D55E00", label="поза колом")
    th = np.linspace(0, np.pi / 2, 200)
    a1.plot(np.cos(th), np.sin(th), "k", lw=1)
    a1.set_aspect("equal")
    a1.set_xlim(0, 1)
    a1.set_ylim(0, 1)
    a1.set_title(f"XOR-потік: перші {k} точок із {M}")
    a1.legend(fontsize=8, loc="upper right")
    fig.suptitle("6) Оцінка π методом Монте-Карло з бітів ГВЧ" + title_suffix, fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return final


def detect_events(df, quiet):
    """Спільні викиди: відлік, де принаймні EVENT_MIN_CH «тихих» каналів одночасно далеко
    від своїх медіан: |x - медіана| > EVENT_THR·σ_роб. Незалежний шум каналів так не збігається,
    а одиничний збій одного каналу (наприклад, читання «0») подією не вважається."""
    if len(quiet) < 2:
        return np.array([], dtype=int)
    hit = np.zeros(len(df), dtype=int)
    for c in quiet:
        x = df[c].to_numpy().astype(float)
        med, rs = robust_loc_scale(x)
        hit += (np.abs(x - med) > EVENT_THR * rs)
    return np.where(hit >= min(EVENT_MIN_CH, len(quiet)))[0]


def plot_events(df, ev, quiet, path, title_suffix):
    if len(ev) < 3:
        return None
    t = (df["t"] - df["t"].iloc[0]).dt.total_seconds().to_numpy()
    gaps = np.diff(t[ev])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={"width_ratios": [1.7, 1]})

    # (а) фрагмент запису навколо перших подій
    i0 = max(ev[0] - 150, 0)
    t_end = t[i0] + 130
    i1 = int(np.searchsorted(t, t_end))
    for c in quiet:
        x = df[c].to_numpy().astype(float)
        med, _ = robust_loc_scale(x)
        a1.plot(t[i0:i1] - t[i0], x[i0:i1] - med, lw=1, color=COLORS[c], label=f"{c} − медіана")
    for k in ev[(ev >= i0) & (ev < i1)]:
        a1.axvline(t[k] - t[i0], color="k", lw=0.6, alpha=0.35)
    a1.set_xlabel("час від початку фрагмента, с")
    a1.set_ylabel("відхилення від медіани, ЛСБ")
    a1.set_title(f"Фрагмент запису: спільні викиди в {', '.join(quiet)} (сірі лінії — знайдені події)")
    a1.legend(loc="lower right", fontsize=9)

    # (б) інтервали між подіями
    a2.hist(gaps[gaps <= 130], bins=np.arange(0, min(gaps.max(), 130) + 2, 1.0), color="#444", lw=0)
    a2.set_xlabel("інтервал між сусідніми подіями, с")
    a2.set_ylabel("кількість")
    a2.set_title(f"Інтервали між подіями (усього {len(ev)})")
    fig.suptitle(f"Додатково) Спільні викиди в {', '.join(quiet)}" + title_suffix, fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return gaps


def plot_variance(df, ev, path, title_suffix):
    n = len(df)
    start = df["t"].iloc[0]
    tnum = df["t"].dt.tz_convert(None).to_numpy()
    nb = n // VAR_WINDOW
    tt = tnum[: nb * VAR_WINDOW].reshape(nb, VAR_WINDOW)[:, VAR_WINDOW // 2]

    keep = np.ones(n, dtype=bool)
    keep[ev] = False
    var_tot = {c: df[c].var(ddof=1) for c in CHANNELS}
    var_clean = {c: df[c].to_numpy()[keep].var(ddof=1) for c in CHANNELS}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 2]})
    xs = np.arange(len(CHANNELS))
    w = 0.38
    for off, d, hatch, lab in ((-w / 2, var_tot, None, "усі відліки"),
                               (w / 2, var_clean, "//", f"без спільних викидів ({len(ev)} відліків)")):
        a1.bar(xs + off, [d[c] for c in CHANNELS], w, color=[COLORS[c] for c in CHANNELS],
               hatch=hatch, edgecolor="white" if hatch else None, label=lab)
        for x_, c in zip(xs + off, CHANNELS):
            a1.text(x_, d[c] * 1.12, f"{d[c]:.1f}", ha="center", va="bottom", rotation=90, fontsize=8.5)
    a1.set_yscale("log")
    a1.set_xticks(xs)
    a1.set_xticklabels(CHANNELS)
    a1.set_ylim(None, max(var_tot.values()) * 25)
    a1.set_ylabel("дисперсія σ², ЛСБ² (логарифмічна шкала)")
    a1.set_title("Загальна дисперсія кодів")
    a1.legend(fontsize=8.5, loc="upper left")
    a1.grid(axis="x", visible=False)

    ratio = {}
    a2.axhline(1, color="k", lw=0.8)
    for c in CHANNELS:
        a = df[c].to_numpy()[: nb * VAR_WINDOW].reshape(nb, VAR_WINDOW)
        v = a.var(axis=1, ddof=1) / var_tot[c]
        ratio[c] = (v.min(), v.max())
        a2.plot(tt, v, lw=1.4, color=COLORS[c], label=c)
    a2.set_ylabel("σ² у вікні / σ² за весь запис")
    a2.set_title(f"Зміна дисперсії в часі (вікно {VAR_WINDOW} відліків)")
    a2.legend(ncol=4, fontsize=9)
    time_axis(a2, start)
    fig.suptitle("7) Дисперсії" + title_suffix, fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return var_tot, var_clean, ratio


def write_report(path, m):
    """Читабельний підсумок одного запису (Markdown): окремий розділ на кожен вид аналізу.
    Усі числа беруться з metrics; слова «значуще» / «у межах шуму» ставляться за простими
    правилами: |z| ≤ 2 — у межах шуму, 2 < |z| ≤ 4 — на межі значущості, |z| > 4 — значуще;
    Ljung–Box p < 0.01 — ознака залежності; відхилення π > 2σ — поза межею."""
    chans = list(m["channels"].keys())
    streams = chans + ["XOR"]
    K, conf, N = m["max_lag"], m["acf_conf"], m["n"]
    vn, ev, x = m["von_neumann"], m["events"], m["xor"]
    sm = lambda k: m["channels"][k] if k in m["channels"] else m["xor"]
    sig = lambda z: ("у межах шуму" if abs(z) <= 2
                     else "на межі значущості" if abs(z) <= 4 else "значуще")
    dev = lambda d: (d["p1"] - 0.5) * 100
    L = []
    add = L.append

    add(f"# Підсумок запису: {m['label'] or m['file']}")
    add("")
    add(f"- Файл: `{m['file']}`")
    add(f"- Відліків на канал: {fmt_int(N)}; тривалість {m['duration_h']:.2f} год; частота відліків ≈ {m['fs_hz']:.1f} Гц")
    if m.get("start_utc"):
        add(f"- Початок: {m['start_utc'][:19]} UTC; кінець: {m['end_utc'][:19]} UTC")
    else:
        add("- Час: лише мілісекунди від старту контролера (календарного часу в файлі немає)")
    if m.get("module"):
        add(f"- Модуль: `{m['module']}` (стовпчики {m['module']}_ch1…{m['module']}_ch4, {m['module']}_xor_bit)")
    add("- Сирий біт каналу = молодший розряд (LSB) коду АЦП; потік XOR береться зі стовпчика xor_bit файлу.")
    if m.get("xor_match") is not None and m["xor_match"] < 1:
        add(f"- xor_bit збігається з XOR логованих LSB у {m['xor_match'] * 100:.3f} % рядків "
            f"({(1 - m['xor_match']) * 100:.3f} % розбіжностей).")
    add("")

    # --- 1
    add(f"## 1. Автокореляція бітів, k = 1…{K}")
    add("")
    add(f"Межа 95 % для білого шуму ±{conf:.5f} (для виходу фон Неймана ±{1.96 / np.sqrt(vn['n_out']):.5f}); "
        f"випадково очікується ≈{0.05 * K:.1f} лагів із {K} поза межею.")
    add("")
    for k in streams:
        d = sm(k)
        add(f"- {k}: поза межею {d['acf_exceed']}/{K}, max|r| = {d['acf_max']:.5f}, Ljung–Box p = {d['lb_p']:.2f}")
    add(f"- XOR → фон Нейман: поза межею {vn['acf_exceed']}/{K}, max|r| = {vn['acf_max']:.5f}, "
        f"Ljung–Box p = {vn['lb_p']:.2f}")
    add("")
    bad = [k for k in streams if sm(k)["lb_p"] < 0.01] + (["XOR → фон Нейман"] if vn["lb_p"] < 0.01 else [])
    if bad:
        add("**Підсумок:** є ознаки залежності між бітами в: " + ", ".join(bad) + ".")
    else:
        add(f"**Підсумок:** у жодному потоці немає ознак залежності між бітами на зсувах 1…{K} (усі p > 0.01).")
    add(f"Зсув k = {K} відповідає ≈{K / m['fs_hz']:.1f} с. Автокореляцію кодів АЦП і спектр див. "
        "`01b_autocorr_codes_psd.png`.")
    add("")

    # --- 2
    ci_pp = 1.96 * 50 / np.sqrt(N)
    add("## 2. Зміщення нулів і одиниць до XOR")
    add("")
    add(f"95 % межа для ідеального потоку: ±{ci_pp:.2f} п.п. При кількох каналах помірні відхилення "
        "(2 < |z| ≤ 4) цілком можуть бути випадковими.")
    add("")
    for k in chans:
        d = m["channels"][k]
        add(f"- {k}: одиниць {d['p1'] * 100:.2f} %, нулів {100 - d['p1'] * 100:.2f} %; "
            f"відхилення {dev(d):+.2f} п.п., z = {d['z']:+.1f}: {sig(d['z'])}.")
    coarse = [k for k in chans if m["channels"][k].get("granularity", 1) > 1]
    if coarse:
        add("")
        for k in coarse:
            d = m["channels"][k]
            add(f"- ⚠ {k}: коди кратні {d['granularity']} (≥ 99 % відліків), тож молодші розряди майже завжди нульові "
                f"і LSB не несе ентропії. Найменший змінний біт — біт {d['eff_bit_pos']}, "
                f"в ньому одиниць {d['eff_bit_p1'] * 100:.1f} %.")
    strong = [k for k in chans if abs(m["channels"][k]["z"]) > 4]
    marg = [k for k in chans if 2 < abs(m["channels"][k]["z"]) <= 4]
    top = max(chans, key=lambda k: abs(m["channels"][k]["z"]))
    add("")
    parts = []
    if strong:
        parts.append("значуще зміщені (|z| > 4): " + ", ".join(
            f"{k} ({dev(m['channels'][k]):+.2f} п.п.)" for k in strong))
    if marg:
        parts.append("на межі значущості (2 < |z| ≤ 4): " + ", ".join(marg))
    add("**Підсумок:** " + ("; ".join(parts) + "." if parts else "жоден канал не має значущого зміщення."))
    add("")

    # --- 3
    eps = [m["channels"][k]["p1"] - 0.5 for k in chans]
    th = 2 ** (len(eps) - 1) * float(np.prod(eps)) * 100
    maxdev = max(abs(dev(m["channels"][k])) for k in chans)
    add("## 3. Зміщення після XOR і після коректора фон Неймана")
    add("")
    add(f"- XOR: одиниць {x['p1'] * 100:.2f} %, z = {x['z']:+.1f}: {sig(x['z'])}. "
        f"Для незалежних каналів теорія (piling-up lemma) дає ≈{th:+.1e} п.п.")
    add(f"- XOR → фон Нейман: вхід {fmt_int(vn['n_in'])} біт, вихід {fmt_int(vn['n_out'])} біт "
        f"({vn['yield'] * 100:.1f} % входу); одиниць {vn['p1'] * 100:.2f} %, z = {vn['z']:+.1f}: {sig(vn['z'])}.")
    add("")
    add(f"**Підсумок:** зміщення після XOR {abs(dev(x)):.2f} п.п. ({sig(x['z'])}) при {maxdev:.2f} п.п. "
        f"у найгіршого каналу; після фон Неймана {abs(dev(vn)):.2f} п.п. ({sig(vn['z'])}), "
        f"ціна — вихід лише {vn['yield'] * 100:.0f} % входу.")
    add("")

    # --- 4
    add("## 4. Еволюція в часі")
    add("")
    add(f"Середнє коду в блоках по {m['time_block']} відліків (≈{m['time_block'] / m['fs_hz']:.0f} с):")
    add("")
    rel = {}
    for k in chans:
        d = m["channels"][k]
        r = d["mean_block_max"] - d["mean_block_min"]
        rel[k] = r / d["sigma_rob"] if d["sigma_rob"] > 0 else 0.0
        in_sig = f"{rel[k]:.2f}·σ_роб" if d["sigma_rob"] > 0 else "σ_роб = 0"
        add(f"- {k}: від {d['mean_block_min']:.1f} до {d['mean_block_max']:.1f} "
            f"(розмах {r:.1f} ЛСБ = {in_sig})")
    add("")
    cib = 1.96 * 50 / np.sqrt(m["bias_block"])
    add(f"Зміщення біта в блоках по {fmt_int(m['bias_block'])} відліків (95 % межа ±{cib:.2f} п.п.); "
        "випадково поза межею очікується ≈5 % блоків:")
    add("")
    for k in streams:
        b = m["bias_drift"][k]
        add(f"- {k}: поза межею {b['frac_out'] * 100:.0f} % із {b['n_blocks']} блоків; "
            f"середнє відхилення {b['mean_dev_pp']:+.2f} п.п.")
    add("")
    tk = max(chans, key=lambda k: rel[k])
    add(f"**Підсумок:** найбільший дрейф середнього у {tk} ({rel[tk]:.2f}·σ_роб). "
        "Форму змін див. `04_channels_evolution.png`.")
    add("")

    # --- 5
    add("## 5. Розподіл сирих кодів АЦП (без обробки)")
    add("")
    heavy = []
    for k in chans:
        d = m["channels"][k]
        if d["sigma_rob"] > 0:
            ratio = d["sigma_all"] / d["sigma_rob"]
            rtxt = f"σ/σ_роб = {ratio:.2f}"
        else:
            ratio, rtxt = float("inf"), "σ_роб = 0: понад половина відліків однакова"
        if ratio > 1.3:
            heavy.append(k)
        add(f"- {k}: медіана {d['median']:.0f}, σ_роб = {d['sigma_rob']:.2f}, "
            f"σ разом із викидами = {d['sigma_all']:.2f} ({rtxt})")
    add("")
    if heavy:
        add(f"**Підсумок:** σ суттєво більша за σ_роб (хвости або викиди) у: {', '.join(heavy)}. "
            "Форму розподілів див. `05_raw_histograms.png`.")
    else:
        add("**Підсумок:** σ і σ_роб близькі. Форму розподілів див. `05_raw_histograms.png`.")
    add("")

    # --- 6
    sg = m["pi_sigma_pct"]
    add("## 6. Оцінка π методом Монте-Карло")
    add("")
    add(f"{fmt_int(m['pi']['XOR']['n_points'])} точок, {m['pi_bits_per_coord']} біт на координату; "
        f"очікуваний розкид 1σ для ідеального ГВЧ ≈ {sg:.2f} %.")
    add("")
    for name, d in m["pi"].items():
        r = d["err_pct"] / sg
        note = ""
        if r > 2:
            note = " — поза 2σ"
            base = name.split()[0]
            if base in m["channels"] and abs(m["channels"][base]["z"]) > 5:
                note += "; ймовірно, через зміщення потоку"
        add(f"- {name}: π ≈ {d['est']:.4f}, похибка {d['err_pct']:.2f} % ({r:.1f}σ){note}")
    add("")
    add(f"**Підсумок:** це перевірка здорового глузду; вона помічає лише відхилення більші за ≈{2 * sg:.1f} %.")
    add("")

    # --- 7
    add("## 7. Дисперсії")
    add("")
    add(f"Дисперсія кодів АЦП, ЛСБ²; вікно {m['var_window']} відліків:")
    add("")
    for k in chans:
        d = m["channels"][k]
        share = (1 - d["var_clean"] / d["var"]) * 100
        add(f"- {k}: σ² = {d['var']:.1f}; без спільних викидів {d['var_clean']:.1f} "
            f"(викиди дають {share:.0f} %); σ²(вікно)/σ²(усе) від {d['var_ratio_min']:.2f} до {d['var_ratio_max']:.2f}")
    add("")
    vk = max(chans, key=lambda k: m["channels"][k]["var_ratio_max"] / max(m["channels"][k]["var_ratio_min"], 1e-9))
    add(f"**Підсумок:** найбільше дисперсія змінюється в часі у {vk}. Графік — `07_variance.png`.")
    add("")

    # --- 8
    qn = ", ".join(ev.get("channels", [])) or "—"
    add(f"## 8. Завади: спільні викиди в «тихих» каналах ({qn})")
    add("")
    cnt = ev["count"]
    if cnt < 3 or "intervals_s" not in ev:
        add("Спільних викидів не знайдено (або менше трьох).")
        add("")
        add("**Підсумок:** періодичної завади цим критерієм не виявлено.")
    else:
        iv = ev["intervals_s"]
        top2 = sorted(iv.items(), key=lambda kv: -kv[1])[:2]
        allowed = []
        if len(top2) == 2:
            a_, b_ = float(top2[0][0]), float(top2[1][0])
            allowed = [a_, b_, a_ + b_]            # a+b: один із двох викидів пари пропущено
        share = sum(v for k, v in iv.items() if any(abs(float(k) - x) <= 1 for x in allowed)) / (cnt - 1)
        add(f"- Подій: {cnt} ({cnt / m['duration_h']:.1f} за годину; {cnt / N * 100:.2f} % відліків).")
        add("- Найчастіші інтервали між подіями: " + ", ".join(f"{k} с (×{v})" for k, v in iv.items())
            + f"; середній {ev['mean_interval_s']:.1f} с.")
        add("- Амплітуда (медіана |Δ|, ЛСБ): "
            + ", ".join(f"{k}: {v:.0f}" for k, v in ev["amplitude_median_lsb"].items()) + ".")
        add(f"- Критерій: щонайменше {min(2, len(ev['channels']))} із «тихих» каналів ({qn}) одночасно відхиляються "
            "від своїх медіан більш ніж на 8·σ_роб (`detect_events()`); окремі збої одного каналу не рахуються. "
            "Це оцінка знизу: подію з малою амплітудою в одному з каналів критерій може пропустити. "
            "Графік — `08_common_spikes.png`.")
        add("")
        if share > 0.8 and len(top2) == 2:
            period = a_ + b_
            add(f"**Підсумок:** інтервали {a_:.0f} с, {b_:.0f} с та їхня сума (коли одну з подій пари пропущено) "
                f"охоплюють {share * 100:.0f} % проміжків, тобто викиди періодичні (період ≈{period:.0f} с ≈ "
                f"{period * m['fs_hz']:.0f} відліків). Автокореляція бітів дивиться лише на {K} відліків, "
                "тому цього періоду не бачить. Причину цим аналізом не встановлено.")
        else:
            add("**Підсумок:** спільні викиди є, чіткої періодичності за інтервалами не видно. "
                "Причину цим аналізом не встановлено.")
    add("")

    # --- 9
    add("## 9. Вузькі спектральні лінії в кодах АЦП")
    add("")
    add("Спектр (Welch) кодів після видалення спільних викидів і одиничних збоїв «0»; лінія = пік, "
        "що щонайменше втричі перевищує медіану спектра в околі ±1 Гц. Біти цих ліній не показують: "
        "див. також `01b_autocorr_codes_psd.png`.")
    add("")
    sl = m.get("spectral_lines", {})
    found = {k: v for k, v in sl.items() if v}
    for k, v in found.items():
        add(f"- {k}: " + ", ".join(f"{l['f_hz']:.2f} Гц (×{l['ratio']:.0f})" for l in v))
    add("")
    if found:
        fl = sorted({round(v[0]["f_hz"], 1) for v in found.values()})
        add(f"**Підсумок:** у кодах {', '.join(found)} є вузька лінія близько {', '.join(f'{f_:.1f}' for f_ in fl)} Гц: "
            "періодична складова сигналу (електрична завада або артефакт зчитування). "
            "Джерело цим аналізом не встановлено.")
    else:
        add("**Підсумок:** вузьких спектральних ліній у кодах не знайдено (поріг ×3).")
    add("")

    # --- підсумок
    add("## Загальний підсумок запису")
    add("")
    add(f"1. Біти: після XOR зміщення {abs(dev(x)):.2f} п.п. ({sig(x['z'])}); "
        f"після фон Неймана {abs(dev(vn)):.2f} п.п. ({sig(vn['z'])}).")
    add("2. Залежність між бітами на малих зсувах: " + ("є ознаки (див. розділ 1)." if bad else "не виявлена."))
    add(f"3. Найбільше зміщення серед сирих каналів: {top} ({dev(m['channels'][top]):+.2f} п.п.).")
    n_ = 4
    if coarse:
        add(f"{n_}. Канали з грубим кроком кодів (LSB без ентропії): {', '.join(coarse)}.")
        n_ += 1
    add(f"{n_}. Завади: спільних викидів {cnt}.")
    n_ += 1
    if found:
        add(f"{n_}. Вузькі спектральні лінії в кодах: " + "; ".join(
            f"{k} {v[0]['f_hz']:.2f} Гц (×{v[0]['ratio']:.0f})" for k, v in found.items()) + ".")
    else:
        add(f"{n_}. Вузьких спектральних ліній у кодах не знайдено.")
    add("")
    add("Обмеження: один запис на ці умови; висновки про вплив живлення потребують порівняння з іншими "
        "записами (`tables/comparison.md`).")
    add("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="CSV (формат ADS1115 або STM32, див. docstring)")
    ap.add_argument("--module", default=None, choices=["m1", "m2"],
                    help="модуль для файлу формату STM32 (m1 = NG_1, m2 = NG_2)")
    ap.add_argument("--out", default="results", help="папка для графіків і summary.txt")
    ap.add_argument("--label", default="", help="підпис умов запису (потрапляє в заголовки графіків)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    suffix = f"  [{args.label}]" if args.label else ""

    df = load(args.csv, args.module)
    n = len(df)
    bits, match = extract_bits(df)
    tsec = (df["t"] - df["t"].iloc[0]).dt.total_seconds().to_numpy()
    fs = (n - 1) / tsec[-1]

    p = lambda name: os.path.join(args.out, name)
    acf_bits, lb, conf = plot_acf_bits(bits, n, p("01_autocorr_bits.png"), suffix)
    acf_codes = plot_acf_codes_psd(df, fs, p("01b_autocorr_codes_psd.png"), suffix)
    p1, z = plot_bias(bits, n, p("02_03_bias_raw_and_xor.png"), suffix)
    drift, bias_drift = plot_evolution(df, bits, p("04_channels_evolution.png"), suffix)
    hinfo = plot_hist(df, p("05_raw_histograms.png"), suffix)
    pi_res = plot_pi(bits, p("06_pi_monte_carlo.png"), suffix)
    quiet = quiet_channels(df)
    ev = detect_events(df, quiet)
    gaps = plot_events(df, ev, quiet, p("08_common_spikes.png"), suffix)
    var_tot, var_clean, var_ratio = plot_variance(df, ev, p("07_variance.png"), suffix)

    # ---- фон Нейман після XOR ---------------------------------------------------
    vn = von_neumann(bits["XOR"])
    n_vn = len(vn)
    vn_p1, vn_z, vn_pv = bias_stats(vn)
    vn_acf = acf(vn)
    vn_conf = 1.96 / np.sqrt(n_vn)
    vn_q, vn_lb = ljung_box(vn_acf, n_vn)

    # ---- метрики для порівняльної таблиці ----------------------------------------
    M_pts = pi_res["XOR"][2]
    metrics = {
        "label": args.label, "file": os.path.basename(args.csv),
        "n": n, "duration_h": tsec[-1] / 3600, "fs_hz": fs,
        "start_utc": None if RELATIVE_CLOCK else str(df["t"].iloc[0]),
        "end_utc": None if RELATIVE_CLOCK else str(df["t"].iloc[-1]),
        "clock": "relative_ms" if RELATIVE_CLOCK else "utc", "module": args.module,
        "xor_match": match,
        "acf_conf": conf, "max_lag": MAX_LAG,
        "channels": {}, "xor": {}, "von_neumann": {},
        "events": {"count": int(len(ev)), "channels": quiet},
        "pi": {}, "pi_sigma_pct": 100 * (4 / np.pi) * np.sqrt((np.pi / 4) * (1 - np.pi / 4) / M_pts),
        "pi_bits_per_coord": PI_BITS,
    }
    for k in CHANNELS + ["XOR"]:
        _, zz, pv = bias_stats(bits[k])
        r = acf_bits[k]
        row = {"p1": float(bits[k].mean()), "z": zz, "p_value": pv,
               "acf_exceed": int((np.abs(r) > conf).sum()), "acf_max": float(np.abs(r).max()),
               "lb_p": lb[k][1]}
        if k in CHANNELS:
            row.update(median=hinfo[k]["med"], sigma_rob=hinfo[k]["rs"], sigma_all=hinfo[k]["sd"],
                       var=var_tot[k], var_clean=var_clean[k],
                       var_ratio_min=var_ratio[k][0], var_ratio_max=var_ratio[k][1],
                       mean_block_min=drift[k][0], mean_block_max=drift[k][1])
            g = code_granularity(df[k].to_numpy())
            row["granularity"] = g
            if g > 1:
                pos = int(np.log2(g))
                row.update(eff_bit_pos=pos, eff_bit_p1=float(((df[k].to_numpy() >> pos) & 1).mean()))
            metrics["channels"][k] = row
        else:
            metrics["xor"] = row
    metrics["von_neumann"] = {"n_in": n, "n_out": n_vn, "yield": n_vn / n, "p1": float(vn_p1),
                              "z": vn_z, "p_value": vn_pv,
                              "acf_exceed": int((np.abs(vn_acf) > vn_conf).sum()),
                              "acf_max": float(np.abs(vn_acf).max()), "lb_p": vn_lb}
    if gaps is not None:
        vals, cnts = np.unique(np.round(gaps, 0), return_counts=True)
        top = np.argsort(cnts)[::-1][:3]
        metrics["events"].update(
            intervals_s={f"{vals[i]:.0f}": int(cnts[i]) for i in top},
            mean_interval_s=float(gaps.mean()),
            amplitude_median_lsb={c: float(np.median(np.abs(df[c].to_numpy().astype(float)[ev]
                                                            - np.median(df[c].to_numpy())))) for c in quiet})
    for name, (est, err, m) in pi_res.items():
        metrics["pi"][name] = {"est": float(est), "err_pct": float(err), "n_points": int(m)}
    metrics["bias_drift"] = bias_drift
    metrics["spectral_lines"] = {c: [{"f_hz": f_, "ratio": r_} for f_, r_ in v]
                                 for c, v in spectral_lines(df, ev, fs).items()}
    metrics.update(bias_block=BIAS_BLOCK, time_block=TIME_BLOCK, var_window=VAR_WINDOW)
    with open(p("metrics.json"), "w", encoding="utf-8") as f:
        json.dump(to_py(metrics), f, ensure_ascii=False, indent=2)
    write_report(p("summary_report.md"), to_py(metrics))

    # ---- текстове зведення -------------------------------------------------
    L = []
    L.append(f"Файл: {os.path.basename(args.csv)}  {args.label}")
    L.append(f"Відліків: {n}   тривалість: {tsec[-1] / 3600:.2f} год   fs ≈ {fs:.2f} Гц")
    if RELATIVE_CLOCK:
        L.append("Час: мілісекунди від старту контролера (календарного часу в файлі немає); "
                 f"модуль {args.module}")
    else:
        L.append(f"Старт: {df['t'].iloc[0]}   кінець: {df['t'].iloc[-1]}")
    L.append(f"Аналізується xor_bit з файлу; його збіг із XOR логованих LSB: {match * 100:.4f} % рядків")
    L.append("")
    L.append(f"Зміщення (частка одиниць), 95 % межа ±{1.96 * 50 / np.sqrt(n):.3f} п.п.")
    for k in CHANNELS + ["XOR"]:
        _, zz, pv = bias_stats(bits[k])
        L.append(f"  {k:>4}: 1 = {p1[k]:.3f} %   0 = {100 - p1[k]:.3f} %   z = {zz:+.2f}   p = {pv:.3g}")
    eps = [bits[c].mean() - 0.5 for c in CHANNELS]
    L.append(f"  Теорія для незалежних каналів (piling-up): 2^3·∏ε = {8 * np.prod(eps) * 100:+.2e} п.п.")
    with np.errstate(invalid="ignore", divide="ignore"):
        cm = np.corrcoef(np.vstack([bits[c] for c in CHANNELS]))
    off = np.nanmax(np.abs(cm[~np.eye(4, dtype=bool)]))
    L.append(f"  Макс. |кореляція| між LSB різних каналів: {off:.5f} (межа 95 % ±{conf:.5f})")
    L.append("")
    L.append(f"Автокореляція бітів k=1..{MAX_LAG}, межа ±{conf:.5f}")
    for k in CHANNELS + ["XOR"]:
        r = acf_bits[k]
        L.append(f"  {k:>4}: max|r| = {np.abs(r).max():.5f} (k={np.abs(r).argmax() + 1})   "
                 f"поза межею {(np.abs(r) > conf).sum()}/{MAX_LAG}   Ljung–Box p = {lb[k][1]:.3f}")
    L.append(f"XOR → фон Нейман: вхід {n} біт, вихід {n_vn} біт ({100 * n_vn / n:.1f} %), "
             f"частка одиниць {vn_p1 * 100:.3f} % (z = {vn_z:+.2f}), "
             f"автокореляція поза межею {int((np.abs(vn_acf) > vn_conf).sum())}/{MAX_LAG}, Ljung–Box p = {vn_lb:.3f}")
    L.append("Автокореляція кодів АЦП (k=1, 2, 3, 50):")
    for c in CHANNELS:
        r = acf_codes[c]
        L.append(f"  {c}: {r[0]:+.3f} {r[1]:+.3f} {r[2]:+.3f} ... {r[49]:+.3f}")
    L.append("")
    L.append("Сирі коди АЦП:")
    for c in CHANNELS:
        h = hinfo[c]
        L.append(f"  {c}: медіана={h['med']:.1f} σ_роб={h['rs']:.2f} σ(з викидами)={h['sd']:.2f}   "
                 f"середнє в блоках: {drift[c][0]:.1f}..{drift[c][1]:.1f}")
    L.append("")
    L.append(f"Дисперсія кодів: усі відліки / без спільних викидів; діапазон σ²(вікно)/σ²(усе), вікно {VAR_WINDOW}:")
    for c in CHANNELS:
        L.append(f"  {c}: σ² = {var_tot[c]:.2f} / {var_clean[c]:.2f}   "
                 f"від {var_ratio[c][0]:.2f} до {var_ratio[c][1]:.2f}")
    L.append("")
    L.append(f"Спільні викиди в {'+'.join(quiet) or '—'} (≥ {min(EVENT_MIN_CH, max(len(quiet), 1))} каналів "
             f"одночасно > {EVENT_THR}·σ_роб): {len(ev)} шт.")
    if gaps is not None:
        vals, cnts = np.unique(np.round(gaps, 0), return_counts=True)
        top = np.argsort(cnts)[::-1][:4]
        L.append("  Найчастіші інтервали між подіями, с: " +
                 ", ".join(f"{vals[i]:.0f} (×{cnts[i]})" for i in top))
        L.append(f"  Середній інтервал {gaps.mean():.1f} с, мін {gaps.min():.1f} с, макс {gaps.max():.1f} с")
        sg = np.sign(df[quiet[0]].to_numpy()[ev] - np.median(df[quiet[0]].to_numpy()))
        L.append(f"  Полярність (за {quiet[0]}): + {int((sg > 0).sum())},  − {int((sg < 0).sum())}")
        for c in quiet:
            x = df[c].to_numpy().astype(float)
            d = np.abs(x[ev] - np.median(x))
            L.append(f"  {c}: амплітуда викиду, медіана |Δ| = {np.median(d):.0f} ЛСБ")
    L.append("")
    L.append(f"Монте-Карло π ({PI_BITS} біт/координату):")
    for name, (est, err, m) in pi_res.items():
        L.append(f"  {name:<24} N = {m}   π ≈ {est:.5f}   δ = {err:.4f} %")
    txt = "\n".join(L)
    with open(p("summary.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(txt)
    print(f"\nГотово. Графіки та summary.txt у: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
