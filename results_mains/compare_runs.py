#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Порівняльні таблиці з кількох прогонів trng_analysis.py.

Спочатку для КОЖНИХ умов живлення окремо:
    python trng_analysis.py запис1.csv --out results_1 --label "умови 1"
    python trng_analysis.py запис2.csv --out results_2 --label "умови 2"

Потім одна команда збирає таблиці:
    python compare_runs.py "умови 1=results_1" "умови 2=results_2" --out tables

Ім'я до «=» — підпис стовпчика в таблиці (можна без нього: просто results_1).
Результат у папці --out:
    table1_bias.csv, table2_autocorr.csv, table3_noise.csv, table4_summary.csv
    comparison.md  — усі чотири таблиці разом (Markdown)
CSV відкривається в Excel / Google Sheets (кодування utf-8-sig), звідти таблиці
копіюються у Word / Google Docs.
"""
import argparse
import json
import os
import sys

import pandas as pd

DASH = "—"
STREAMS = ["ch1", "ch2", "ch3", "ch4", "XOR", "XOR + фон Нейман"]


def load_runs(specs):
    runs = []
    for spec in specs:
        name, _, path = spec.partition("=") if "=" in spec else ("", "", spec)
        path = path or name
        mp = os.path.join(path, "metrics.json")
        if not os.path.isfile(mp):
            sys.exit(f"Немає {mp}. Спочатку запустіть trng_analysis.py з --out {path}")
        with open(mp, encoding="utf-8") as f:
            m = json.load(f)
        runs.append((name or m.get("label") or os.path.basename(os.path.normpath(path)), m))
    names = [r[0] for r in runs]
    if len(set(names)) != len(names):
        sys.exit("Підписи стовпчиків мають бути різними (додайте «ім'я=папка»).")
    return runs


def stream_metrics(m, stream):
    """Повертає словник метрик потоку або None."""
    if stream in m["channels"]:
        return m["channels"][stream]
    if stream == "XOR":
        return m["xor"]
    if stream == "XOR + фон Нейман":
        return m["von_neumann"]
    return None


def table_bias(runs):
    rows = {}
    for s in STREAMS:
        rows[s] = []
        for _, m in runs:
            d = stream_metrics(m, s)
            rows[s].append(f"{d['p1'] * 100:.2f} (z={d['z']:+.1f})" if d else DASH)
    return pd.DataFrame(rows, index=[r[0] for r in runs]).T.rename_axis("Потік")


def table_acf(runs):
    rows = {}
    for s in STREAMS:
        rows[s] = []
        for _, m in runs:
            d = stream_metrics(m, s)
            rows[s].append(f"{d['acf_exceed']}/{m['max_lag']}; p={d['lb_p']:.2f}" if d else DASH)
    return pd.DataFrame(rows, index=[r[0] for r in runs]).T.rename_axis("Потік")


def table_noise(runs):
    rows = {}
    for s in ["ch1", "ch2", "ch3", "ch4"]:
        rows[s] = []
        for _, m in runs:
            d = m["channels"].get(s)
            rows[s].append(f"{d['sigma_rob']:.2f} / {d['var']:.1f} ({d['var_clean']:.1f})" if d else DASH)
    return pd.DataFrame(rows, index=[r[0] for r in runs]).T.rename_axis("Канал")


def table_summary(runs):
    def ev_int(m):
        iv = m["events"].get("intervals_s")
        return ", ".join(f"{k} (×{v})" for k, v in iv.items()) if iv else DASH

    items = [
        ("Відліків на канал, N", lambda m: f"{m['n']:,}".replace(",", " ")),
        ("Тривалість запису, год", lambda m: f"{m['duration_h']:.2f}"),
        ("Частота відліків, Гц", lambda m: f"{m['fs_hz']:.1f}"),
        ("Початок запису, UTC", lambda m: m["start_utc"][:16]),
        ("Спільних викидів у ch1–ch3, шт", lambda m: str(m["events"]["count"])),
        ("Найчастіші інтервали між викидами, с", ev_int),
        ("Вихід коректора фон Неймана, біт (% від входу)",
         lambda m: f"{m['von_neumann']['n_out']:,} ({m['von_neumann']['yield'] * 100:.1f} %)".replace(",", " ")),
        ("Похибка π з потоку XOR, %", lambda m: f"{m['pi']['XOR']['err_pct']:.2f}"),
        ("Очікуваний розкид (1σ) для ідеального ГВЧ, %", lambda m: f"{m['pi_sigma_pct']:.2f}"),
    ]
    rows = {name: [fn(m) for _, m in runs] for name, fn in items}
    return pd.DataFrame(rows, index=[r[0] for r in runs]).T.rename_axis("Показник")


def to_markdown(df):
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row.values]) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help='"підпис=папка_результатів" (або просто папка)')
    ap.add_argument("--out", default="tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = load_runs(args.runs)

    tables = [
        ("table1_bias", "Табл. 1. Частка одиниць у потоці, % (у дужках — z-оцінка відхилення від 50 %; "
                        "|z| > 2 значуще)", table_bias(runs)),
        ("table2_autocorr", "Табл. 2. Автокореляція бітів, k = 1…50: кількість лагів поза 95 % межею "
                            "(випадково очікується ≈2.5); p — тест Ljung–Box", table_acf(runs)),
        ("table3_noise", "Табл. 3. Шум кодів АЦП, ЛСБ: σ_роб / σ² (σ² без спільних викидів)", table_noise(runs)),
        ("table4_summary", "Табл. 4. Загальні параметри записів і підсумкові показники", table_summary(runs)),
    ]
    md = []
    for fname, title, df in tables:
        df.to_csv(os.path.join(args.out, fname + ".csv"), encoding="utf-8-sig")
        md.append(f"**{title}**\n\n{to_markdown(df)}\n")
        print(title)
        print(df.to_string())
        print()
    with open(os.path.join(args.out, "comparison.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"Готово: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
