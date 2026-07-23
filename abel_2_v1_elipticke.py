#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

"""
Niels Henrik Abel (1802-1829) - norveški matematičar
algebra and mathematical analysis
group theory and elliptic functions
"""

"""
abel_2_elipticke.py — Abelove / eliptičke funkcije → next Loto / Loto Plus

Nova mapa kombinacije → skalar E (umesto surface S):
  y = sort(last), yp = sort(prev)
  m = clip( ((y[6]-y[0])/(MAX_NUM-1))^2 , 0, 1-eps )   — eliptički modul²
  φ_0 = arctan(y[0]-yp[0])
  φ_i = arctan(y[i]-y[i-1])
  E = 2π Σ_i y[i] * E(φ_i | m)
  gde je E(φ|m) nepotpuni eliptički integral II vrste (scipy ellipeinc)
  — Abelova eliptička geometrija umesto Euklidovog √(1+(y')²).

Forecast: Abel-sredina na nizu E (isto kao abel_1_v1 na S):
  r = SEED/(SEED+1) = 39/40
  E_next_hat = (1-r) Σ_j r^j E[n-1-j]

Invert E→C isti kao surface_s (pretraga po grešci + SEED tie-break).
CSV: loto_2949 i loto_plus_1705.
"""

from itertools import combinations
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.special import ellipeinc

SEED = 39
N_PICK = 7
MAX_NUM = 39
MIN_HIST = 100
ABEL_R = float(SEED) / float(SEED + 1)  # 39/40
M_EPS = 1e-15

ROOT = Path(__file__).resolve().parent
CSV_LOTO = ROOT.parent / "data" / "loto7_4654_k58_loto_2949.csv"
CSV_PLUS = ROOT.parent / "data" / "loto7_4654_k58_loto_plus_1705.csv"
CSV_PATH = CSV_LOTO

POS_LO = np.arange(1, N_PICK + 1, dtype=int)
POS_HI = POS_LO + (MAX_NUM - N_PICK)


def load_draws(path: Path = CSV_PATH) -> np.ndarray:
    raw = np.loadtxt(path, delimiter=",", dtype=int)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)
    assert raw.shape[1] == N_PICK, raw.shape
    assert raw.min() >= 1 and raw.max() <= MAX_NUM
    return raw


def elliptic_E(prev: np.ndarray, last: np.ndarray) -> float:
    """Eliptički skalar E(prev,last) — Abel II vrsta umesto surface √."""
    y = np.sort(last.astype(np.float64))
    yp = np.sort(prev.astype(np.float64))
    span = (y[-1] - y[0]) / float(MAX_NUM - 1)
    m = float(np.clip(span * span, 0.0, 1.0 - M_EPS))
    d0 = y[0] - yp[0]
    s = y[0] * float(ellipeinc(np.arctan(d0), m))
    for i in range(1, N_PICK):
        d = y[i] - y[i - 1]
        s += y[i] * float(ellipeinc(np.arctan(d), m))
    return float(2.0 * np.pi * s)


def elliptic_E_sorted(yp: np.ndarray, y: np.ndarray) -> float:
    span = (y[-1] - y[0]) / float(MAX_NUM - 1)
    m = float(np.clip(span * span, 0.0, 1.0 - M_EPS))
    d0 = y[0] - yp[0]
    s = y[0] * float(ellipeinc(np.arctan(d0), m))
    for i in range(1, N_PICK):
        d = y[i] - y[i - 1]
        s += y[i] * float(ellipeinc(np.arctan(d), m))
    return float(2.0 * np.pi * s)


def series_E(draws: np.ndarray) -> np.ndarray:
    n = len(draws)
    out = np.empty(n, dtype=np.float64)
    out[0] = elliptic_E(draws[0], draws[0])
    for t in range(1, n):
        out[t] = elliptic_E(draws[t - 1], draws[t])
    return out


def _fit_predict_abel(E: np.ndarray) -> float:
    """Abel-sredina niza E, r=SEED/(SEED+1)."""
    n = len(E)
    if n < 1:
        return 0.0
    r = ABEL_R
    abel = 0.0
    rj = 1.0
    for j in range(n):
        abel += rj * float(E[n - 1 - j])
        rj *= r
    abel *= 1.0 - r
    return float(abel)


def valid_positions(combo: Tuple[int, ...]) -> bool:
    return all(int(POS_LO[i]) <= combo[i] <= int(POS_HI[i]) for i in range(N_PICK))


def invert_E_to_combo(prev_draw: np.ndarray, E_target: float) -> Tuple[List[int], float]:
    yp = np.sort(prev_draw.astype(np.float64))
    best_combo: Tuple[int, ...] | None = None
    best_E = 0.0
    best_key: Tuple[float, int, Tuple[int, ...]] | None = None
    for comb in combinations(range(1, MAX_NUM + 1), N_PICK):
        if not valid_positions(comb):
            continue
        y = np.asarray(comb, dtype=np.float64)
        e = elliptic_E_sorted(yp, y)
        err = abs(e - E_target)
        seed_tie = (sum(comb) * SEED) % 97
        key = (err, seed_tie, comb)
        if best_key is None or key < best_key:
            best_key = key
            best_combo = comb
            best_E = e
    if best_combo is None:
        raise RuntimeError("nema kandidata")
    return list(best_combo), best_E


def predict_next(draws: np.ndarray) -> dict:
    E = series_E(draws)
    assert len(E) == len(draws)
    E_hat = _fit_predict_abel(E)
    nxt, E_match = invert_E_to_combo(draws[-1], E_hat)
    return {
        "E": E,
        "E_last": float(E[-1]),
        "E_next_hat": float(E_hat),
        "method": "abel_elliptic",
        "abel_r": ABEL_R,
        "next": nxt,
        "E_match": E_match,
        "last_combo": draws[-1].tolist(),
    }


def _print_one(label: str, csv_path: Path, r: dict) -> None:
    _, counts = np.unique(np.round(r["E"], 12), return_counts=True)
    n_dup = int(np.sum(counts > 1))
    print(f"=== {label} ===")
    print("csv:             ", csv_path.name)
    print("csv rows:        ", len(r["E"]))
    print("last combo:      ", r["last_combo"])
    print("E_last (float64):", format(r["E_last"], ".12f"))
    print("method:          ", r["method"])
    print("E_next_hat:      ", format(r["E_next_hat"], ".12f"))
    print("E_match:         ", format(r["E_match"], ".12f"))
    print("E hist dup@12dp: ", n_dup)
    print(f"next_{label}:     ", r["next"])


def main() -> None:
    draws_loto = load_draws(CSV_LOTO)
    draws_plus = load_draws(CSV_PLUS)
    assert len(draws_loto) >= MIN_HIST + 2
    assert len(draws_plus) >= MIN_HIST + 2

    r_loto = predict_next(draws_loto)
    r_plus = predict_next(draws_plus)

    _print_one("loto", CSV_LOTO, r_loto)
    print()
    _print_one("loto_plus", CSV_PLUS, r_plus)
    print()
    print("next_loto:      ", r_loto["next"])
    print("next_loto_plus: ", r_plus["next"])


if __name__ == "__main__":
    main()



########################################################################################



"""
RUN:

=== loto ===
csv:              loto7_4654_k58_loto_2949.csv
csv rows:         2949
last combo:       [6, 8, 12, 22, 30, 36, 38]
E_last (float64): 977.765118701325
method:           abel_elliptic
E_next_hat:       907.284585485921
E_match:          907.284616536311
E hist dup@12dp:  0
next_loto:      [5, 8, 15, 18, 29, 36, 37]

=== loto_plus ===
csv:              loto7_4654_k58_loto_plus_1705.csv
csv rows:         1705
last combo:       [3, 6, 9, 13, 18, 20, 21]
E_last (float64): 574.815527454826
method:           abel_elliptic
E_next_hat:       868.888771249623
E_match:          868.888752967059
E hist dup@12dp:  0
next_loto_plus:      [4, 11, 13, 19, 20, 27, 36]

next_loto:       [5, 8, 15, 18, 29, 36, 37]
next_loto_plus:  [4, 11, 13, 19, 20, 27, 36]
"""



########################################################################################



"""
TEST:

Backtest Abel elipticke (n−1):

Loto (2948 → actual 2949)

pred: [3, 8, 17, 23, 27, 38, 39]
actual: [6, 8, 12, 22, 30, 36, 38]
HIT: False
· 2/7 (8, 38)
E_next_hat: 905.477392326553
E_match: 905.477348399692


Loto Plus (1704 → actual 1705)

pred: [2, 16, 17, 18, 24, 35, 39]
actual: [3, 6, 9, 13, 18, 20, 21]
HIT: False
· 1/7 (18)
E_next_hat: 876.429110834104
E_match: 876.429157795391


Backtest Abel elipticke (n−2):

Loto (2947 → actual 2948)

pred: [5, 9, 10, 12, 29, 33, 35]
actual: [7, 15, 20, 26, 28, 30, 39]
HIT: False
· 0/7
E_next_hat: 899.719773527461
E_match: 899.719732769745


Loto Plus (1703 → actual 1704)

pred: [1, 8, 15, 20, 35, 36, 38]
actual: [7, 8, 14, 15, 17, 23, 32]
HIT: False
· 2/7 (8, 15)
E_next_hat: 877.809538379804
E_match: 877.809565683143


Backtest Abel elipticke (n−3):

Loto (2946 → actual 2947)

pred: [5, 9, 11, 15, 20, 29, 34]
actual: [1, 4, 7, 20, 27, 29, 39]
HIT: False
· 2/7 (20, 29)
E_next_hat: 903.158571814237
E_match: 903.158570350017


Loto Plus (1702 → actual 1703)

pred: [5, 7, 14, 16, 19, 28, 33]
actual: [4, 5, 6, 11, 12, 18, 28]
HIT: False
· 2/7 (5, 28)
E_next_hat: 885.167214469017
E_match: 885.167227133978
"""



########################################################################################



"""
ANALIZA — abel_2_elipticke.py:

1. Ulaz — dva čista CSV-a: Loto (2949) i Plus (1705). 

2. Skalar E — nova mapa (umesto surface S):
   y = sort(last), yp = sort(prev)
   m = clip(((y[6]-y[0])/(MAX_NUM-1))^2, 0, 1-eps)
   φ_0 = arctan(y[0]-yp[0]),  φ_i = arctan(y[i]-y[i-1])
   E = 2π Σ_i y[i] * E(φ_i | m)
   E(φ|m) = nepotpuni eliptički integral II vrste (scipy.ellipeinc).

3. Niz E — E[t] = elliptic_E(draws[t-1], draws[t]).

4. Forecast — Abel-sredina na E, r = 39/40:
   E_next_hat = (1-r) Σ_j r^j E[n-1-j]
   (isti filter kao abel_1_v1, drugačiji skalar).

5. Invert — E→C: pretraga kombinacija, min |E-E_target|, SEED tie-break → jedan next.

6. Izlaz — next_loto i next_loto_plus.


Razlika od Abel 1 / surface: mapa je eliptička (II vrsta), ne √(1+(y')²) ni Abel na S.

Bitno: invert radi (E_match ≈ E_next_hat); HIT False meri forecast.

Backtest: n−1 Loto 2/7, Plus 1/7; n−2 Loto 0/7, Plus 2/7; n−3 oba 2/7.
"""



########################################################################################



"""
BELESKE:

qiskit7/abel_2_elipticke.py

mapa: eliptički integral II vrste E(φ|m) umesto surface √
forecast: Abel-sredina na nizu E (r=39/40)
isti invert / CSV / ispis (E_next_hat / E_match)



Redosled rada (Abel → loto), jači prvi:
  1. Abelova suma / transformacija na nizu S → S_next_hat → invert  (ovo)
  2. Eliptičke / Abelove funkcije — nova mapa kombinacije → skalar, pa forecast + invert
  3. Abelova grupa — komutativna operacija na brojevima/parovima → skor → next
  (Abel-Ruffini / kvintika — ne u ovom redu.)
"""



########################################################################################