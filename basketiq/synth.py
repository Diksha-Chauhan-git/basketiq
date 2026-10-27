"""SYNTHETIC retail transaction generator.

Used ONLY for development, testing and CI when the real UCI Online Retail II file is
not available. It mimics the raw schema (including cancellations, fees, guest
checkouts and duplicates) and plants themed product bundles plus customer
segments, so every stage of the pipeline can be exercised.

Results computed on this data are NOT evidence about real shoppers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

THEMES = {
    "TEA PARTY": ["TEAPOT", "TEACUP", "SAUCER", "SUGAR BOWL", "MILK JUG", "TEA STRAINER"],
    "BAKING": ["MIXING BOWL", "CAKE TIN", "ROLLING PIN", "APRON", "OVEN GLOVE", "COOKIE CUTTER SET"],
    "CANDLES": ["CANDLE HOLDER", "TEALIGHT SET", "SCENTED CANDLE", "CANDLE SNUFFER", "MATCH BOX"],
    "GARDEN": ["PLANT POT", "WATERING CAN", "GARDEN TROWEL", "SEED TRAY", "GARDEN GLOVES"],
    "STATIONERY": ["NOTEBOOK", "PENCIL CASE", "PEN SET", "STICKER SHEET", "ERASER SET", "RULER"],
    "PARTY": ["PAPER PLATES", "PAPER CUPS", "NAPKINS", "BUNTING", "BALLOON SET", "PARTY HAT"],
    "KIDS": ["LUNCH BOX", "WATER BOTTLE", "SCHOOL BAG", "SNACK BOX", "TOY CAR"],
    "BATHROOM": ["SOAP DISH", "TOOTHBRUSH HOLDER", "BATH MAT", "TOWEL SET", "LOOFAH"],
    "CHRISTMAS": ["BAUBLE SET", "TREE DECORATION", "STOCKING", "WREATH", "ADVENT CALENDAR"],
    "STORAGE": ["STORAGE JAR", "BREAD BIN", "BISCUIT TIN", "SPICE RACK", "RECIPE BOX"],
    "LIGHTING": ["FAIRY LIGHTS", "LANTERN", "NIGHT LIGHT", "LAMP SHADE", "STRING LIGHTS"],
    "GIFT WRAP": ["GIFT BAG", "GIFT TAG", "WRAPPING PAPER", "RIBBON", "GREETING CARD"],
}
STYLES = ["VINTAGE ROSE", "RETRO POLKA", "SCANDI BLUE", "JUNGLE GREEN", "GOLDEN STAR", "PINK FLORAL"]
MISC_ADJ = ["HANGING", "WOODEN", "CERAMIC", "METAL", "KNITTED", "GLASS", "ENAMEL", "RUSTIC"]
MISC_NOUN = ["HEART", "BIRD", "SIGN", "FRAME", "MAGNET", "KEYRING", "COASTER", "CUSHION",
             "DOORSTOP", "CLOCK", "MIRROR", "VASE", "TRAY", "HOOK", "BASKET"]
COUNTRIES = ["Germany", "France", "EIRE", "Spain", "Netherlands", "Belgium", "Switzerland", "Portugal"]

SEGMENTS = {  # share of customers, invoice weight, bundles per invoice (lo, hi), qty scale
    "wholesale": (0.08, 12.0, (2, 4), 6),
    "loyal": (0.22, 4.0, (1, 3), 2),
    "occasional": (0.50, 1.0, (1, 2), 1),
    "lapsed": (0.20, 1.5, (1, 2), 1),
}


def generate(seed: int = 42, n_customers: int = 2500, n_invoices: int = 22000,
             start: str = "2010-01-04", months: int = 23) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp(start)
    n_days = int(months * 30.4)

    # ---- products -------------------------------------------------------------
    products, bundle_items, code = [], {}, 10000
    for theme, nouns in THEMES.items():
        for style in STYLES:
            ids = []
            for noun in nouns:
                code += int(rng.integers(1, 4))
                suffix = rng.choice(["", "", "A", "B"])
                products.append((f"{code}{suffix}", f"{style} {noun}",
                                 float(np.clip(np.round(rng.lognormal(np.log(3.0), 0.6), 2), 0.29, 25))))
                ids.append(len(products) - 1)
            bundle_items[(theme, style)] = ids
    misc_ids = []
    for i in range(120):
        code += int(rng.integers(1, 4))
        products.append((f"{code}", f"{rng.choice(MISC_ADJ)} {rng.choice(MISC_NOUN)} {i % 9 + 1}",
                         float(np.clip(np.round(rng.lognormal(np.log(2.5), 0.6), 2), 0.29, 25))))
        misc_ids.append(len(products) - 1)
    codes = np.array([p[0] for p in products])
    descs = np.array([p[1] for p in products])
    prices = np.array([p[2] for p in products])
    misc_w = 1.0 / np.arange(1, len(misc_ids) + 1) ** 0.8
    misc_w /= misc_w.sum()
    themes = list(THEMES)

    # ---- customers --------------------------------------------------------------
    seg_names = list(SEGMENTS)
    seg_probs = np.array([SEGMENTS[s][0] for s in seg_names])
    cust_seg = rng.choice(len(seg_names), size=n_customers, p=seg_probs / seg_probs.sum())
    cust_w = np.array([SEGMENTS[seg_names[s]][1] for s in cust_seg]) * rng.lognormal(0, 0.4, n_customers)
    cust_w /= cust_w.sum()
    cust_ids = 12000 + np.arange(n_customers)
    cust_country = np.where(rng.random(n_customers) < 0.9, "United Kingdom",
                            rng.choice(COUNTRIES, n_customers))
    seg_theme_pref = {s: rng.dirichlet(np.full(len(themes), 0.6)) for s in range(len(seg_names))}
    cust_style = rng.dirichlet(np.full(len(STYLES), 0.5), size=n_customers)
    lapse_cut = int(n_days * 0.35)

    rows = []
    for i in range(n_invoices):
        c = int(rng.choice(n_customers, p=cust_w))
        seg = seg_names[cust_seg[c]]
        _, _, (lo, hi), qscale = SEGMENTS[seg]
        day = int(rng.integers(0, n_days))
        if rng.random() < 0.25:                       # Q4 seasonality
            day = int(rng.integers(int(n_days * 0.45), int(n_days * 0.5)))
        if seg == "lapsed" and day > lapse_cut:
            day = int(rng.integers(0, lapse_cut))
        ts = start_ts + pd.Timedelta(days=day, hours=int(rng.integers(8, 18)),
                                     minutes=int(rng.integers(0, 60)))
        pref = seg_theme_pref[cust_seg[c]].copy()
        xmas = themes.index("CHRISTMAS")
        pref[xmas] *= 4.0 if ts.month in (10, 11, 12) else 0.15
        pref /= pref.sum()

        chosen: set[int] = set()
        for _ in range(int(rng.integers(lo, hi + 1))):
            theme = themes[int(rng.choice(len(themes), p=pref))]
            style = STYLES[int(rng.choice(len(STYLES), p=cust_style[c]))]
            members = bundle_items[(theme, style)]
            picked = [m for m in members if rng.random() < 0.65]
            if len(picked) < 2:
                picked = list(rng.choice(members, 2, replace=False))
            chosen.update(int(p) for p in picked)
        for _ in range(int(rng.poisson(1.2))):
            if rng.random() < 0.6:
                chosen.add(int(rng.choice(misc_ids, p=misc_w)))
            else:
                chosen.add(int(rng.integers(0, len(products))))

        guest = rng.random() < 0.12
        inv = str(500000 + i)
        cust_val = np.nan if guest else float(cust_ids[c])
        country = "United Kingdom" if guest else cust_country[c]
        for p in chosen:
            qty = int(max(1, rng.poisson(1.5) * qscale + rng.integers(0, 2)))
            rows.append((inv, codes[p], descs[p], qty, ts, prices[p], cust_val, country))
        if rng.random() < 0.03:                        # postage fee row
            rows.append((inv, "POST", "POSTAGE", 1, ts, 15.0, cust_val, country))
        if rng.random() < 0.02 and chosen:             # a cancellation
            p = int(rng.choice(list(chosen)))
            rows.append(("C" + inv, codes[p], descs[p], -1, ts + pd.Timedelta(days=2),
                         prices[p], cust_val, country))

    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity",
                                     "InvoiceDate", "Price", "Customer ID", "Country"])
    dup = df.sample(frac=0.003, random_state=seed)
    return pd.concat([df, dup], ignore_index=True)
