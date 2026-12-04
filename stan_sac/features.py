"""Features (copie exacte de la partie 2 du notebook sac_stan.ipynb).

L'agent ne voit que les colonnes dont le nom contient `feature` (+ 2 features
ajoutées par l'env : sa position demandée et sa position réelle).

Règles :
- jamais de données futures : uniquement des fenêtres glissantes sur le passé ;
- indépendantes de l'échelle du prix : rendements et ratios, divisés par la volatilité ;
- clippées dans [-5, 5].

Les ~170 premières heures de chaque dataset servent à « chauffer » les fenêtres
glissantes et sont retirées.
"""

import numpy as np

CLIP = 5.0
VOL_WINDOW = 168  # 1 semaine


def rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def preprocess(df):
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")].dropna()

    close = df["close"].astype(float)
    log_close = np.log(close)
    ret1 = log_close.diff()
    vol = ret1.rolling(VOL_WINDOW).std().replace(0, np.nan)  # volatilité horaire sur 1 semaine

    # Tendance : rendements sur 1 h, 6 h, 1 j, 3 j (en nombre d'écarts-types attendus)
    for h in (1, 6, 24, 72):
        df[f"feature_ret_{h}"] = log_close.diff(h) / (vol * np.sqrt(h))

    # Risque : volatilité récente vs habituelle, et niveau de volatilité
    df["feature_vol_ratio"] = ret1.rolling(24).std() / vol - 1
    df["feature_vol_level"] = (np.log(vol) + 6) / 2

    # Position du prix par rapport à ses moyennes mobiles (1 j, 1 semaine)
    for w in (24, 168):
        df[f"feature_close_sma_{w}"] = np.log(close / close.rolling(w).mean()) / (vol * np.sqrt(w))

    # Momentum : RSI dans [-1, 1], MACD normalisé
    df["feature_rsi_14"] = (rsi(close) - 50) / 50
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    df["feature_macd"] = macd / close / vol / 10
    df["feature_macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close / vol

    # Amplitude de la bougie (high - low) par rapport à la volatilité
    df["feature_hl_range"] = np.log(df["high"] / df["low"]) / vol - 1

    # Volume relatif à sa moyenne de la semaine (0 si pas de volume : CAC40, EURUSD, STOXX50)
    lv = np.log1p(df["volume"].astype(float))
    df["feature_volume_z"] = ((lv - lv.rolling(VOL_WINDOW).mean())
                              / lv.rolling(VOL_WINDOW).std().replace(0, np.nan)).fillna(0)

    # Heure de la journée (ouverture/fermeture des marchés)
    df["feature_hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["feature_hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)

    cols = [c for c in df.columns if "feature" in c]
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=cols)
    df[cols] = df[cols].clip(-CLIP, CLIP).astype(np.float32)
    return df
