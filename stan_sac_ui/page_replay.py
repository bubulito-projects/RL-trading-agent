"""Page « Rejouer un modèle » : l'agent entraîné (sans exploration) sur un dataset complet."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from stan_sac_ui import backend as B
from stan_sac_ui import charts as C
from stan_sac_ui import fmt as F

WINDOWS = {"1 semaine": 7, "1 mois": 30, "3 mois": 91}


@st.cache_data(max_entries=32, show_spinner=False)
def run_replay(model_path: str, mtime: float, dataset: str, cfg_json: str, part: str = "full") -> pd.DataFrame:
    """Rejoue le modèle sur tout le dataset, ou sur sa partie `part` ("train" / "test" d'un run
    avec test hors échantillon). Mis en cache : même modèle + dataset + partie = instantané."""
    from stan_sac.config import TrainConfig  # import lourd (gym_trading_env, torch) seulement ici
    from stan_sac.evaluation import replay
    cfg = TrainConfig.from_dict(json.loads(cfg_json))
    return replay(model_path, dataset, cfg, part=part)


def list_models() -> list[dict]:
    """Modèles disponibles : ceux des runs (runs/<nom>/model*.zip) puis l'ancien dossier models/."""
    out = []
    for r in B.run_summaries():
        final = B.read_json(Path(r["dir"]) / "final_eval.json")
        chosen = final.get("model") if isinstance(final, dict) else None
        for stem, desc in (("model_best", "meilleur checkpoint"), ("model", "modèle de fin")):
            p = Path(r["dir"]) / f"{stem}.zip"
            if p.exists() and p.stat().st_size > 1000:
                tag = " · retenu" if chosen == stem else ""
                out.append({"label": f"{r['name']} — {desc}{tag}", "path": p, "run": r["name"],
                            "cfg": B.load_run_config(Path(r["dir"])), "legacy": False})
    legacy = B.ROOT / "models"
    if legacy.is_dir():
        for p in sorted(legacy.glob("*.zip"), key=lambda q: q.stat().st_mtime, reverse=True):
            out.append({"label": f"models/{p.name} (notebook)", "path": p, "run": None, "cfg": {},
                        "legacy": True})
    return out


def dataset_names(cfg: dict) -> list[str]:
    try:
        return [Path(p).stem for p in B.TrainConfig.from_dict(cfg).datasets()]
    except Exception:
        return sorted(Path(p).stem for p in (B.ROOT / "data").glob("*.pkl"))


# =========================================================================== page
st.title("Rejouer un modèle")
st.caption("Fait jouer un modèle entraîné sur un dataset **complet**, sans exploration, exactement comme "
           "l'évaluation officielle (départ 100 % cash, frais 0,1 %, bande morte du run), puis montre "
           "heure par heure ce qu'il fait. Pour un run avec test hors échantillon, on peut aussi le faire "
           "jouer sur sa seule partie test (jamais vue) ou sa partie entraînement.")

models = list_models()
if not models:
    st.info("Aucun modèle sauvegardé pour l'instant : ils apparaissent à la fin d'un entraînement "
            "(runs/<nom>/model.zip) ou après la première évaluation intermédiaire (model_best.zip).",
            icon=":material/info:")
    st.stop()

labels = [m["label"] for m in models]
by_label = {m["label"]: m for m in models}
if st.session_state.get("replay_model") not in by_label:
    # par défaut : le modèle retenu du run sélectionné dans le suivi, sinon le premier
    sel_run = st.session_state.get("selected_run")
    pref = [m for m in models if sel_run and m["run"] == sel_run]
    pref.sort(key=lambda m: "retenu" not in m["label"])
    st.session_state["replay_model"] = (pref[0] if pref else models[0])["label"]

with st.container(horizontal=True, vertical_alignment="bottom", gap="small"):
    st.selectbox("Modèle", labels, key="replay_model", width=480,
                 help="« retenu » = le modèle gardé par l'évaluation finale du run.")
    model = by_label[st.session_state["replay_model"]]
    names = dataset_names(model["cfg"])
    if st.session_state.get("replay_dataset") not in names and names:
        st.session_state["replay_dataset"] = names[0]
    st.selectbox("Dataset", names, key="replay_dataset", format_func=F.dataset_label, width=220)
    go_btn = st.button("Rejouer", type="primary", icon=":material/play_arrow:", key="replay_go")

holdout = B.holdout_of(model["cfg"])
_start = B.test_start(model["cfg"]) if holdout > 0 else None
_start_txt = f"{_start:%d/%m/%Y}" if _start is not None else "?"
PART_LABELS = {"test": f"Période test (à partir du {_start_txt}, jamais vue)",
               "train": f"Partie entraînement (avant le {_start_txt}, déjà vue)", "full": "Tout l'historique"}
if holdout > 0:
    if st.session_state.get("replay_part") not in PART_LABELS:
        st.session_state["replay_part"] = "test"
    part = st.segmented_control(
        "Période jouée", list(PART_LABELS), format_func=PART_LABELS.get, key="replay_part",
        help="Ce run a gardé la fin des données (à partir d'une même date pour les 9 datasets) pour un test hors "
             "échantillon. Chaque partie est jouée comme un dataset à part : départ à 1 000, 100 % cash.") or "test"
else:
    part = "full"

if model["legacy"]:
    st.caption("Modèle de l'ancien notebook : les réglages d'environnement par défaut actuels sont utilisés "
               "(bande morte 0,10, positions 0 → 1).")

cfg = B.TrainConfig.from_dict(model["cfg"]).to_dict()
for k in ("run_name", "notes"):  # sans effet sur le replay (et run_name change à chaque appel par défaut)
    cfg.pop(k, None)
req = {"path": str(model["path"]), "mtime": model["path"].stat().st_mtime,
       "dataset": st.session_state["replay_dataset"], "cfg": json.dumps(cfg, sort_keys=True), "part": part}
if go_btn:
    st.session_state["replay_req"] = req
current = st.session_state.get("replay_req")
if current != req:
    st.info("Choisis un modèle et un dataset puis clique sur **Rejouer** (≈ 2 s pour AAPL, ≈ 30 s pour BTC).",
            icon=":material/play_circle:")
    st.stop()

try:
    with st.spinner(f"L'agent joue sur {F.dataset_label(current['dataset'])}…"):
        df = run_replay(current["path"], current["mtime"], current["dataset"], current["cfg"],
                        current.get("part", "full"))
except Exception as exc:
    st.error(f"Impossible de rejouer ce modèle : {type(exc).__name__}: {exc}", icon=":material/error:")
    st.stop()

if df is None or df.empty:
    st.warning("Le replay n'a renvoyé aucune donnée.")
    st.stop()

# --------------------------------------------------------------------------- résumé
pos = df["position"].to_numpy(dtype=float)
pf, bh = df["portfolio"].to_numpy(dtype=float), df["buy_and_hold"].to_numpy(dtype=float)
n_trades = int(np.sum(np.diff(pos) != 0))
cols = st.columns(5)
cols[0].metric("Agent (valeur finale)", F.num(pf[-1]), F.pct(100 * (pf[-1] / pf[0] - 1), 1, sign=True), border=True)
cols[1].metric("Buy & hold", F.num(bh[-1]), F.pct(100 * (bh[-1] / bh[0] - 1), 1, sign=True), border=True)
cols[2].metric("Écart vs buy & hold", F.pct(100 * (pf[-1] / bh[-1] - 1), 1, sign=True), border=True,
               help="(valeur finale de l'agent / valeur finale du buy & hold − 1)")
cols[3].metric("Trades", F.num(n_trades), f"{F.pct(100 * n_trades / max(1, len(pos) - 1), 1)} des heures",
               delta_color="off", delta_arrow="off", border=True)
cols[4].metric("Position moyenne", F.pct(100 * float(pos.mean()), 0), border=True,
               help="0 % = tout en cash, 100 % = tout investi.")

period_name = {"test": "Période test", "train": "Partie entraînement"}.get(current.get("part"), "Toute la période")
st.markdown(f"**{period_name} — du {F.day(df.index[0])} au {F.day(df.index[-1])} ({F.num(len(df))} heures)**")
st.plotly_chart(C.overview_figure(list(df.index), pf, bh, height=280), key="replay_overview",
                config=C.PLOTLY_CONFIG)

# --------------------------------------------------------------------------- zoom
st.subheader("Zoom : heure par heure", divider="gray")
dmin, dmax = df.index[0].to_pydatetime(), df.index[-1].to_pydatetime()
c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
with c1:
    win = st.segmented_control("Fenêtre", list(WINDOWS), default="1 mois", key="replay_window") or "1 mois"
days = timedelta(days=WINDOWS[win])
if dmax - dmin > days:
    with c2:
        # Bornes indépendantes de la fenêtre : Streamlit recrée le curseur (et le remet à la fin)
        # quand min_value / max_value changent ; on borne donc la date dans le code.
        end = st.slider("Fin de la fenêtre (fais glisser pour avancer dans le temps)",
                        min_value=dmin, max_value=dmax, value=dmax, step=timedelta(days=1),
                        format="DD/MM/YYYY", key="replay_end")
    end = max(end, dmin + days)
    start = end - days
else:
    start, end = dmin, dmax
w = df[(df.index >= start) & (df.index <= end)]
if len(w) < 2:
    st.info("Pas assez de données dans cette fenêtre.")
    st.stop()
w_pf = w["portfolio"].to_numpy(dtype=float)
w_bh = w["buy_and_hold"].to_numpy(dtype=float)
# portefeuille et buy & hold ramenés à 1 000 au début de la fenêtre, pour comparer sur la période
scale_pf, scale_bh = 1000 / w_pf[0], 1000 / w_bh[0]
title = (f"{F.dataset_label(current['dataset'])} — du {F.day(w.index[0])} au {F.day(w.index[-1])} · "
         f"agent {F.pct(100 * (w_pf[-1] / w_pf[0] - 1), 1, sign=True)}, "
         f"buy & hold {F.pct(100 * (w_bh[-1] / w_bh[0] - 1), 1, sign=True)} sur la fenêtre")
fig = C.agent_figure(list(w.index), w["close"].to_numpy(), w["position"].to_numpy(), w_pf * scale_pf,
                     w_bh * scale_bh,
                     deadband=float(cfg["deadband"]) if cfg.get("deadband") is not None else 0.1,
                     position_range=cfg.get("position_range") or (0.0, 1.0), title=title, height=660)
st.plotly_chart(fig, key="replay_detail", config=C.PLOTLY_CONFIG)
st.caption("Dans le zoom, l'agent et le buy & hold repartent de 1 000 au début de la fenêtre. "
           "▲ = l'agent augmente sa position (achète), ▼ = il la réduit (vend).")
