"""Tests de la page « Comparer les runs » (stan_sac_ui/page_compare.py + compare_data.py).

À lancer depuis la racine du repo :

    .venv\\Scripts\\python tests_ui\\test_compare.py

1. Tests unitaires de compare_data.py sur des données synthétiques (valeurs attendues
   calculées à la main dans les commentaires).
2. AppTest de la page sur les VRAIS runs de runs/ (lecture seule : on vérifie à la fin
   qu'aucun fichier des vrais runs n'a changé).
3. AppTest avec des faux runs « ui_test_cmp_* » (créés puis supprimés) et des états vides.
Aucun entraînement n'est lancé, aucun appel WandB.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests_ui"))
os.chdir(ROOT)

from streamlit.testing.v1 import AppTest  # noqa: E402

from stan_sac.config import TrainConfig  # noqa: E402
from stan_sac_ui import compare_data as CD  # noqa: E402

APP = str(ROOT / "app_sac.py")
COMPARE = "stan_sac_ui/page_compare.py"
TIMEOUT = 60
FAKES = ("ui_test_cmp_done", "ui_test_cmp_train")
FINWIN = "ui_test_cmp_finwin"   # run vu pendant son évaluation finale (test_page_run_finishing)
DOGE = "binance-DOGEEUR-1h"
LEVIER = "marché · positions 0–2 · deadband 0,10"
MARCHE = "marché · positions 0–1 · deadband 0,10"
NB = chr(0x202F)  # séparateur de milliers de fmt.py (espace fine insécable)


# Éléments de la partie principale de la page Comparer (sans la section « Test hors échantillon »,
# qui n'apparaît que s'il existe des runs avec test)
MAIN_CHARTS = ("cmp_fig_groups", "cmp_fig_runs", "cmp_fig_heatmap")
MAIN_DOWNLOADS = ("cmp_dl_runs", "cmp_dl_groups", "cmp_dl_detail")


def keyed(at, kind: str, keys) -> list:
    """Éléments `kind` (plotly_chart, download_button...) dont la clé Streamlit est dans `keys`."""
    return [e for e in at.get(kind) if str(getattr(e.proto, "id", "")).rsplit("-", 1)[-1] in keys]


def close(a, b, tol=1e-6) -> bool:
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


# =========================================================================== données synthétiques
DS = ["x-AAA-1h", "x-BBB-1h", "x-CCC-1h"]
BH = [2000.0, 1000.0, 1500.0]          # buy & hold par dataset -> moyenne 1500
TRADES = [1.0, 2.0, 3.0]               # -> moyenne 2 %
POS = [0.5, 1.0, 1.5]                  # -> moyenne 1.0 (100 %)
CFG_A = {"reward": "excess_return", "position_range": [0.0, 2.0], "deadband": 0.1, "trade_penalty": 0.005,
         "timesteps": 100_000, "seed": 0, "eval_every": 50_000, "torch_threads": 4, "use_wandb": True,
         "wandb_project": "devenir-riche", "notes": ""}
T0 = datetime(2026, 12, 5, 10, 0).astimezone()


def final(values, bh=BH):
    rows = [{"dataset": d, "portfolio_valuation": v, "buy_and_hold": b, "market_return_%": 100 * (b / 1000 - 1),
             "bankrupt": False, "mean_position": p, "trades_%": t}
            for d, v, b, p, t in zip(DS, values, bh, POS, TRADES)]
    return {"score": sum(values) / len(values), "buy_and_hold": sum(bh) / len(bh), "per_dataset": rows}


def rec(name, cfg, values=None, state="finished", minutes=0, raw_final=None):
    fin = raw_final if raw_final is not None else (final(values) if values is not None else None)
    return CD.make_record(name, dict(cfg, run_name=name), fin, state, state,
                          T0 + timedelta(minutes=minutes))


def synthetic():
    A0 = rec("A0", CFG_A, [3000, 900, 1500], minutes=0)        # score 1800
    A1 = rec("A1", dict(CFG_A, seed=1), [1800, 1200, 1500], minutes=1)   # score 1500 (= B&H : ne bat pas)
    # A2 : mêmes réglages « utiles » que A0, mais notes / WandB / threads différents
    A2 = rec("A2", dict(CFG_A, seed=2, notes="autre", use_wandb=False, torch_threads=8,
                        wandb_project="autre"), [6000, 1100, 1300], minutes=2)   # score 2800
    E = rec("E", dict(CFG_A, trade_penalty=0.01), [2500, 1000, 1500], minutes=3)   # 1666,67
    cfg_b = {k: v for k, v in CFG_A.items() if k != "reward"}   # vieille config sans "reward"
    B0 = rec("B0", dict(cfg_b, position_range=[0, 1]), [2000, 1000, 1500], minutes=4)   # 1500
    B1 = rec("B1", dict(cfg_b, position_range=[0.0, 1.0], reward="log_return", seed=1),
             [2200, 1000, 1500], minutes=5)   # 1566,67
    C = rec("C_en_cours", CFG_A, None, state="training", minutes=6)
    T = rec("test_x", CFG_A, [3000, 900, 1500], minutes=7)
    U = rec("ui_test_y", CFG_A, [3000, 900, 1500], minutes=8)
    S = rec("arrete", CFG_A, [3000, 900, 1500], state="stopped", minutes=9)
    return dict(A0=A0, A1=A1, A2=A2, E=E, B0=B0, B1=B1, C=C, T=T, U=U, S=S)


# =========================================================================== tests unitaires
def test_normalize_and_metrics():
    r = synthetic()
    # vieille config sans "reward" -> défaut "log_return" ; positions en floats
    assert r["B0"]["config"]["reward"] == "log_return"
    assert r["B0"]["config"]["position_range"] == [0.0, 1.0]
    m = CD.run_metrics(r["A0"])
    assert close(m["score"], 1800) and close(m["bh"], 1500)
    assert close(m["gap_pct"], 20.0)                     # 1800 / 1500 - 1
    assert m["n_beaten"] == 1 and m["n_datasets"] == 3   # 3000 > 2000 ; 900 < 1000 ; 1500 = 1500 (pas battu)
    assert close(m["trades_pct"], 2.0) and close(m["mean_position"], 1.0)
    assert close(m["bh_x2"], 2000)                       # mean(2*2000-1000, 2*1000-1000, 2*1500-1000)
    assert m["beats"] is True
    assert CD.run_metrics(r["A1"])["beats"] is False      # 1500 n'est pas > 1500
    assert CD.run_metrics(r["A2"])["n_beaten"] == 2       # 6000 > 2000 ; 1100 > 1000 ; 1300 < 1500
    # sans exclusion, le score recalculé = final_eval["score"]
    assert close(m["score"], r["A0"]["final"]["score"])
    # run sans évaluation finale : NaN partout, exclu
    mc = CD.run_metrics(r["C"])
    assert math.isnan(mc["score"]) and not CD.has_result(r["C"])


def test_exclusion():
    r = synthetic()
    m = CD.run_metrics(r["A0"], ["x-AAA-1h"])
    assert close(m["score"], 1200) and close(m["bh"], 1250)   # (900+1500)/2 ; (1000+1500)/2
    assert close(m["gap_pct"], -4.0)                          # 1200 / 1250 - 1
    assert m["n_beaten"] == 0 and m["n_datasets"] == 2
    assert close(m["bh_x2"], 1500)                            # mean(1000, 2000)
    assert close(m["trades_pct"], 2.5) and close(m["mean_position"], 1.25)
    # vieille évaluation sans détail par dataset : score global, mais rien si on exclut
    old = CD.make_record("old", CFG_A, {"score": 4000.0, "buy_and_hold": 3000.0}, "finished")
    assert close(CD.run_metrics(old)["score"], 4000) and close(CD.run_metrics(old)["gap_pct"], 100 / 3)
    assert math.isnan(CD.run_metrics(old, ["x-AAA-1h"])["score"])


def test_groups_and_stats():
    r = synthetic()
    sel = [r[k] for k in ("A0", "A1", "A2", "E", "B0", "B1", "C")]
    groups = CD.make_groups(sel)
    by_runs = {tuple(x["name"] for x in g["records"]): g for g in groups}
    assert set(by_runs) == {("A0", "A1", "A2"), ("E",), ("B0", "B1")}, list(by_runs)  # C (sans résultat) exclu
    # la pénalité varie entre les groupes -> elle apparaît dans les libellés
    assert by_runs[("A0", "A1", "A2")]["label"] == "marché · positions 0–2 · deadband 0,10 · pénalité 0,005"
    assert by_runs[("E",)]["label"] == "marché · positions 0–2 · deadband 0,10 · pénalité 0,01"
    assert by_runs[("B0", "B1")]["label"] == "portefeuille · positions 0–1 · deadband 0,10 · pénalité 0,005"
    # ordre stable = date de lancement du 1er run (A0 < E < B0)
    assert [g["records"][0]["name"] for g in groups] == ["A0", "E", "B0"]

    sA = CD.group_stats(by_runs[("A0", "A1", "A2")])
    # scores 1800, 1500, 2800 : moyenne 6100/3 = 2033,33 ; écarts -233,33 / -533,33 / +766,67
    # somme des carrés 926 666,67 / (n-1 = 2) = 463 333,33 -> écart-type 680,686
    assert sA["n"] == 3 and close(sA["mean"], 6100 / 3) and close(sA["std"], 680.6859285)
    assert close(sA["min"], 1500) and close(sA["max"], 2800) and sA["n_beats"] == 2
    assert close(sA["gap_pct"], 100 * (6100 / 3 / 1500 - 1))
    assert sA["seeds"] == [0, 1, 2]
    sE = CD.group_stats(by_runs[("E",)])
    assert sE["n"] == 1 and math.isnan(sE["std"]) and close(sE["mean"], 5000 / 3) and sE["n_beats"] == 1
    sB = CD.group_stats(by_runs[("B0", "B1")])
    # 1500 et 1566,67 : moyenne 1533,33, écart-type sqrt(2 × 33,33²) = 47,140 ; seul B1 bat 1500
    assert close(sB["mean"], 4600 / 3) and close(sB["std"], 47.1404521) and sB["n_beats"] == 1

    # exclusion de AAA dans le groupe A : 1200, 1350, 1200 ; B&H 1250
    sAx = CD.group_stats(by_runs[("A0", "A1", "A2")], ["x-AAA-1h"])
    assert close(sAx["mean"], 1250) and close(sAx["std"], 86.6025404) and sAx["n_beats"] == 1
    assert close(sAx["bh"], 1250)

    # sans le run E, la pénalité ne varie plus : libellé court
    g2 = CD.make_groups([r["A0"], r["A1"], r["B0"]])
    assert [g["label"] for g in g2] == ["marché · positions 0–2 · deadband 0,10",
                                        "portefeuille · positions 0–1 · deadband 0,10"]

    df = CD.groups_table(groups)
    assert list(df["Groupe"])[0].startswith("marché · positions 0–2") and list(df["Runs"]) == [3, 1, 2]
    assert df.iloc[0]["Moyenne ± écart-type"] == f"2{chr(0x202F)}033 ± 681"
    assert df.iloc[1]["Moyenne ± écart-type"] == f"1{chr(0x202F)}667"     # n = 1 : pas d'écart-type


def test_groups_eval_every_and_stopped():
    """eval_every change le résultat (model_best) : jamais dans le même groupe. Un run arrêté avant
    la fin n'est jamais groupé avec des runs allés au bout, et son libellé le dit."""
    def fin_steps(values, step, stopped):
        return dict(final(values), step=step, stopped_early=stopped)

    full = rec("full", CFG_A, raw_final=fin_steps([3000, 900, 1500], 100_000, False))          # 1800
    full1 = rec("full1", dict(CFG_A, seed=1), raw_final=fin_steps([1800, 1200, 1500], 100_000, False),
                minutes=1)                                                                     # 1500
    ev0 = rec("ev0", dict(CFG_A, seed=2, eval_every=0), raw_final=fin_steps([2400, 900, 1500], 100_000, False),
              minutes=2)                                                                       # 1600
    stop30 = rec("stop30k", dict(CFG_A, seed=3), raw_final=fin_steps([600, 450, 450], 30_000, True),
                 state="stopped", minutes=3)                                                   # 500
    stop30b = rec("stop30k_b", dict(CFG_A, seed=4), raw_final=fin_steps([900, 450, 450], 30_000, True),
                  state="stopped", minutes=4)                                                  # 600
    stop60 = rec("stop60k", dict(CFG_A, seed=5), raw_final=fin_steps([900, 900, 900], 60_000, True),
                 state="stopped", minutes=5)
    # arrêté (STOP) mais au bout de ses pas : complet, groupé normalement
    stop_end = rec("stop_end", dict(CFG_A, seed=6), raw_final=fin_steps([1800, 1200, 1500], 100_000, True),
                   state="stopped", minutes=6)
    # vieille évaluation sans « step » d'un run arrêté : « arrêté avant la fin »
    old_stop = rec("old_stop", dict(CFG_A, seed=7), [1500, 1500, 1500], state="stopped", minutes=7)

    assert CD.stopped_at(full) is None and CD.stopped_at(stop30) == 30_000 and CD.stopped_at(stop_end) is None
    assert CD.stopped_at(old_stop) == "?" and CD.stopped_at(rec("x", CFG_A, None, "training")) is None

    # 1) eval_every seul différent : deux groupes (avant : un seul groupe [full, ev0])
    g = CD.make_groups([full, ev0])
    assert [[x["name"] for x in gr["records"]] for gr in g] == [["full"], ["ev0"]], g
    assert [gr["label"] for gr in g] == [f"marché · positions 0–2 · deadband 0,10 · éval. tous les 50{NB}000 pas",
                                         "marché · positions 0–2 · deadband 0,10 · sans éval. intermédiaire"]
    diff = CD.differences_table([full, ev0])
    assert list(diff.loc["Évaluation tous les (pas)"]) == [f"50{NB}000", "0"], diff

    # 2) runs arrêtés : jamais avec les runs complets ; même nombre de pas -> même groupe
    g = CD.make_groups([full, full1, stop30, stop30b, stop60, stop_end, old_stop])
    by_runs = {tuple(x["name"] for x in gr["records"]): gr for gr in g}
    assert set(by_runs) == {("full", "full1", "stop_end"), ("stop30k", "stop30k_b"), ("stop60k",),
                            ("old_stop",)}, list(by_runs)
    assert by_runs[("full", "full1", "stop_end")]["label"] == "marché · positions 0–2 · deadband 0,10"
    assert by_runs[("stop30k", "stop30k_b")]["label"] == \
        f"marché · positions 0–2 · deadband 0,10 · arrêté à 30{NB}000 pas"
    assert by_runs[("old_stop",)]["label"] == "marché · positions 0–2 · deadband 0,10 · arrêté avant la fin"
    s_full = CD.group_stats(by_runs[("full", "full1", "stop_end")])
    assert s_full["n"] == 3 and close(s_full["mean"], 1600)            # (1800 + 1500 + 1500) / 3
    s30 = CD.group_stats(by_runs[("stop30k", "stop30k_b")])
    assert s30["n"] == 2 and close(s30["mean"], 550)                   # (500 + 600) / 2
    # le cas de la relecture : un run complet + un run arrêté à 30 000 pas -> 2 groupes, moyenne 1800 seule
    g = CD.make_groups([full, stop30])
    assert len(g) == 2 and close(CD.group_stats(g[0])["mean"], 1800) and g[0]["records"][0]["name"] == "full"
    # « Ce qui diffère » le signale même si les configs sont identiques (hors seed)
    diff = CD.differences_table([full, stop30])
    assert list(diff.loc["Fin de l'entraînement"]) == ["allé au bout", f"arrêté à 30{NB}000 pas"], diff
    assert "Fin de l'entraînement" not in CD.differences_table([full, full1]).index


def test_tables():
    r = synthetic()
    recs = list(r.values())
    assert CD.default_selection(recs) == ["A0", "A1", "A2", "E", "B0", "B1"]   # ni test_, ni ui_test_, ni arrêté
    df = CD.runs_table(recs)
    assert "Datasets battus (/3)" in df.columns and len(df) == len(recs)
    row_c = df[df["Run"] == "C_en_cours"].iloc[0]
    assert math.isnan(row_c["Score final"]) and row_c["État"] == "training"
    row_a = df[df["Run"] == "A0"].iloc[0]
    assert close(row_a["Écart vs B&H (%)"], 20) and close(row_a["Position moyenne (%)"], 100)
    assert row_a["Récompense"] == "Rendement par rapport au marché" and row_a["Positions"] == "0–2"
    assert "Datasets battus (/2)" in CD.runs_table(recs, ["x-AAA-1h"]).columns

    mat = CD.gap_matrix([r["A0"], r["C"]], [])
    assert list(mat.columns) == ["A0"] and list(mat.index) == DS
    assert close(mat.loc["x-AAA-1h", "A0"], 50) and close(mat.loc["x-BBB-1h", "A0"], -10)
    assert list(CD.gap_matrix([r["A0"]], ["x-AAA-1h"]).index) == ["x-BBB-1h", "x-CCC-1h"]

    det = CD.dataset_detail_table([r["A0"]], ["x-AAA-1h"], {"A0": "g"})
    assert len(det) == 3 and list(det["Inclus dans les moyennes"]) == ["non", "oui", "oui"]
    assert list(det["Bat le B&H"]) == ["oui", "non", "non"]

    diff = CD.differences_table([r["A0"], r["E"]])
    assert list(diff.index) == ["Pénalité par trade"] and list(diff.loc["Pénalité par trade"]) == ["0,005", "0,01"]
    diff2 = CD.differences_table([r["A0"], r["A2"]])
    assert set(diff2.index) == {"Seed", "Threads torch", "Suivi WandB", "WandB : projet"}, list(diff2.index)
    assert CD.differences_table([r["A0"]]).empty
    assert CD.differences_table([r["A0"], r["T"]]).empty       # mêmes réglages (hors nom et notes)

    csv = CD.to_csv_bytes(CD.groups_table(CD.make_groups([r["A0"], r["A1"]])))
    assert csv.startswith("﻿".encode("utf-8")) and b";" in csv
    assert "1650,0" in csv.decode("utf-8-sig")                   # moyenne (1800 + 1500) / 2, virgule décimale


# =========================================================================== AppTest
def texts(at: AppTest) -> str:
    out = []
    for coll in (at.title, at.header, at.subheader, at.markdown, at.caption, at.info, at.success,
                 at.warning, at.error):
        out += [str(e.value) for e in coll]
    return "\n".join(out)


def check_no_exception(at: AppTest, where: str) -> None:
    excs = [e.value for e in at.exception]
    assert not excs, f"{where} : exception(s) : {excs}"


def compare_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    at.switch_page(COMPARE).run(timeout=TIMEOUT)
    return at


def groups_df(at: AppTest):
    for d in at.dataframe:
        if "Groupe" in d.value.columns and "Moyenne" in d.value.columns:
            return d.value
    raise AssertionError("tableau des groupes introuvable")


def group_row(df, label: str):
    rows = df[df["Groupe"].str.startswith(label)]
    assert len(rows) == 1, f"groupe « {label} » : {len(rows)} ligne(s) ; groupes = {list(df['Groupe'])}"
    return rows.iloc[0]


def real_runs_fingerprint() -> dict:
    """Taille + date + hash des fichiers JSON des vrais runs (pour prouver la lecture seule)."""
    out = {}
    for d in (ROOT / "runs").iterdir():
        if not d.is_dir() or d.name.startswith(("_", ".", "ui_test_")):
            continue
        if not (d / "final_eval.json").exists():
            continue  # run en cours de l'utilisateur : ses fichiers bougent normalement
        for f in d.iterdir():
            if f.suffix in (".json", ".jsonl") and f.name != "status.json":
                st = f.stat()
                out[str(f)] = (st.st_size, st.st_mtime_ns, hashlib.md5(f.read_bytes()).hexdigest())
            elif f.name == "status.json":
                out[str(f)] = None  # peut bouger si un vrai run tourne : présence seulement
    return out


def expected_group(ref: str, excluded=()) -> tuple[list[str], float, float]:
    """Groupe de seeds du vrai run `ref`, recalculé ici depuis les fichiers (sans compare_data) :
    runs terminés, hors runs de test, dont config.json est identique à part seed / nom / notes /
    WandB / threads torch. Renvoie (noms, moyenne, écart-type n − 1) sur les datasets non exclus."""
    def useful(d: Path) -> dict:
        # clés absentes des vieilles configs (ex. holdout) = valeur par défaut, comme dans l'app
        cfg = {**TrainConfig(run_name="_").to_dict(), **json.loads((d / "config.json").read_text(encoding="utf-8"))}
        return {k: v for k, v in cfg.items()
                if k not in ("seed", "run_name", "notes", "use_wandb", "torch_threads") and not k.startswith("wandb_")}

    runs = ROOT / "runs"
    target = useful(runs / ref)
    names, scores = [], []
    for d in sorted(runs.iterdir()):
        if not d.is_dir() or d.name.startswith(("_", ".", "ui_test_", "test_")):
            continue
        if not (d / "final_eval.json").exists() or not (d / "config.json").exists():
            continue
        status = json.loads((d / "status.json").read_text(encoding="utf-8"))
        if status.get("state") != "finished" or useful(d) != target:
            continue
        fe = json.loads((d / "final_eval.json").read_text(encoding="utf-8"))
        rows = [r for r in fe["per_dataset"] if r["dataset"] not in excluded]
        names.append(d.name)
        scores.append(sum(r["portfolio_valuation"] for r in rows) / len(rows))
    std = statistics.stdev(scores) if len(scores) > 1 else float("nan")
    return names, statistics.mean(scores), std


def check_group(row, ref: str, excluded=()) -> list[str]:
    names, mean, std = expected_group(ref, excluded)
    assert int(row["Runs"]) == len(names), (row.to_dict(), names)
    assert set(row["Noms des runs"].split(", ")) == set(names), (row["Noms des runs"], names)
    assert abs(row["Moyenne"] - mean) < 0.01 and abs(row["Écart-type"] - std) < 0.01, (row.to_dict(), mean, std)
    return names


def test_page_real_runs():
    at = compare_app()
    check_no_exception(at, "page comparer (vrais runs)")
    txt = texts(at)
    for s in ("Comparer les runs", "Tous les runs", "Groupes de seeds", "Score par run", "Détail par dataset",
              "Ce qui diffère"):
        assert s in txt, f"section « {s} » absente"
    assert len(keyed(at, "plotly_chart", MAIN_CHARTS)) == 3, [e.proto.id for e in at.get("plotly_chart")]
    assert len(keyed(at, "download_button", MAIN_DOWNLOADS)) == 3, [e.proto.id for e in at.get("download_button")]
    runs_df = next(d.value for d in at.dataframe if "Run" in d.value.columns and "Score final" in d.value.columns)
    for name in ("stan_sac_levier2", "stan_sac_seed1", "stan_sac_deadband", "test_1204_175040"):
        assert name in set(runs_df["Run"]), name
    default = at.multiselect(key="cmp_runs").value
    assert "test_1204_175040" not in default and "stan_sac_levier2" in default, default

    g = groups_df(at)
    lev, mar = group_row(g, LEVIER), group_row(g, MARCHE)
    lev_names = check_group(lev, "stan_sac_levier2")
    assert {"stan_sac_levier2", "stan_sac_levier2_seed1", "stan_sac_levier2_seed2"} <= set(lev_names), lev_names
    mar_names = check_group(mar, "stan_sac_rendement_marche")
    assert {"stan_sac_rendement_marche", "stan_sac_seed1", "stan_sac_seed2"} <= set(mar_names), mar_names
    res = (f"levier 0–2 : {int(lev['Runs'])} runs, moyenne {lev['Moyenne']:.1f} ± {lev['Écart-type']:.1f} ; "
           f"marché 0–1 : {int(mar['Runs'])} runs, moyenne {mar['Moyenne']:.1f} ± {mar['Écart-type']:.1f}")

    at.multiselect(key="cmp_excluded").set_value([DOGE]).run(timeout=TIMEOUT)
    check_no_exception(at, "page comparer (sans DOGE)")
    assert any("DOGEEUR" in str(w.value) and "8 datasets au lieu de 9" in str(w.value) for w in at.warning)
    g = groups_df(at)
    lev = group_row(g, LEVIER)
    check_group(lev, "stan_sac_levier2", [DOGE])
    runs_df = next(d.value for d in at.dataframe if "Run" in d.value.columns and "Score final" in d.value.columns)
    assert "Datasets battus (/8)" in runs_df.columns
    return res + f" ; sans DOGEEUR : levier {lev['Moyenne']:.1f} ± {lev['Écart-type']:.1f}"


def _make_fakes():
    from make_fake_run import make_fake_run
    done = make_fake_run(FAKES[0], "finished", pid=os.getpid(), seed=3)
    st_path = done / "status.json"
    st = json.loads(st_path.read_text(encoding="utf-8"))
    st["wandb_url"] = None   # faux run : jamais d'URL WandB
    st_path.write_text(json.dumps(st), encoding="utf-8")
    train = make_fake_run(FAKES[1], "training", pid=os.getpid(), seed=4)
    st = json.loads((train / "status.json").read_text(encoding="utf-8"))
    st["wandb_url"] = None
    st["updated_at"] = datetime.now().isoformat(timespec="seconds")
    (train / "status.json").write_text(json.dumps(st), encoding="utf-8")


def _clean_fakes():
    for n in FAKES + (FINWIN,):
        shutil.rmtree(ROOT / "runs" / n, ignore_errors=True)


def test_page_fake_runs():
    """Faux runs : un terminé (« ui_test_ » -> pas sélectionné par défaut) et un en cours (sans
    évaluation finale -> dans le tableau, pas dans les choix). Puis un seul run, puis aucun."""
    _make_fakes()
    try:
        at = compare_app()
        check_no_exception(at, "comparer (faux runs)")
        runs_df = next(d.value for d in at.dataframe if "Run" in d.value.columns and "Score final" in d.value.columns)
        assert set(FAKES) <= set(runs_df["Run"])
        row = runs_df[runs_df["Run"] == FAKES[1]].iloc[0]
        assert row["État"] == "En cours" and math.isnan(row["Score final"]), row.to_dict()
        ms = at.multiselect(key="cmp_runs")
        assert FAKES[0] in ms.options and FAKES[1] not in ms.options
        assert FAKES[0] not in ms.value
        assert "Pas encore comparables" in texts(at) and FAKES[1] in texts(at)
        # un seul run sélectionné
        ms.set_value([FAKES[0]]).run(timeout=TIMEOUT)
        check_no_exception(at, "comparer (un seul run)")
        assert "Un seul run sélectionné" in texts(at)
        assert len(keyed(at, "plotly_chart", MAIN_CHARTS)) == 3
        g = groups_df(at)
        assert len(g) == 1 and int(g.iloc[0]["Runs"]) == 1 and math.isnan(g.iloc[0]["Écart-type"])
        # aucun run sélectionné
        at.multiselect(key="cmp_runs").set_value([]).run(timeout=TIMEOUT)
        check_no_exception(at, "comparer (aucun run sélectionné)")
        assert "Sélectionne au moins un run" in texts(at)
    finally:
        _clean_fakes()


def test_page_run_finishing():
    """Run vu pendant son évaluation finale (final_eval.json déjà écrit, WandB en cours d'envoi) :
    proposé mais pas sélectionné ; dès qu'il passe à « Terminé », il est ajouté à la sélection
    (même session, bouton Actualiser). Un run par défaut retiré par l'utilisateur n'est pas remis."""
    from make_fake_run import make_fake_run
    name = FINWIN
    real_prefixes = CD.TEST_PREFIXES
    CD.TEST_PREFIXES = ("test_",)  # ici seulement : un ui_test_* peut faire partie de la sélection par défaut
    d = make_fake_run(name, "finished", timesteps=20_000, seed=5)

    def set_state(state: str) -> None:
        st = json.loads((d / "status.json").read_text(encoding="utf-8"))
        st.update(state=state, pid=os.getpid(), wandb_url=None,
                  updated_at=datetime.now().isoformat(timespec="seconds"))
        (d / "status.json").write_text(json.dumps(st), encoding="utf-8")

    try:
        set_state("final_eval")   # final_eval.json existe déjà, process vivant (ce test)
        at = compare_app()
        check_no_exception(at, "comparer (run en évaluation finale)")
        ms = at.multiselect(key="cmp_runs")
        assert name in ms.options and name not in ms.value, (ms.options, ms.value)
        set_state("finished")
        at.button(key="cmp_refresh").click().run(timeout=TIMEOUT)
        check_no_exception(at, "comparer (run qui vient de finir)")
        assert name in at.multiselect(key="cmp_runs").value, "le run qui vient de finir doit être ajouté"
        # retiré par l'utilisateur : reste retiré après Actualiser
        at.multiselect(key="cmp_runs").unselect(name).run(timeout=TIMEOUT)
        at.button(key="cmp_refresh").click().run(timeout=TIMEOUT)
        assert name not in at.multiselect(key="cmp_runs").value, "un run retiré ne doit pas revenir"
    finally:
        CD.TEST_PREFIXES = real_prefixes
        shutil.rmtree(d, ignore_errors=True)


def test_page_empty_states():
    """Aucun run du tout, puis seulement un run sans évaluation finale (load_records simulé)."""
    real = CD.load_records
    try:
        CD.load_records = lambda **kw: []
        at = compare_app()
        check_no_exception(at, "comparer (aucun run)")
        assert "Aucun run pour l'instant" in texts(at)
        CD.load_records = lambda **kw: [CD.make_record("ui_test_vide", CFG_A, None, "training", "En cours")]
        at = compare_app()
        check_no_exception(at, "comparer (aucun résultat)")
        assert "n'a encore d'évaluation finale : rien à comparer" in texts(at)
    finally:
        CD.load_records = real


def main() -> int:
    tests = [
        ("normalisation + indicateurs d'un run", test_normalize_and_metrics),
        ("exclusion de datasets", test_exclusion),
        ("groupes de seeds + moyennes / écarts-types", test_groups_and_stats),
        ("groupes : eval_every compte, runs arrêtés à part", test_groups_eval_every_and_stopped),
        ("tableaux (runs, détail, différences, CSV)", test_tables),
        ("page sur les vrais runs (lecture seule)", test_page_real_runs),
        ("page avec faux runs (un seul run, aucun)", test_page_fake_runs),
        ("page : run qui finit pendant l'affichage", test_page_run_finishing),
        ("page : états vides", test_page_empty_states),
    ]
    before = real_runs_fingerprint()
    failures = 0
    try:
        for name, fn in tests:
            t0 = time.time()
            try:
                res = fn()
                print(f"OK    {name}" + (f" ({res})" if isinstance(res, str) else "") + f"  [{time.time() - t0:.1f} s]")
            except Exception:
                failures += 1
                print(f"ECHEC {name}")
                traceback.print_exc()
    finally:
        _clean_fakes()
    after = real_runs_fingerprint()
    changed = [k for k in before if k in after and before[k] != after[k]] + [k for k in before if k not in after]
    if changed:
        failures += 1
        print(f"ECHEC des fichiers de vrais runs ont changé : {changed}")
    else:
        print(f"OK    vrais runs intacts ({len(before)} fichiers vérifiés)")
    print(f"\n{len(tests) + 1 - failures}/{len(tests) + 1} tests OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
