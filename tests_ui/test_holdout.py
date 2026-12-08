"""Tests du test hors échantillon (holdout) : découpage des données, entraînement, évaluation, app.

À lancer depuis la racine du repo :

    .venv\\Scripts\\python tests_ui\\test_holdout.py            # tout (≈ 3 à 6 min)
    .venv\\Scripts\\python tests_ui\\test_holdout.py --rapide   # sans les 2 petits entraînements réels

- Découpage : les parties train / test se suivent sans trou ni recouvrement, et les features de
  la partie train sont IDENTIQUES à celles calculées sans les données de la partie test (aucune
  fuite du futur). L'environnement d'entraînement ne voit jamais une heure de la partie test.
- Deux vrais petits entraînements (AAPL seul, quelques milliers de pas, sans WandB) lancés comme
  l'app le fait (runs.create_run + runs.launch) dans runs/ui_test_ho_e2e_* : un avec test, un sans
  (non-régression). Puis la page « Rejouer » sur la partie test du modèle obtenu.
- Pages Suivi / Comparer / Lancer avec des faux runs runs/ui_test_ho_* (make_fake_run.py).
- Tout ce qui est créé est supprimé à la fin : dossiers ui_test_*, entrées du cache buy & hold
  ajoutées pour AAPL seul. Les vrais runs ne sont que LUS : on vérifie qu'aucun fichier n'a
  changé, ni aucune entrée existante du cache. WandB est bloqué (faux module).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
import types
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests_ui"))
os.chdir(ROOT)

# ----------------------------------------------------------------------------- WandB bloqué
WANDB_CALLS: list[tuple] = []


def _wandb_forbidden(what: str):
    def call(*args, **kwargs):
        WANDB_CALLS.append((what, args, kwargs))
        raise RuntimeError(f"wandb.{what} appelé pendant les tests : interdit")
    return call


_fake_wandb = types.ModuleType("wandb")
for _name in ("Api", "init", "login", "finish", "log"):
    setattr(_fake_wandb, _name, _wandb_forbidden(_name))
sys.modules["wandb"] = _fake_wandb  # AVANT tout import de stan_sac / de l'app

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from make_fake_run import make_fake_run  # noqa: E402
from stan_sac import runs as R  # noqa: E402
from stan_sac.config import CACHE_DIR, TrainConfig  # noqa: E402
from stan_sac.io_utils import atomic_write_json, read_json  # noqa: E402
from stan_sac_ui import backend as B  # noqa: E402
from stan_sac_ui import compare_data as CD  # noqa: E402

APP = str(ROOT / "app_sac.py")
LAUNCH = "stan_sac_ui/page_launch.py"
MONITOR = "stan_sac_ui/page_monitor.py"
COMPARE = "stan_sac_ui/page_compare.py"
REPLAY = "stan_sac_ui/page_replay.py"
RUNS = ROOT / "runs"
PREFIX = "ui_test_"
TIMEOUT = 60
AAPL = "data/yfinance-AAPL-1h.pkl"
BH_CACHE = CACHE_DIR / "buy_and_hold.json"
HO = 0.2
E2E_HOLDOUT = "ui_test_ho_e2e_test"
E2E_CLASSIC = "ui_test_ho_e2e_classique"
FAKE_DONE = "ui_test_ho_done"
FAKE_TRAIN = "ui_test_ho_training"
FAKE_CLASSIC = "ui_test_ho_classic"


# ----------------------------------------------------------------------------- helpers
def texts(at: AppTest) -> str:
    out = []
    for coll in (at.title, at.header, at.subheader, at.markdown, at.caption, at.info, at.success,
                 at.warning, at.error, at.code):
        out += [str(e.value) for e in coll]
    out += [f"{m.label} {m.value}" for m in at.metric]
    return "\n".join(out)


def check_no_exception(at: AppTest, where: str) -> None:
    excs = [e.value for e in at.exception]
    assert not excs, f"{where} : exception(s) dans l'app : {excs}"


def close(a, b, rel=1e-9) -> bool:
    return abs(float(a) - float(b)) <= rel * max(1.0, abs(float(b)))


def fake(name: str, state: str, **kw) -> Path:
    assert name.startswith(PREFIX), name
    d = make_fake_run(name, state, **kw)
    st = json.loads((d / "status.json").read_text(encoding="utf-8"))
    st["wandb_url"] = None
    (d / "status.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
    return d


def cleanup_dirs() -> None:
    for d in RUNS.iterdir():
        if d.is_dir() and d.name.lower().startswith("ui_test_ho_"):
            shutil.rmtree(d, ignore_errors=True)


def real_runs_fingerprint() -> dict:
    """Taille + date + md5 des fichiers des vrais runs terminés (lecture seule prouvée)."""
    out = {}
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir() or d.name.startswith(("_", ".")) or d.name.lower().startswith(PREFIX):
            continue
        out[str(d)] = "dossier"
        if not (d / "final_eval.json").exists():
            continue  # run peut-être en cours chez l'utilisateur
        for f in sorted(p for p in d.rglob("*") if p.is_file()):
            st = f.stat()
            out[str(f)] = (st.st_size, st.st_mtime_ns, hashlib.md5(f.read_bytes()).hexdigest())
    return out


def cache_entries() -> dict:
    c = read_json(BH_CACHE)
    return c if isinstance(c, dict) else {}


def remove_test_cache_keys() -> list[str]:
    """Retire du cache buy & hold les entrées créées par les tests (data_glob = AAPL seul)."""
    cache = cache_entries()
    keys = [k for k in cache if json.loads(k).get("data_glob") == AAPL]
    if keys:
        for k in keys:
            cache.pop(k)
        atomic_write_json(BH_CACHE, cache, indent=1)
    return keys


def aapl_split():
    """AAPL seul (data_glob du test de bout en bout) : données prétraitées, date de coupe, indice
    de la 1re heure de test. Avec un seul dataset, la coupe garde exactement ≈ HO de ses heures."""
    from stan_sac import holdout as H
    from stan_sac.features import preprocess
    raw = pd.read_pickle(ROOT / AAPL)
    full = preprocess(raw)
    t = H.cutoff_date([str(ROOT / AAPL)], HO)
    cut = int(np.searchsorted(full.index.values, t.to_datetime64(), side="left"))
    return raw, full, cut


# =========================================================================== config
def test_config():
    cfg = TrainConfig(run_name="x")
    assert cfg.holdout == 0.0 and cfg.selection_part() == "full" and cfg.test_start() is None
    old = TrainConfig.from_dict({"run_name": "vieux", "timesteps": 1000})  # vieille config sans holdout
    assert old.holdout == 0.0 and old.validate() == []
    ho = TrainConfig.from_dict({"run_name": "x", "holdout": "0.2"})
    assert ho.holdout == 0.2 and ho.selection_part() == "train" and ho.validate() == []
    assert TrainConfig.from_dict(ho.to_dict()).holdout == 0.2, "aller-retour JSON"
    for bad in (-0.1, 0.05, 0.51, 1.0, float("nan")):
        errs = TrainConfig(run_name="x", holdout=bad).validate()
        assert any("holdout" in e for e in errs), (bad, errs)
    assert TrainConfig(run_name="x", holdout=0.5).validate() == []
    assert TrainConfig(run_name="x", holdout=0.1).validate() == []
    # durée d'épisode plus longue que les données (gym_trading_env planterait au 1er reset)
    errs = TrainConfig(run_name="x", episode_len=3400).validate()
    assert any("Durée d'un épisode trop longue" in e for e in errs), errs
    errs = TrainConfig(run_name="x", holdout=0.2, episode_len=2500).validate()
    assert any("partie entraînement la plus courte" in e for e in errs), errs
    assert TrainConfig(run_name="x", holdout=0.2, episode_len=2400).validate() == []


# =========================================================================== découpage
def test_split_all_datasets():
    """Sur les 9 vrais datasets : une même date de coupe T, partition exacte, aucune heure de test
    (de n'importe quel actif) avant une heure d'entraînement (de n'importe quel actif)."""
    from stan_sac import holdout as H
    from stan_sac.features import preprocess
    cfg = TrainConfig(run_name="x", holdout=HO)
    t = cfg.test_start()
    assert t is not None and t == H.cutoff_date(cfg.datasets(), HO)
    shares, lines, train_ends, test_starts = [], [], [], []
    for path in cfg.datasets():
        full = preprocess(pd.read_pickle(path))
        tr, te = H.split_by_date(full, t, "train"), H.split_by_date(full, t, "test")
        assert len(tr) + len(te) == len(full)
        assert full.iloc[:len(tr)].equals(tr) and full.iloc[len(tr):].equals(te)
        assert tr.index.max() < t <= te.index.min(), Path(path).stem
        assert len(te) >= H.MIN_TEST_HOURS, (Path(path).stem, len(te))
        assert H.split_by_date(full, None, "train") is full and H.split_by_date(full, t, "full") is full
        train_ends.append(tr.index.max())
        test_starts.append(te.index.min())
        shares.append(len(te) / len(full))
        lines.append(f"{Path(path).stem.split('-')[1]} {100 * len(te) / len(full):.0f} %")
    assert max(train_ends) < min(test_starts), "une heure de test d'un actif avant une heure d'entraînement d'un autre"
    assert HO - 0.01 <= np.mean(shares) <= HO, np.mean(shares)  # en moyenne HO de chaque dataset en test
    # plus de test = coupe plus tôt
    dates = [H.cutoff_date(cfg.datasets(), h) for h in (0.1, 0.2, 0.3, 0.5)]
    assert dates == sorted(dates, reverse=True), dates
    for bad_part, cut in (("test", None), ("valid", t)):
        try:
            H.split_by_date(full, cut, bad_part)
        except ValueError:
            pass
        else:
            raise AssertionError(f"split_by_date({bad_part!r}, cutoff={cut}) aurait dû échouer")
    return f"coupe au {t:%d/%m/%Y %H:%M} ; test : " + ", ".join(lines)


def test_no_lookahead():
    """Les features de la partie train ne dépendent pas des prix de la période test : on les
    recalcule en supprimant AVANT le preprocess toutes les données à partir de la date de coupe."""
    from stan_sac import envs
    from stan_sac.features import preprocess
    t = TrainConfig(run_name="x", holdout=HO).test_start()
    for name in ("data/yfinance-AAPL-1h.pkl", "data/binance-BTCUSD-1h.pkl", "data/yfinance-EURUSD-1h.pkl"):
        raw = pd.read_pickle(ROOT / name).sort_index()
        tr = envs.preprocess_part(raw, t, "train")
        tr_blind = preprocess(raw[raw.index < t].copy())
        cols = [c for c in tr.columns if "feature" in c]
        assert tr.index.equals(tr_blind.index), name
        diff = np.abs(tr[cols].to_numpy(dtype=float) - tr_blind[cols].to_numpy(dtype=float)).max()
        assert diff < 1e-5, (name, diff)


def test_train_env_never_sees_test():
    """L'env d'entraînement (MultiDatasetTradingEnv) ne charge que les heures avant la date de coupe."""
    from stan_sac import envs
    from stan_sac.features import preprocess
    cfg = TrainConfig(run_name="x", holdout=HO, use_wandb=False)
    t = cfg.test_start()
    names, train_parts = set(), set()
    for path in cfg.datasets():
        full = preprocess(pd.read_pickle(path))
        tr = full[full.index < t]
        names.add(Path(path).name)
        train_parts.add((len(tr), tr.index[0], tr.index[-1]))
    np.random.seed(0)
    env = envs.make_train_env(cfg)
    # dataset chargé à la construction de l'env (avant tout reset ; TradingEnv écrase alors son
    # nom par « Stock ») : ce doit être exactement la partie train d'un des datasets
    u = env.unwrapped
    assert (len(u.df), u.df.index[0], u.df.index[-1]) in train_parts, (len(u.df), u.df.index[-1])
    seen = set()
    # chaque reset charge le dataset le moins utilisé (tirage au hasard en cas d'égalité ; celui
    # chargé à la construction compte déjà une fois) : 3 tours pour les voir tous
    for _ in range(3 * len(names)):
        env.reset()
        u = env.unwrapped
        assert u.df.index.max() < t, (u.name, u.df.index.max(), t)
        assert (len(u.df), u.df.index[0], u.df.index[-1]) in train_parts, u.name
        for _ in range(5):
            env.step(env.action_space.sample())
        assert pd.Timestamp(u.historical_info["date", -1]) < t
        seen.add(u.name)
    assert seen == names, f"datasets vus : {sorted(seen)}"
    # sans holdout : l'env voit tout l'historique (comportement d'avant inchangé)
    env0 = envs.make_train_env(TrainConfig(run_name="x", data_glob=AAPL, use_wandb=False))
    env0.reset()
    assert env0.unwrapped.df.index.max() == preprocess(pd.read_pickle(ROOT / AAPL)).index.max()


def test_evaluate_parts_and_cache_keys():
    from stan_sac import evaluation as E
    raw, full, cut = aapl_split()
    cfg = TrainConfig(run_name="x", data_glob=AAPL, holdout=HO)
    assert abs((len(full) - cut) / len(full) - HO) < 0.002, (cut, len(full))
    res = {p: E.evaluate(E.constant_policy(1.0), cfg, part=p) for p in ("full", "train", "test")}
    name = "yfinance-AAPL-1h"
    for p, (a, b) in {"full": (0, len(full) - 1), "train": (0, cut - 1), "test": (cut, len(full) - 1)}.items():
        row = res[p].loc[name]
        assert row["start"] == full.index[a].strftime("%Y-%m-%dT%H:%M:%S"), (p, row["start"])
        assert row["end"] == full.index[b].strftime("%Y-%m-%dT%H:%M:%S"), (p, row["end"])
    # buy & hold : rendement total = train × (heure entre la fin du train et le début du test, que
    # ni l'une ni l'autre partie ne joue) × test, à un achat près (0,1 % de frais en plus)
    v = {p: res[p].loc[name, "portfolio_valuation"] for p in res}
    gap = float(full["close"].iloc[cut] / full["close"].iloc[cut - 1])
    assert abs(v["train"] * gap * v["test"] / 1000 / v["full"] - 1) < 0.002, (v, gap)
    # clés du cache : inchangées sans holdout (le cache existant reste valable)
    legacy = json.dumps({"data_glob": "data/*.pkl", "deadband": 0.1, "position_range": [0.0, 1.0]}, sort_keys=True)
    assert E._bh_key(TrainConfig(run_name="x")) == legacy
    assert E._bh_key(TrainConfig(run_name="x"), "train") == legacy  # train sans holdout = tout
    assert legacy in cache_entries(), "l'entrée buy & hold existante doit toujours être trouvée"
    k_train, k_test = E._bh_key(cfg, "train"), E._bh_key(cfg, "test")
    assert len({k_train, k_test, E._bh_key(cfg)}) == 3 and '"part": "test"' in k_test
    assert json.loads(k_test)["test_start"] == full.index[cut].strftime("%Y-%m-%dT%H:%M:%S"), k_test
    # même clé côté app (backend recopie la logique sans importer gym_trading_env)
    fake_cache = {k: {"rows": [{"dataset": name, "portfolio_valuation": i}]}
                  for i, k in enumerate((E._bh_key(cfg), k_train, k_test), start=1)}
    real_read = B.R.read_json
    try:
        B.R.read_json = lambda path: fake_cache if Path(path) == B.BH_CACHE else real_read(path)
        d = cfg.to_dict()
        assert B.bh_per_dataset(d, "full") == {name: 1.0}
        assert B.bh_per_dataset(d, "train") == {name: 2.0}
        assert B.bh_per_dataset(d, "test") == {name: 3.0}
        assert B.bh_cached(d)
        assert not B.bh_cached({**d, "holdout": 0.3})
        assert B.bh_per_dataset({**d, "holdout": 0.0}, "test") == {}
    finally:
        B.R.read_json = real_read


def test_typical_eval_seconds():
    """Une évaluation faite sur la partie train est ramenée à une évaluation complète
    (duration_full_s) ; sans cette valeur, elle est ignorée."""
    real = R.RUNS_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        runs = (("a", 0.0, [{"duration_s": 100.0}, {"duration_s": 100.0}]),
                ("b", 0.2, [{"duration_s": 80.0, "duration_full_s": 100.0, "part": "train"},
                            {"duration_s": 80.0, "duration_full_s": 100.0, "part": "train"},
                            {"duration_s": 5.0, "part": "train"}]))  # ancienne ligne sans conversion
        for name, holdout, rows in runs:
            (tmp / name).mkdir()
            (tmp / name / "config.json").write_text(json.dumps({"data_glob": "data/*.pkl", "holdout": holdout}))
            (tmp / name / "evals.jsonl").write_text("\n".join(json.dumps(dict(r, step=i)) for i, r in enumerate(rows)) + "\n")
        try:
            R.RUNS_DIR = tmp
            secs, n = R.typical_eval_seconds("data/*.pkl", 999.0)
        finally:
            R.RUNS_DIR = real
    assert n == 4 and close(secs, 100.0), (secs, n)


# =========================================================================== compare_data
def _final(values, bhs, train_values=None, train_bhs=None):
    ds = ["x-AAA-1h", "x-BBB-1h"]

    def rows(vals, bh):
        return [{"dataset": d, "portfolio_valuation": v, "buy_and_hold": b, "market_return_%": 0.0,
                 "bankrupt": False, "mean_position": 1.0, "trades_%": 1.0} for d, v, b in zip(ds, vals, bh)]
    out = {"score": float(np.mean(values)), "buy_and_hold": float(np.mean(bhs)), "per_dataset": rows(values, bhs)}
    if train_values is not None:
        out.update(eval_part="test", holdout=HO, test_start="2025-05-26T14:00:00",
                   train={"score": float(np.mean(train_values)), "buy_and_hold": float(np.mean(train_bhs)),
                          "per_dataset": rows(train_values, train_bhs)})
    return out


def test_compare_data():
    t0 = datetime(2026, 12, 8, 10, 0).astimezone()
    cfg = {"reward": "excess_return", "position_range": [0.0, 2.0], "deadband": 0.1, "seed": 0}
    classic = CD.make_record("classique", dict(cfg, run_name="classique"), _final([2000, 1000], [1500, 1000]),
                             "finished", "Terminé", t0)
    # test : agent 1100 / 900 vs B&H 1000 / 1000 -> score 1000, écart 0 % ; entraînement 1500 / 1100
    # vs 1000 / 1000 -> score 1300, écart +30 %
    h0 = CD.make_record("ho0", dict(cfg, run_name="ho0", holdout=HO),
                        _final([1100, 900], [1000, 1000], [1500, 1100], [1000, 1000]), "finished", "Terminé", t0)
    h1 = CD.make_record("ho1", dict(cfg, run_name="ho1", holdout=HO, seed=1),
                        _final([1200, 1000], [1000, 1000], [1400, 1000], [1000, 1000]), "finished", "Terminé",
                        t0 + timedelta(minutes=1))
    assert not CD.is_holdout(classic) and CD.is_holdout(h0) and CD.holdout_of(h0) == HO
    assert CD.normalize_config({"run_name": "v"})["holdout"] == 0.0, "vieille config : holdout = 0"
    assert CD.setting_text("holdout", 0.2) == "20 %" and CD.setting_text("holdout", 0.0) == "non"
    df = CD.holdout_table([h0, h1])
    r0 = df[df["Run"] == "ho0"].iloc[0]
    assert close(r0["Test : agent"], 1000) and close(r0["Test : écart vs B&H (%)"], 0.0)
    assert close(r0["Entraînement : agent"], 1300) and close(r0["Entraînement : écart vs B&H (%)"], 30.0)
    assert close(r0["Écart test − entraînement (points)"], -30.0) and close(r0["Part test (%)"], 20.0)
    assert r0["Test : datasets battus (/2)"] == 1 and r0["Test à partir du"] == "26/05/2025"
    # exclusion d'un dataset : appliquée aux deux parties
    r0x = CD.holdout_table([h0], excluded=["x-BBB-1h"]).iloc[0]
    assert close(r0x["Test : agent"], 1100) and close(r0x["Entraînement : agent"], 1500)
    groups = CD.make_groups([h0, h1])
    assert len(groups) == 1 and len(groups[0]["records"]) == 2, "même réglages sauf la seed : un groupe"
    g = CD.holdout_groups_table(groups).iloc[0]
    # test : 1000 et 1100 -> moyenne 1050 ; écarts 0 et +10 % -> 5 % ; entraînement +30 et +20 -> 25 %
    assert close(g["Test : moyenne"], 1050) and close(g["Test : écart moyen vs B&H (%)"], 5.0)
    assert close(g["Entraînement : écart moyen vs B&H (%)"], 25.0) and g["Battent le B&H en test"] == 1
    # un run classique et un run avec test ne sont jamais dans le même groupe
    assert len(CD.make_groups([classic, CD.make_record("c2", dict(cfg, run_name="c2", holdout=HO),
                                                       _final([1, 1], [1, 1], [1, 1], [1, 1]), "finished")])) == 2
    # run avec test sans partie « train » (vieux format) : pas de plantage, NaN côté entraînement
    h2 = CD.make_record("ho2", dict(cfg, run_name="ho2", holdout=HO), _final([1000, 1000], [1000, 1000]),
                        "finished", "Terminé", t0)
    assert math.isnan(CD.holdout_table([h2]).iloc[0]["Entraînement : agent"])


# =========================================================================== pages (faux runs)
def test_pages_fake_runs():
    fake(FAKE_DONE, "finished", holdout=HO, seed=3)
    fake(FAKE_TRAIN, "training", holdout=HO, seed=4)
    fake(FAKE_CLASSIC, "finished", seed=5)
    real_prefixes = CD.TEST_PREFIXES
    CD.TEST_PREFIXES = ("test_",)  # pour que les faux runs ui_test_* soient sélectionnés par défaut
    try:
        # --- Suivi : run avec test terminé
        at = AppTest.from_file(APP, default_timeout=TIMEOUT)
        at.session_state["selected_run"] = FAKE_DONE
        at.run(timeout=TIMEOUT)
        check_no_exception(at, "suivi (run avec test terminé)")
        t = texts(at)
        for needle in ("Run avec test hors échantillon", "Score test", "Dernière éval. (entraînement)",
                       "Buy & hold (entraînement)", "Résultat final : test hors échantillon",
                       "Score sur la période test (à partir du 26/05/2025, jamais vue)",
                       "Toutes les heures à partir du **26/05/2025**", "à l'entraînement →", "partie entraînement"):
            assert needle in t, f"« {needle} » absent de la page de suivi"
        labels = [o for o in at.selectbox(key="monitor_run").options if o.startswith(FAKE_DONE)]
        assert labels and "score test" in labels[0], labels
        final = json.loads((RUNS / FAKE_DONE / "final_eval.json").read_text(encoding="utf-8"))
        score_metric = next(m for m in at.metric if m.label == "Score test")
        assert score_metric.value.replace(" ", "") == f"{final['score']:,.0f}".replace(",", ""), score_metric.value
        # --- Suivi : run avec test en cours
        at.session_state["selected_run"] = FAKE_TRAIN
        at.selectbox(key="monitor_run").set_value(
            next(o for o in at.selectbox(key="monitor_run").options if o.startswith(FAKE_TRAIN))).run(timeout=TIMEOUT)
        check_no_exception(at, "suivi (run avec test en cours)")
        assert "Évaluations sur les 9 datasets (partie entraînement)" in texts(at)

        # --- Comparer : le run avec test est à part, jamais dans le tableau principal
        at = AppTest.from_file(APP, default_timeout=TIMEOUT)
        at.run(timeout=TIMEOUT)
        at.switch_page(COMPARE).run(timeout=TIMEOUT)
        check_no_exception(at, "comparer (avec runs avec test)")
        main = next(d.value for d in at.dataframe if "Score final" in d.value.columns)
        assert FAKE_CLASSIC in set(main["Run"]) and FAKE_DONE not in set(main["Run"]) \
            and FAKE_TRAIN not in set(main["Run"])
        assert FAKE_DONE not in at.multiselect(key="cmp_runs").options
        hold = next(d.value for d in at.dataframe if "Test : agent" in d.value.columns)
        assert set(hold["Run"]) >= {FAKE_DONE}, set(hold["Run"])
        row = hold[hold["Run"] == FAKE_DONE].iloc[0]
        assert abs(row["Test : agent"] - final["score"]) < 0.51, (row["Test : agent"], final["score"])
        assert abs(row["Entraînement : agent"] - final["train"]["score"]) < 0.51
        ms = at.multiselect(key="cmp_runs_holdout")
        assert FAKE_DONE in ms.options and FAKE_DONE in ms.value, (ms.options, ms.value)
        assert "Test hors échantillon" in texts(at)
        keys = [c.proto.id for c in at.get("plotly_chart")]
        assert len(keys) >= 5, keys  # groupes, runs, carte + écart train/test, carte test
        # aucun run avec test sélectionné : message, pas d'erreur
        ms.set_value([]).run(timeout=TIMEOUT)
        check_no_exception(at, "comparer (aucun run avec test sélectionné)")
        assert "Sélectionne au moins un run avec test" in texts(at)

        # --- Comparer : uniquement des runs avec test (load_records simulé)
        real_load = CD.load_records
        try:
            recs = [r for r in real_load(state_fn=B.effective_state) if r["name"] == FAKE_DONE]
            CD.load_records = lambda **kw: recs
            at = AppTest.from_file(APP, default_timeout=TIMEOUT)
            at.run(timeout=TIMEOUT)
            at.switch_page(COMPARE).run(timeout=TIMEOUT)
            check_no_exception(at, "comparer (seulement des runs avec test)")
            assert "Aucun run classique" in texts(at) and "Test hors échantillon" in texts(at)
            assert any("Test : agent" in d.value.columns for d in at.dataframe)
        finally:
            CD.load_records = real_load

        # --- Lancer : l'option se règle, le récapitulatif la montre (aucun lancement)
        at = AppTest.from_file(APP, default_timeout=TIMEOUT)
        at.run(timeout=TIMEOUT)
        at.switch_page(LAUNCH).run(timeout=TIMEOUT)
        check_no_exception(at, "lancer")
        assert at.toggle(key="cfg_holdout_on").value is False
        assert at.slider(key="cfg_holdout_pct").disabled and at.slider(key="cfg_holdout_pct").value == 20
        assert at.slider(key="cfg_holdout_pct").min == 10
        assert "test hors échantillon :" not in texts(at)
        at.toggle(key="cfg_holdout_on").set_value(True).run(timeout=TIMEOUT)
        check_no_exception(at, "lancer (test activé)")
        assert not at.slider(key="cfg_holdout_pct").disabled
        t = texts(at)
        assert "test hors échantillon : non → **20 % des données**" in t, t[-2000:]
        assert "1 sur la partie test" in t
        start = TrainConfig(run_name="x", holdout=HO).test_start()
        assert f"Test : toutes les heures à partir du **{start:%d/%m/%Y}**" in t, t[-1500:]
        assert "des heures des cryptos" in t and "pour les actions, indices et or" in t
        at.slider(key="cfg_holdout_pct").set_value(30).run(timeout=TIMEOUT)
        assert "**30 % des données**" in texts(at)
        assert not at.button(key="btn_launch").disabled  # config valide (on ne lance pas)
        at.button(key="btn_launch")  # (pas de clic : aucun vrai entraînement ici)
    finally:
        CD.TEST_PREFIXES = real_prefixes


# =========================================================================== vrais petits entraînements
def _e2e_config(name: str, holdout: float) -> TrainConfig:
    return TrainConfig(run_name=name, data_glob=AAPL, holdout=holdout, timesteps=3_000, learning_starts=500,
                       eval_every=1_500, episode_len=240, buffer_size=10_000, batch_size=64, use_wandb=False,
                       torch_threads=2, seed=7, notes="test automatique (tests_ui/test_holdout.py)")


def _wait(run_dirs: list[Path], timeout: float = 900) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        states = [(read_json(d / "status.json") or {}).get("state") for d in run_dirs]
        if all(s in ("finished", "stopped", "error") for s in states):
            return
        time.sleep(2)
    raise AssertionError(f"entraînements pas finis après {timeout} s : {states}")


def test_e2e_training():
    from stan_sac import envs
    from stan_sac import evaluation as E
    _, full, cut = aapl_split()
    test_start = full.index[cut].strftime("%Y-%m-%dT%H:%M:%S")
    assert TrainConfig.from_dict(_e2e_config(E2E_HOLDOUT, HO).to_dict()).test_start().strftime(
        "%Y-%m-%dT%H:%M:%S") == test_start
    dirs = []
    for name, h in ((E2E_HOLDOUT, HO), (E2E_CLASSIC, 0.0)):
        d = Path(R.create_run(_e2e_config(name, h)))
        R.launch(d)  # même chemin que le bouton « Lancer » de l'app
        dirs.append(d)
    _wait(dirs)
    d_ho, d_cl = dirs
    for d in dirs:
        st = read_json(d / "status.json")
        assert st["state"] == "finished", (d.name, st.get("error"), (d / "train.log").read_text(encoding="utf-8")[-3000:])

    # --- run avec test
    st, fe = read_json(d_ho / "status.json"), read_json(d_ho / "final_eval.json")
    evals = R.read_jsonl(d_ho / "evals.jsonl")
    assert fe["eval_part"] == "test" and fe["selection_part"] == "train" and fe["holdout"] == HO
    assert fe["test_start"] == test_start and st["test_start"] == test_start, (fe["test_start"], st["test_start"])
    assert all(e.get("duration_full_s", 0) > e["duration_s"] for e in evals), evals
    assert evals and all(e["part"] == "train" for e in evals), evals
    row = fe["per_dataset"][0]
    assert row["start"] == test_start and row["end"] == full.index[-1].strftime("%Y-%m-%dT%H:%M:%S"), row
    tr = fe["train"]["per_dataset"][0]
    assert tr["start"] == full.index[0].strftime("%Y-%m-%dT%H:%M:%S") and tr["end"] < test_start, tr
    # le score retenu à l'entraînement est celui du modèle choisi (le test n'a servi à rien choisir)
    chosen_train = fe["score_model_best"] if fe["model"] == "model_best" else fe["score_model"]
    assert close(fe["train"]["score"], chosen_train), (fe["train"]["score"], chosen_train)
    if fe["score_model_best"] is not None:
        assert fe["model"] == ("model_best" if fe["score_model_best"] > fe["score_model"] else "model")
    # buy & hold de la partie test = politique constante 1.0 sur la partie test
    cfg = TrainConfig.load(d_ho / "config.json")
    bh_test = E.evaluate(E.constant_policy(1.0), cfg, part="test")["portfolio_valuation"].mean()
    assert close(fe["buy_and_hold"], bh_test) and close(row["buy_and_hold"], bh_test)
    assert close(st["buy_and_hold_test"], bh_test) and st["eval_part"] == "train"
    assert close(st["final_score"], fe["score"]) and "score test" in st["message"]
    # le modèle retenu rejoué sur la partie test redonne exactement le score
    model_path = d_ho / f"{fe['model']}.zip"
    rp = E.replay(str(model_path), "AAPL", cfg, part="test")
    assert close(rp["portfolio"].iloc[-1], row["portfolio_valuation"], 1e-6), (rp["portfolio"].iloc[-1], row)
    assert rp.index[0].strftime("%Y-%m-%dT%H:%M:%S") == test_start

    # --- run classique : format d'avant + champs ajoutés, rien sur le test
    fe_c = read_json(d_cl / "final_eval.json")
    assert fe_c["eval_part"] == "full" and "train" not in fe_c and fe_c["holdout"] == 0.0
    assert fe_c["test_start"] is None
    assert all(e["part"] == "full" for e in R.read_jsonl(d_cl / "evals.jsonl"))
    assert fe_c["per_dataset"][0]["start"] == full.index[0].strftime("%Y-%m-%dT%H:%M:%S")
    bh_full = E.evaluate(E.constant_policy(1.0), TrainConfig.load(d_cl / "config.json"))["portfolio_valuation"].mean()
    assert close(fe_c["buy_and_hold"], bh_full)

    # --- page Rejouer : partie test du modèle avec test
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["selected_run"] = E2E_HOLDOUT
    at.run(timeout=TIMEOUT)
    at.switch_page(REPLAY).run(timeout=TIMEOUT)
    check_no_exception(at, "rejouer")
    sb = at.selectbox(key="replay_model")
    label = next(o for o in sb.options if o.startswith(E2E_HOLDOUT) and "retenu" in o)
    sb.set_value(label).run(timeout=TIMEOUT)
    seg =next(w for w in at.get("button_group") if w.key == "replay_part")
    assert seg.value == "test", seg.value
    at.button(key="replay_go").click().run(timeout=180)
    check_no_exception(at, "rejouer (partie test)")
    t = texts(at)
    assert "Période test — du " + datetime.fromisoformat(test_start).strftime("%d/%m/%Y") in t, t[:1500]
    # un modèle sans test n'a pas le choix de la période
    sb.set_value(next(o for o in sb.options if o.startswith(E2E_CLASSIC))).run(timeout=TIMEOUT)
    assert not [w for w in at.get("button_group") if w.key == "replay_part"]
    return (f"test : score {fe['score']:.0f} vs B&H {fe['buy_and_hold']:.0f} ; "
            f"entraînement {fe['train']['score']:.0f} vs {fe['train']['buy_and_hold']:.0f} ({fe['model']})")


# =========================================================================== main
def main() -> int:
    quick = "--rapide" in sys.argv
    tests = [
        ("config : holdout, validation, vieilles configs", test_config),
        ("découpage des 9 datasets", test_split_all_datasets),
        ("aucune fuite du futur dans les features", test_no_lookahead),
        ("l'env d'entraînement ne voit jamais la partie test", test_train_env_never_sees_test),
        ("évaluation par partie + clés du cache buy & hold", test_evaluate_parts_and_cache_keys),
        ("durée typique d'une évaluation", test_typical_eval_seconds),
        ("comparaison : runs avec test", test_compare_data),
        ("pages Suivi / Comparer / Lancer (faux runs)", test_pages_fake_runs),
    ]
    if not quick:
        tests.append(("2 vrais petits entraînements (avec / sans test) + Rejouer", test_e2e_training))
    before = real_runs_fingerprint()
    cache_before = cache_entries()
    failures = 0
    try:
        for name, fn in tests:
            t0 = time.time()
            try:
                res = fn()
                print(f"OK    {name}" + (f" ({res})" if isinstance(res, str) else "") + f"  [{time.time() - t0:.1f} s]",
                      flush=True)
            except Exception:
                failures += 1
                print(f"ECHEC {name}", flush=True)
                traceback.print_exc()
    finally:
        cleanup_dirs()
        removed = remove_test_cache_keys()
    after = real_runs_fingerprint()
    changed = [k for k in before if after.get(k) != before[k]]
    cache_after = cache_entries()
    cache_changed = [k for k in cache_before if json.loads(k).get("data_glob") != AAPL
                     and cache_after.get(k) != cache_before[k]]
    for label, bad in (("fichiers de vrais runs modifiés", changed), ("entrées du cache modifiées", cache_changed),
                       ("appels WandB", WANDB_CALLS),
                       ("dossiers de test restants", [d.name for d in RUNS.iterdir()
                                                       if d.name.lower().startswith("ui_test_ho_")])):
        if bad:
            failures += 1
            print(f"ECHEC {label} : {bad}")
        else:
            print(f"OK    aucun(e) {label}")
    print(f"(entrées de cache de test retirées : {len(removed)})")
    total = len(tests) + 4
    print(f"\n{total - failures}/{total} tests OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
