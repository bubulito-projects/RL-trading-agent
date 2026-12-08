"""Tests de l'app Streamlit (app_sac.py) avec streamlit.testing (AppTest).

À lancer depuis la racine du repo :

    .venv\\Scripts\\python tests_ui\\test_app.py

- Faux runs runs/ui_test_* (voir make_fake_run.py), toujours SANS wandb_url, dans différents
  états ; ils sont supprimés à la fin (ainsi que runs/_corbeille/ui_test_*).
- Les vrais runs de runs/ ne sont que LUS (pages Comparer, Suivi et Rejouer) : on vérifie à la
  fin qu'aucun de leurs fichiers n'a changé (taille, date, contenu) et qu'aucun n'a disparu.
- WandB est bloqué : un faux module ``wandb`` est installé avant tout import ; le moindre appel
  est enregistré et fait échouer les tests.
- Aucun vrai entraînement n'est lancé (le lancement est simulé en remplaçant backend.launch).

Autres suites : tests_ui\\test_compare.py (calculs de la page Comparer) et
tests_ui\\test_rename.py (renommage / note / corbeille, côté moteur et interface).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import statistics
import sys
import time
import traceback
import types
import warnings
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

# ----------------------------------------------------------------------------- avertissements de dépréciation
ST_DEPRECATIONS: list[str] = []   # logger streamlit.deprecation_util (toujours utilisé par Streamlit)
PY_DEPRECATIONS: list[str] = []   # DeprecationWarning / FutureWarning attribués au code du repo


class _Collect(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        ST_DEPRECATIONS.append(record.getMessage())


_orig_showwarning = warnings.showwarning


def _showwarning(message, category, filename, lineno, file=None, line=None):
    fn = str(filename)
    if (issubclass(category, (DeprecationWarning, PendingDeprecationWarning, FutureWarning))
            and fn.startswith(str(ROOT)) and ".venv" not in fn):
        PY_DEPRECATIONS.append(f"{category.__name__}: {message} ({fn}:{lineno})")
    _orig_showwarning(message, category, filename, lineno, file, line)


warnings.showwarning = _showwarning
warnings.simplefilter("default")

import streamlit.deprecation_util  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

logging.getLogger("streamlit.deprecation_util").addHandler(_Collect(level=logging.WARNING))

from make_fake_run import make_fake_run  # noqa: E402

APP = str(ROOT / "app_sac.py")  # AppTest résout les chemins relatifs depuis ce fichier
LAUNCH = "stan_sac_ui/page_launch.py"
MONITOR = "stan_sac_ui/page_monitor.py"
COMPARE = "stan_sac_ui/page_compare.py"
REPLAY = "stan_sac_ui/page_replay.py"
PAGES = (LAUNCH, MONITOR, COMPARE, REPLAY)
RUNS = ROOT / "runs"
TRASH = RUNS / "_corbeille"
TRASH_EXISTED = TRASH.exists()
PREFIX = "ui_test_"
FAKE = "ui_test_demo"
TIMEOUT = 60

# Vrais runs utilisés en lecture seule par les tests de la page Comparer
LEVIER = "marché · positions 0–2 · deadband 0,10"   # début du libellé du groupe levier ×2
LEVIER_RUNS = ("stan_sac_levier2", "stan_sac_levier2_seed1", "stan_sac_levier2_seed2")
DOGE = "binance-DOGEEUR-1h"


# ----------------------------------------------------------------------------- helpers

# Éléments de la partie principale de la page Comparer (sans la section « Test hors échantillon »,
# qui n'apparaît que s'il existe des runs avec test)
MAIN_CHARTS = ("cmp_fig_groups", "cmp_fig_runs", "cmp_fig_heatmap")
MAIN_DOWNLOADS = ("cmp_dl_runs", "cmp_dl_groups", "cmp_dl_detail")


def keyed(at, kind: str, keys) -> list:
    """Éléments `kind` (plotly_chart, download_button...) dont la clé Streamlit est dans `keys`."""
    return [e for e in at.get(kind) if str(getattr(e.proto, "id", "")).rsplit("-", 1)[-1] in keys]

def texts(at: AppTest) -> str:
    """Tout le texte visible (markdown, titres, alertes, métriques...) en une chaîne."""
    out = []
    for coll in (at.title, at.header, at.subheader, at.markdown, at.caption, at.info, at.success,
                 at.warning, at.error, at.code):
        out += [str(e.value) for e in coll]
    out += [f"{m.label} {m.value}" for m in at.metric]
    return "\n".join(out)


def check_no_exception(at: AppTest, where: str) -> None:
    excs = [e.value for e in at.exception]
    assert not excs, f"{where} : exception(s) dans l'app : {excs}"


def fake(name: str = FAKE, state: str = "training", **kw) -> Path:
    """Faux run runs/<name>/ (préfixe ui_test_ obligatoire), sans wandb_url."""
    assert name.lower().startswith(PREFIX), name
    d = make_fake_run(name, state, **kw)
    st_path = d / "status.json"
    status = json.loads(st_path.read_text(encoding="utf-8"))
    status["wandb_url"] = None
    st_path.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
    return d


def cleanup() -> None:
    """Supprime runs/ui_test_* et runs/_corbeille/ui_test_* (et la corbeille si les tests l'ont
    créée et qu'elle est vide). Ne touche à rien d'autre."""
    for parent in (RUNS, TRASH):
        if parent.exists():
            for d in parent.iterdir():
                if d.is_dir() and d.name.lower().startswith(PREFIX):
                    shutil.rmtree(d, ignore_errors=True)
    if not TRASH_EXISTED and TRASH.exists() and not any(TRASH.iterdir()):
        TRASH.rmdir()


def leftovers() -> list[str]:
    left = [p.name for p in RUNS.iterdir() if p.name.lower().startswith(PREFIX)]
    if TRASH.exists():
        left += [f"_corbeille/{p.name}" for p in TRASH.iterdir() if p.name.lower().startswith(PREFIX)]
    return left


def real_run_dirs() -> list[Path]:
    """Dossiers des vrais runs (ni dossiers spéciaux « _… », ni faux runs ui_test_*)."""
    return sorted(d for d in RUNS.iterdir()
                  if d.is_dir() and not d.name.startswith(("_", ".")) and not d.name.lower().startswith(PREFIX))


def real_runs_fingerprint() -> dict:
    """Empreinte des vrais runs (taille, date, md5 de chaque fichier) pour prouver la lecture seule.
    Un run sans final_eval.json peut être en cours chez l'utilisateur : seule sa présence compte.
    La corbeille de l'utilisateur (hors ui_test_*) est comptée aussi."""
    out = {}
    dirs = real_run_dirs()
    if TRASH.exists():
        dirs += [d for d in TRASH.iterdir() if d.is_dir() and not d.name.lower().startswith(PREFIX)]
    for d in dirs:
        out[str(d)] = "dossier"
        if not (d / "final_eval.json").exists():
            continue
        for f in sorted(p for p in d.rglob("*") if p.is_file()):
            st = f.stat()
            out[str(f)] = (st.st_size, st.st_mtime_ns, hashlib.md5(f.read_bytes()).hexdigest())
    return out


def monitor_app(run_name: str = FAKE) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["selected_run"] = run_name
    at.run(timeout=TIMEOUT)  # page par défaut = suivi
    return at


def compare_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    at.switch_page(COMPARE).run(timeout=TIMEOUT)
    check_no_exception(at, "page comparer")
    return at


def table(at: AppTest, *cols: str):
    """Premier tableau (st.dataframe) de la page qui a toutes ces colonnes."""
    for d in at.dataframe:
        if all(c in d.value.columns for c in cols):
            return d.value
    raise AssertionError(f"tableau avec les colonnes {cols} introuvable")


def group_row(df, label: str):
    rows = df[df["Groupe"].str.startswith(label)]
    assert len(rows) == 1, f"groupe « {label} » : {len(rows)} ligne(s) ; groupes = {list(df['Groupe'])}"
    return rows.iloc[0]


def heatmap_rows(at: AppTest) -> list[str]:
    """Lignes (datasets) de la carte de chaleur de la page Comparer."""
    for el in at.get("plotly_chart"):
        for trace in json.loads(el.proto.spec).get("data", []):
            if trace.get("type") == "heatmap":
                return list(trace.get("y") or [])
    raise AssertionError("carte de chaleur introuvable")


def _is_holdout_dir(d: Path) -> bool:
    try:
        return float(json.loads((d / "config.json").read_text(encoding="utf-8")).get("holdout") or 0) > 0
    except (OSError, ValueError, TypeError):
        return False


def _useful_config(d: Path) -> dict:
    """config.json sans les réglages sans effet sur le résultat (seed, nom, notes, WandB, threads) ;
    clés absentes des vieilles configs (ex. holdout) = valeur par défaut, comme dans l'app."""
    from stan_sac.config import TrainConfig
    cfg = {**TrainConfig(run_name="_").to_dict(), **json.loads((d / "config.json").read_text(encoding="utf-8"))}
    return {k: v for k, v in cfg.items()
            if k not in ("seed", "run_name", "notes", "use_wandb", "torch_threads") and not k.startswith("wandb_")}


def levier_group() -> list[str]:
    """Vrais runs du groupe levier ×2, recalculés ici depuis les fichiers (sans compare_data) : runs
    terminés, hors runs de test, dont la config « utile » est celle de stan_sac_levier2. Contient au
    moins LEVIER_RUNS ; d'autres seeds lancées depuis par l'utilisateur s'y ajoutent."""
    ref = _useful_config(RUNS / LEVIER_RUNS[0])
    out = []
    for d in real_run_dirs():
        if d.name.startswith("test_") or not (d / "final_eval.json").exists():
            continue
        status = json.loads((d / "status.json").read_text(encoding="utf-8"))
        if status.get("state") == "finished" and _useful_config(d) == ref:
            out.append(d.name)
    return out


def expected_levier(excluded=()) -> tuple[float, float, float]:
    """Moyenne et écart-type (n − 1) du groupe levier, et buy & hold moyen, recalculés ici
    directement depuis les final_eval.json des vrais runs du groupe (lecture seule)."""
    scores, bhs = [], []
    for name in levier_group():
        fe = json.loads((RUNS / name / "final_eval.json").read_text(encoding="utf-8"))
        rows = [r for r in fe["per_dataset"] if r["dataset"] not in excluded]
        scores.append(sum(r["portfolio_valuation"] for r in rows) / len(rows))
        bhs.append(sum(r["buy_and_hold"] for r in rows) / len(rows))
    return statistics.mean(scores), statistics.stdev(scores), statistics.mean(bhs)


# ----------------------------------------------------------------------------- tests (existants)
def test_launch_page():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    at.switch_page(LAUNCH).run(timeout=TIMEOUT)
    check_no_exception(at, "page lancement")
    txt = texts(at)
    assert "Lancer un entraînement" in txt
    assert "Durée estimée" in txt
    labels = [b.label for b in at.button]
    assert "Lancer l'entraînement" in labels, labels
    assert at.number_input(key="cfg_timesteps").value == 100_000
    assert abs(at.slider(key="cfg_deadband").value - 0.10) < 1e-9
    # Préréglage « Test rapide » puis retour aux valeurs du notebook
    next(b for b in at.button if b.label == "Test rapide").click().run(timeout=TIMEOUT)
    check_no_exception(at, "page lancement (test rapide)")
    assert at.number_input(key="cfg_timesteps").value == 10_000
    assert at.toggle(key="cfg_use_wandb").value is False
    next(b for b in at.button if b.label == "Valeurs du notebook").click().run(timeout=TIMEOUT)
    assert at.number_input(key="cfg_timesteps").value == 100_000
    # Erreur de saisie : net_arch invalide -> message d'erreur, bouton désactivé
    at.text_input(key="cfg_net_arch").input("64, abc").run(timeout=TIMEOUT)
    check_no_exception(at, "page lancement (net_arch invalide)")
    assert "net_arch" in texts(at)
    assert at.button(key="btn_launch").disabled


def test_launch_flow():
    """Clique sur « Lancer » avec un launch simulé : le run est créé, puis l'app bascule
    sur la page de suivi de ce run."""
    from stan_sac_ui import backend as B
    name = "ui_test_launch"
    shutil.rmtree(RUNS / name, ignore_errors=True)
    real_launch = B.launch
    B.launch = lambda run_dir: os.getpid()  # aucun vrai entraînement
    try:
        at = AppTest.from_file(APP, default_timeout=TIMEOUT)
        at.run(timeout=TIMEOUT)
        at.switch_page(LAUNCH).run(timeout=TIMEOUT)
        at.text_input(key="cfg_run_name").input(name).run(timeout=TIMEOUT)
        at.toggle(key="cfg_use_wandb").set_value(False).run(timeout=TIMEOUT)
        at.radio(key="cfg_reward").set_value("excess_return").run(timeout=TIMEOUT)
        assert "récompense" in texts(at), "le changement de récompense n'apparaît pas dans « Par rapport au notebook »"
        assert not at.button(key="btn_launch").disabled, texts(at)
        at.button(key="btn_launch").click().run(timeout=TIMEOUT)
        check_no_exception(at, "après lancement")
        assert (RUNS / name / "config.json").exists(), "config.json non créé"
        saved = json.loads((RUNS / name / "config.json").read_text(encoding="utf-8"))
        assert saved.get("reward") == "excess_return", saved.get("reward")
        txt = texts(at)
        assert "Suivi en direct" in txt, "pas de bascule vers la page de suivi"
        assert name in txt
        assert "Démarrage" in txt or "Pas lancé" in txt, txt[:500]
    finally:
        B.launch = real_launch
        shutil.rmtree(RUNS / name, ignore_errors=True)


def test_monitor_state(state: str, expected: list[str]) -> int:
    fake(FAKE, state, pid=os.getpid())
    at = monitor_app()
    check_no_exception(at, f"suivi ({state})")
    txt = texts(at)
    for e in expected:
        assert e in txt, f"suivi ({state}) : « {e} » absent de la page"
    n_charts = len(at.get("plotly_chart"))
    return n_charts


def test_monitor_empty_run():
    """Run qui démarre : status.json présent mais aucun épisode encore."""
    fake(FAKE, "starting", pid=os.getpid())
    at = monitor_app()
    check_no_exception(at, "suivi (starting)")
    assert "En attente du premier épisode" in texts(at)


def test_stop_button():
    """Bouton « Arrêter » -> confirmation -> fichier STOP créé, état « Arrêt demandé »."""
    fake(FAKE, "training", pid=os.getpid())
    at = monitor_app()
    at.button(key="confirm_stop").click().run(timeout=TIMEOUT)
    check_no_exception(at, "arrêt")
    assert (RUNS / FAKE / "STOP").exists(), "fichier STOP non créé"
    assert "Arrêt demandé" in texts(at)


def test_replay_page():
    """Page replay : s'affiche ; si un modèle existe, rejoue AAPL (≈ 2 s) sans exception."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    at.switch_page(REPLAY).run(timeout=TIMEOUT)
    check_no_exception(at, "page replay")
    if not any(sb.key == "replay_model" for sb in at.selectbox):
        return "aucun modèle sauvegardé : replay non testé"
    aapl = next(o for o in at.selectbox(key="replay_dataset").options if "AAPL" in o)
    at.selectbox(key="replay_dataset").set_value(aapl).run(timeout=TIMEOUT)
    at.button(key="replay_go").click().run(timeout=180)
    check_no_exception(at, "replay AAPL")
    txt = texts(at)
    assert "Agent (valeur finale)" in txt, txt[:400]
    assert len(at.get("plotly_chart")) == 2
    return f"modèle « {at.selectbox(key='replay_model').value} » rejoué sur AAPL"


# ----------------------------------------------------------------------------- tests (Comparer, renommage, corbeille)
def test_compare_real_runs():
    """Page Comparer sur les vrais runs (lecture seule) : aucune exception, toutes les sections,
    groupe levier ×2 = les 3 runs stan_sac_levier2* + les autres seeds de la même config (ex.
    stan_sac_levier3), moyenne ± écart-type recalculés à la main depuis les fichiers."""
    if not all((RUNS / n / "final_eval.json").exists() for n in LEVIER_RUNS):
        raise AssertionError(f"vrais runs introuvables : {LEVIER_RUNS}")
    at = compare_app()
    txt = texts(at)
    for s in ("Comparer les runs", "Tous les runs", "Groupes de seeds", "Score par run", "Détail par dataset",
              "Ce qui diffère"):
        assert s in txt, f"section « {s} » absente"
    assert len(keyed(at, "plotly_chart", MAIN_CHARTS)) == 3, [e.proto.id for e in at.get("plotly_chart")]
    names = set(table(at, "Run", "Score final")["Run"])
    # les runs avec test hors échantillon sont dans leur propre section, pas dans ce tableau
    real = {d.name for d in real_run_dirs() if ((d / "config.json").exists() or (d / "status.json").exists())
            and not _is_holdout_dir(d)}
    assert real <= names, f"vrais runs absents du tableau : {real - names}"
    assert not any(n.startswith("_") for n in names), names  # ni _cache ni _corbeille
    default = at.multiselect(key="cmp_runs").value
    assert set(LEVIER_RUNS) <= set(default), default
    assert not any(n.startswith(("test_", PREFIX)) for n in default), default

    lev = group_row(table(at, "Groupe", "Moyenne"), LEVIER)
    group = levier_group()
    assert set(LEVIER_RUNS) <= set(group), group
    mean, std, _ = expected_levier()
    assert int(lev["Runs"]) == len(group), (lev.to_dict(), group)
    assert set(lev["Noms des runs"].split(", ")) == set(group), (lev["Noms des runs"], group)
    assert abs(lev["Moyenne"] - mean) < 0.01 and abs(lev["Écart-type"] - std) < 0.01, (lev.to_dict(), mean, std)
    assert "DOGEEUR" in heatmap_rows(at)
    return f"groupe levier : {len(group)} runs ({', '.join(group)}), {mean:.1f} ± {std:.1f}"


def test_compare_exclude_doge():
    """Exclusion de DOGEEUR : bandeau d'avertissement, groupe levier et buy & hold recalculés sur
    8 datasets, DOGEEUR retiré de la carte de chaleur ; l'exclusion reste après un changement de page."""
    at = compare_app()
    before = group_row(table(at, "Groupe", "Moyenne"), LEVIER)
    at.multiselect(key="cmp_excluded").set_value([DOGE]).run(timeout=TIMEOUT)
    check_no_exception(at, "comparer (sans DOGEEUR)")
    assert any("DOGEEUR" in str(w.value) and "8 datasets au lieu de 9" in str(w.value) for w in at.warning), \
        [w.value for w in at.warning]
    mean, std, bh = expected_levier([DOGE])
    lev = group_row(table(at, "Groupe", "Moyenne"), LEVIER)
    assert int(lev["Runs"]) == len(levier_group()), lev.to_dict()
    assert abs(lev["Moyenne"] - mean) < 0.01 and abs(lev["Écart-type"] - std) < 0.01, (lev.to_dict(), mean, std)
    assert abs(lev["Buy & hold"] - bh) < 0.01, (lev["Buy & hold"], bh)
    assert lev["Moyenne"] < before["Moyenne"], "sans DOGEEUR, la moyenne du groupe levier doit baisser"
    assert "Datasets battus (/8)" in table(at, "Run", "Score final").columns
    rows = heatmap_rows(at)
    assert "DOGEEUR" not in rows and len(rows) == 8, rows
    # l'exclusion et la sélection sont gardées quand on passe par une autre page
    at.switch_page(MONITOR).run(timeout=TIMEOUT)
    check_no_exception(at, "suivi (après Comparer)")
    at.switch_page(COMPARE).run(timeout=TIMEOUT)
    check_no_exception(at, "comparer (retour)")
    assert at.multiselect(key="cmp_excluded").value == [DOGE], at.multiselect(key="cmp_excluded").value
    return (f"levier sans DOGEEUR : {mean:.1f} ± {std:.1f} (avant {before['Moyenne']:.1f}), "
            f"buy & hold {bh:.1f}")


def test_rename_via_monitor():
    """Renommage d'un faux run depuis la page Suivi (WandB désactivé : pas de wandb_url), puis
    vérification sur la page Comparer : nouveau nom dans le tableau, ancien absent, run toujours
    sélectionné (la sélection suit le renommage)."""
    src, dst = "ui_test_app_ren", "ui_test_app_ren_ok"
    note = "Renommé par test_app.py"
    fake(src, "finished", pid=os.getpid(), timesteps=20_000)
    WANDB_CALLS.clear()

    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    at.switch_page(COMPARE).run(timeout=TIMEOUT)
    check_no_exception(at, "comparer (avant renommage)")
    ms = at.multiselect(key="cmp_runs")
    assert src in ms.options and src not in ms.value, "un run ui_test_ n'est pas sélectionné par défaut"
    ms.set_value(list(ms.value) + [src]).run(timeout=TIMEOUT)
    assert src in at.multiselect(key="cmp_runs").value

    at.session_state["selected_run"] = src
    at.switch_page(MONITOR).run(timeout=TIMEOUT)
    check_no_exception(at, "suivi (avant renommage)")
    assert at.selectbox(key="monitor_run").value == src, at.selectbox(key="monitor_run").value
    cb = at.checkbox(key="rename_wandb")
    assert cb.disabled and cb.value is False, "case WandB : désactivée et décochée sans wandb_url"
    at.text_input(key="rename_name").input(dst)
    at.text_area(key="rename_notes").input(note)
    at.button(key="rename_save").click().run(timeout=TIMEOUT)
    check_no_exception(at, "renommage")
    assert not (RUNS / src).exists() and (RUNS / dst).is_dir(), "dossier non renommé"
    cfg = json.loads((RUNS / dst / "config.json").read_text(encoding="utf-8"))
    assert cfg["run_name"] == dst and cfg["notes"] == note, cfg
    assert at.selectbox(key="monitor_run").value == dst, "la page doit rester sur le run renommé"
    txt = texts(at)
    assert f"Run renommé : « {src} » → « {dst} »" in txt and "Note enregistrée" in txt, txt[:600]
    assert "WandB mis à jour" not in txt
    assert WANDB_CALLS == [], WANDB_CALLS

    at.switch_page(COMPARE).run(timeout=TIMEOUT)
    check_no_exception(at, "comparer (après renommage)")
    names = set(table(at, "Run", "Score final")["Run"])
    assert dst in names and src not in names, names
    sel = at.multiselect(key="cmp_runs").value
    assert dst in sel and src not in sel, sel
    assert set(LEVIER_RUNS) <= set(sel), "le reste de la sélection doit être conservé"
    return f"« {src} » → « {dst} », sélection conservée dans Comparer, 0 appel WandB"


def test_trash_via_monitor():
    """Corbeille d'un faux run depuis la page Suivi : dossier déplacé dans runs/_corbeille/,
    retour sur le run le plus récent, et le run n'apparaît plus dans la page Comparer."""
    from stan_sac_ui import backend as B
    name = "ui_test_app_trash"
    fake(name, "finished", pid=os.getpid(), timesteps=20_000)
    WANDB_CALLS.clear()
    at = monitor_app(name)
    check_no_exception(at, "suivi (avant corbeille)")
    assert at.selectbox(key="monitor_run").value == name
    assert at.button(key="trash_btn").disabled, "le bouton doit attendre la case de confirmation"
    at.checkbox(key=f"trash_confirm_{name}").check().run(timeout=TIMEOUT)
    assert not at.button(key="trash_btn").disabled
    at.button(key="trash_btn").click().run(timeout=TIMEOUT)
    check_no_exception(at, "corbeille")
    assert not (RUNS / name).exists(), "le dossier doit avoir quitté runs/"
    trashed = [p for p in TRASH.iterdir() if p.name.startswith(name + "_")]
    assert len(trashed) == 1 and (trashed[0] / "final_eval.json").exists(), trashed
    newest = B.run_summaries()[0]["name"]
    assert at.selectbox(key="monitor_run").value == newest != name, (at.selectbox(key="monitor_run").value, newest)
    assert "mis à la corbeille" in texts(at)
    assert WANDB_CALLS == [], WANDB_CALLS

    at.switch_page(COMPARE).run(timeout=TIMEOUT)
    check_no_exception(at, "comparer (après corbeille)")
    names = set(table(at, "Run", "Score final")["Run"])
    assert not any(n.startswith(name) for n in names) and "_corbeille" not in names, names
    assert name not in at.multiselect(key="cmp_runs").options
    return f"déplacé dans runs/_corbeille/{trashed[0].name}, ignoré par Comparer"


def test_launch_name_warning():
    """Page Lancer : avertissement (non bloquant) tant que le nom est automatique et la note vide."""
    from stan_sac_ui import backend as B
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    at.switch_page(LAUNCH).run(timeout=TIMEOUT)
    check_no_exception(at, "page lancement")

    def reminders() -> list[str]:
        return [str(w.value) for w in at.warning if "Pense à donner" in str(w.value)]

    auto = at.text_input(key="cfg_run_name").value
    assert B.is_auto_name(auto), auto
    r = reminders()
    assert len(r) == 1 and "un nom parlant et une note" in r[0] and auto in r[0], r
    assert "Suivi en direct" in r[0], r
    assert not at.button(key="btn_launch").disabled, "le rappel ne doit pas bloquer le lancement"
    at.text_input(key="cfg_run_name").input("ui_test_nom_parlant").run(timeout=TIMEOUT)
    r = reminders()
    assert len(r) == 1 and "Pense à donner une note" in r[0] and "nom parlant" not in r[0], r
    at.text_area(key="cfg_notes").input("Note de test").run(timeout=TIMEOUT)
    assert reminders() == [], reminders()
    check_no_exception(at, "page lancement (nom + note)")
    assert not (RUNS / "ui_test_nom_parlant").exists(), "aucun run ne doit être créé"


def test_unique_keys():
    """Clés des widgets (key=…) propres à chaque page, et clés de session partagées seulement
    quand c'est voulu (passage d'informations d'une page à l'autre)."""
    shared_ok = {"selected_run",   # suivi -> replay (modèle proposé par défaut)
                 "pending_run",    # lancement / renommage -> suivi
                 "flash",          # lancement -> suivi (toast)
                 "renamed_runs"}   # renommage (suivi) -> comparer
    widget_rx = re.compile(r"""\bkey\s*=\s*f?["']([^"'{]+)""")
    state_rx = re.compile(r"""session_state(?:\.get|\.pop|\.setdefault)?[\[(]\s*f?["']([^"'{]+)""")
    widgets, states = {}, {}
    for page in PAGES:
        src = (ROOT / page).read_text(encoding="utf-8")
        widgets[page] = set(widget_rx.findall(src))
        states[page] = set(state_rx.findall(src)) | widgets[page]
    problems = []
    for i, a in enumerate(PAGES):
        for b in PAGES[i + 1:]:
            if widgets[a] & widgets[b]:
                problems.append(f"clés de widgets communes à {a} et {b} : {sorted(widgets[a] & widgets[b])}")
            unexpected = (states[a] & states[b]) - shared_ok
            if unexpected:
                problems.append(f"clés de session communes à {a} et {b} : {sorted(unexpected)}")
    assert not problems, "\n".join(problems)
    assert all(k.startswith("cmp_") for k in widgets[COMPARE]), sorted(widgets[COMPARE])
    return f"{sum(len(w) for w in widgets.values())} clés de widgets, aucune collision"


def test_no_deprecation():
    """Aucun avertissement de dépréciation (Streamlit ou Python) pendant tous les tests ci-dessus,
    plus un passage sur les 4 pages. On vérifie d'abord que la capture fonctionne."""
    streamlit.deprecation_util.show_deprecation_warning("sonde de test", show_in_browser=False)
    assert ST_DEPRECATIONS and ST_DEPRECATIONS[-1] == "sonde de test", "capture des dépréciations inopérante"
    ST_DEPRECATIONS.pop()
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    for page in PAGES:
        at.switch_page(page).run(timeout=TIMEOUT)
        check_no_exception(at, page)
        shown = [str(w.value) for w in at.warning
                 if re.search(r"deprecat|will be removed|Please replace", str(w.value), re.I)]
        assert not shown, f"{page} : avertissement de dépréciation affiché : {shown}"
    assert not ST_DEPRECATIONS, f"dépréciations Streamlit : {ST_DEPRECATIONS}"
    assert not PY_DEPRECATIONS, f"dépréciations Python dans le code du repo : {PY_DEPRECATIONS}"
    return "0 dépréciation Streamlit, 0 dépréciation Python"


def main() -> int:
    tests = [
        ("page lancement", test_launch_page),
        ("lancement simulé", test_launch_flow),
        ("suivi : run qui démarre", test_monitor_empty_run),
        ("suivi : run en cours", lambda: test_monitor_state(
            "training", ["En cours", "Ce que fait l'agent", "Arrêter cet entraînement", "Dernière évaluation"])),
        ("suivi : évaluation", lambda: test_monitor_state("evaluating", ["Évaluation…"])),
        ("suivi : évaluation finale", lambda: test_monitor_state("final_eval", ["Évaluation finale…"])),
        ("suivi : terminé", lambda: test_monitor_state(
            "finished", ["Terminé", "Résultat final", "Score retenu", "Score final"])),
        ("suivi : arrêté", lambda: test_monitor_state("stopped", ["Arrêté", "Résultat final"])),
        ("suivi : erreur", lambda: test_monitor_state("error", ["Erreur", "Le run a échoué", "Traceback"])),
        ("suivi : planté", lambda: test_monitor_state("crashed", ["Planté", "ne répond plus"])),
        ("suivi : bouton Arrêter", test_stop_button),
        ("page replay", test_replay_page),
        ("comparer : vrais runs (lecture seule)", test_compare_real_runs),
        ("comparer : exclusion de DOGEEUR", test_compare_exclude_doge),
        ("suivi : renommer un faux run (WandB désactivé) -> Comparer", test_rename_via_monitor),
        ("suivi : corbeille d'un faux run -> Comparer", test_trash_via_monitor),
        ("lancement : avertissement nom automatique / note vide", test_launch_name_warning),
        ("cohérence : clés de widgets / de session entre pages", test_unique_keys),
        ("aucun avertissement de dépréciation", test_no_deprecation),
    ]
    cleanup()
    before = real_runs_fingerprint()
    failures = 0
    try:
        for name, fn in tests:
            t0 = time.time()
            try:
                res = fn()
                extra = (f" ({res} graphiques)" if isinstance(res, int)
                         else f" ({res})" if isinstance(res, str) else "")
                print(f"OK    {name}{extra}  [{time.time() - t0:.1f} s]")
            except Exception:
                failures += 1
                print(f"ECHEC {name}")
                traceback.print_exc()
    finally:
        cleanup()
    total = len(tests) + 2
    # Lecture seule : les vrais runs n'ont pas bougé
    after = real_runs_fingerprint()
    changed = sorted(k for k in before if after.get(k) != before[k])
    # nouveaux fichiers : seulement dans les runs déjà terminés (un run en cours de l'utilisateur
    # peut écrire son final_eval.json pendant les tests) ; nouveaux dossiers : toujours signalés
    finished = {k for k, v in before.items() if v == "dossier" and Path(k, "final_eval.json").exists()}
    added = sorted(k for k, v in after.items()
                   if k not in before and (v == "dossier" or any(k.startswith(f + os.sep) for f in finished)))
    if changed or added:
        failures += 1
        print(f"ECHEC vrais runs modifiés : changés/disparus {changed}, apparus {added}")
    else:
        n_files = sum(1 for v in before.values() if v != "dossier")
        n_dirs = len(before) - n_files
        print(f"OK    vrais runs intacts ({n_dirs} dossiers, {n_files} fichiers vérifiés)")
    # Nettoyage et WandB
    left = leftovers()
    if left or WANDB_CALLS:
        failures += 1
        print(f"ECHEC nettoyage / WandB : restants {left}, appels WandB {WANDB_CALLS}")
    else:
        print("OK    nettoyage (aucun ui_test_* restant) et 0 appel WandB")
    print(f"\n{total - failures}/{total} tests OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
