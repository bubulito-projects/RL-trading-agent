"""Tests du renommage / de la note / de la corbeille des runs, et du rappel au lancement.

À lancer depuis la racine du repo :

    .venv\\Scripts\\python tests_ui\\test_rename.py

- Travaille UNIQUEMENT sur des faux runs runs/ui_test_* (créés avec make_fake_run.py), supprimés
  à la fin (ainsi que runs/_corbeille/ui_test_*). Les vrais runs ne sont que lus (liste de la page).
- WandB est SIMULÉ : un faux module ``wandb`` est installé dans sys.modules avant tout import,
  aucun appel réseau n'est possible. Il enregistre les appels (Api, run, name, notes, update).
- Ne lance aucun entraînement.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests_ui"))
os.chdir(ROOT)

# ----------------------------------------------------------------------------- faux WandB
WANDB_CALLS: list[tuple] = []


class _FakeWandbRun:
    def __init__(self, path: str):
        self.path = path
        self.name = "nom_avant_wandb"
        self.notes = "note_avant_wandb"

    def update(self):
        WANDB_CALLS.append(("update", self.path, self.name, self.notes))


class _FakeApi:
    fail: Exception | None = None  # exception levée par run() si définie

    def __init__(self, overrides=None, timeout=None, api_key=None):
        WANDB_CALLS.append(("Api", timeout))

    def run(self, path):
        WANDB_CALLS.append(("run", path))
        if _FakeApi.fail is not None:
            raise _FakeApi.fail
        return _FakeWandbRun(path)


_fake_wandb = types.ModuleType("wandb")
_fake_wandb.Api = _FakeApi
sys.modules["wandb"] = _fake_wandb  # AVANT tout import de stan_sac / de l'app

from streamlit.testing.v1 import AppTest  # noqa: E402

from make_fake_run import DEFAULT_CONFIG, make_fake_run  # noqa: E402
from stan_sac import runs as R  # noqa: E402
from stan_sac_ui import backend as B  # noqa: E402

RUNS = ROOT / "runs"
TRASH = RUNS / "_corbeille"
TRASH_EXISTED = TRASH.exists()
APP = str(ROOT / "app_sac.py")
LAUNCH = "stan_sac_ui/page_launch.py"
TIMEOUT = 60
PREFIX = "ui_test_"
FAKE_URL = "https://forge.coreweave.com/wandb/ent-test/proj-test/runs/ui0test0"
FAKE_NOTES = DEFAULT_CONFIG["notes"]


# ----------------------------------------------------------------------------- helpers
def fake(name: str, state: str = "finished", wandb_url: str | None = None) -> Path:
    """Faux run runs/<name>/ (nom obligatoirement préfixé ui_test_), sans wandb_url par défaut."""
    assert name.lower().startswith(PREFIX), name
    d = make_fake_run(name, state, timesteps=20_000, pid=os.getpid())
    st_path = d / "status.json"
    status = json.loads(st_path.read_text(encoding="utf-8"))
    status["wandb_url"] = wandb_url
    st_path.write_text(json.dumps(status, ensure_ascii=False), encoding="utf-8")
    return d


# Imite train.py après une erreur : status.json dit « error » mais le processus vit encore (fermeture
# de WandB) et réécrit status.json toutes les 0,3 s (heartbeat). S'arrête tout seul quand le fichier
# `release` apparaît (ou au bout de 60 s) : le test n'a jamais besoin de tuer un processus.
_CLOSING_CHILD = r'''
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[3])
from stan_sac.io_utils import atomic_write_json, now_iso
run_dir, release = Path(sys.argv[1]), Path(sys.argv[2])
st = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
st.update(state="error", pid=os.getpid(), started_at=now_iso())
t0 = time.time()
while not release.exists() and time.time() - t0 < 60:
    st["updated_at"] = now_iso()
    atomic_write_json(run_dir / "status.json", st)
    time.sleep(0.3)
'''


class ClosingProcess:
    """Sous-processus « run en erreur pas encore fermé » pour le faux run `run_dir`."""

    def __init__(self, run_dir: Path):
        import subprocess
        import tempfile
        self.run_dir = run_dir
        self.release = Path(tempfile.gettempdir()) / f"ui_test_release_{os.getpid()}_{run_dir.name}"
        self.release.unlink(missing_ok=True)
        self.proc = subprocess.Popen([sys.executable, "-c", _CLOSING_CHILD, str(run_dir), str(self.release),
                                      str(ROOT)])
        t0 = time.time()  # attend que le heartbeat ait écrit son pid
        while time.time() - t0 < 30:
            st = R.read_json(run_dir / "status.json") or {}
            if st.get("state") == "error" and R.process_running(st):
                return
            time.sleep(0.2)
        self.stop()
        raise AssertionError("le faux processus « en fermeture » n'a pas démarré")

    def stop(self) -> None:
        self.release.touch()
        try:
            self.proc.wait(timeout=30)
        finally:
            self.release.unlink(missing_ok=True)


def cfg_of(d: Path) -> dict:
    return json.loads((d / "config.json").read_text(encoding="utf-8"))


def files_of(d: Path) -> set[str]:
    return {p.name for p in d.iterdir()}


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


def texts(at: AppTest) -> str:
    out = []
    for coll in (at.title, at.header, at.subheader, at.markdown, at.caption, at.info, at.success,
                 at.warning, at.error, at.code):
        out += [str(e.value) for e in coll]
    return "\n".join(out)


def check_no_exception(at: AppTest, where: str) -> None:
    excs = [e.value for e in at.exception]
    assert not excs, f"{where} : exception(s) dans l'app : {excs}"


def monitor_app(run_name: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.session_state["selected_run"] = run_name
    at.run(timeout=TIMEOUT)
    check_no_exception(at, f"suivi ({run_name})")
    assert at.selectbox(key="monitor_run").value == run_name, at.selectbox(key="monitor_run").value
    return at


# ----------------------------------------------------------------------------- backend
def test_validate_new_name():
    fake("ui_test_val_a")
    fake("ui_test_val_b")
    v = R.validate_new_name
    assert v("", "ui_test_val_a") == "Le nom du run ne peut pas être vide."
    assert v("   ") is not None
    for bad in ("mon run", "a/b", "a\\b", "CON", "nul.txt", "_corbeille", ".cache", "fin.", "é_accent",
                "x" * 101):
        msg = v(bad, "ui_test_val_a")
        assert msg and msg.startswith("Nom invalide"), (bad, msg)
    assert "existe déjà" in v("ui_test_val_b", "ui_test_val_a")
    assert "existe déjà" in v("UI_TEST_VAL_B", "ui_test_val_a"), "doit être insensible à la casse (Windows)"
    assert "existe déjà" in v("ui_test_val_b")  # sans nom actuel
    assert v("ui_test_val_a", "ui_test_val_a") is None  # inchangé
    assert v("UI_Test_Val_A", "ui_test_val_a") is None  # seulement la casse
    assert v("  ui_test_val_c  ", "ui_test_val_a") is None  # espaces autour retirés
    assert v("ui_test_val_c", "ui_test_val_a") is None
    assert B.validate_new_name("mon run", "x").startswith("Nom invalide")  # même fonction côté UI


def test_rename_finished():
    d = fake("ui_test_ren_src", "finished")
    before = files_of(d)
    res = R.rename_run(d, "ui_test_ren_dst", notes="  Ma note de test  ", sync_wandb=False)
    assert res["ok"], res
    new = RUNS / "ui_test_ren_dst"
    assert res["new_dir"] == str(new.resolve()) and res["name"] == "ui_test_ren_dst" and res["changed"]
    assert res["wandb"] == "skipped" and res["warnings"] == [] and res["attempts"] == 1, res
    assert not d.exists() and new.is_dir()
    assert files_of(new) == before, "des fichiers du run ont changé"
    cfg = cfg_of(new)
    assert cfg["run_name"] == "ui_test_ren_dst" and cfg["notes"] == "Ma note de test", cfg
    assert cfg["timesteps"] == 20_000 and cfg["deadband"] == 0.10, "les autres réglages doivent rester"
    names = [r["name"] for r in R.list_runs()]
    assert "ui_test_ren_dst" in names and "ui_test_ren_src" not in names
    # notes None : note conservée ; new_name None : dossier conservé
    res = R.rename_run(new, notes=None, new_name="ui_test_ren_dst2", sync_wandb=False)
    assert res["ok"] and cfg_of(RUNS / "ui_test_ren_dst2")["notes"] == "Ma note de test"
    res = R.rename_run("ui_test_ren_dst2", notes="Nouvelle note", sync_wandb=False)  # par nom
    assert res["ok"] and res["name"] == "ui_test_ren_dst2" and res["attempts"] == 0, res
    assert cfg_of(RUNS / "ui_test_ren_dst2")["notes"] == "Nouvelle note"
    # rien à changer
    res = R.rename_run("ui_test_ren_dst2", "ui_test_ren_dst2", "Nouvelle note", sync_wandb=False)
    assert res["ok"] and not res["changed"], res
    # changement de casse seul (même dossier sous Windows)
    res = R.rename_run("ui_test_ren_dst2", "UI_TEST_ren_dst2", sync_wandb=False)
    assert res["ok"], res
    assert "UI_TEST_ren_dst2" in [p.name for p in RUNS.iterdir()]
    assert cfg_of(RUNS / "UI_TEST_ren_dst2")["run_name"] == "UI_TEST_ren_dst2"


def test_rename_error_state():
    d = fake("ui_test_err_src", "error")
    res = R.rename_run(d, "ui_test_err_dst", notes="run en erreur", sync_wandb=False)
    assert res["ok"], res
    assert (RUNS / "ui_test_err_dst" / "status.json").exists()
    assert cfg_of(RUNS / "ui_test_err_dst")["run_name"] == "ui_test_err_dst"


def test_rename_crashed_state():
    d = fake("ui_test_crash_src", "crashed")  # processus mort : renommage permis
    res = R.rename_run(d, "ui_test_crash_dst", sync_wandb=False)
    assert res["ok"], res


def test_refuse_running():
    d = fake("ui_test_run_src", "training")  # heartbeat frais + pid vivant (ce process)
    assert R.read_status(d)["alive"], "le faux run devrait être vivant"
    cfg_before = cfg_of(d)
    res = R.rename_run(d, "ui_test_run_dst", notes="x", sync_wandb=False)
    assert not res["ok"] and "tourne encore" in res["error"], res
    res = R.rename_run(d, notes="seulement la note", sync_wandb=False)
    assert not res["ok"] and "tourne encore" in res["error"], res
    assert d.is_dir() and not (RUNS / "ui_test_run_dst").exists() and cfg_of(d) == cfg_before
    res = R.trash_run(d)
    assert not res["ok"] and "tourne encore" in res["error"], res
    assert d.is_dir()


def test_refuse_closing_process():
    """Run « Erreur » dont le processus n'est pas encore fermé (il réécrit status.json) : renommage et
    corbeille refusés (sinon le heartbeat recréerait l'ancien dossier = run fantôme). Une fois le
    processus fermé, le renommage passe et aucun dossier fantôme n'apparaît."""
    src, dst = "ui_test_closing_src", "ui_test_closing_dst"
    d = fake(src, "error")
    st = R.read_json(d / "status.json")
    assert not R.run_is_busy(st), "faux run en erreur (pid mort) : libre"
    child = ClosingProcess(d)
    try:
        st = R.read_json(d / "status.json")
        assert R.effective_state(st) == "error" and R.run_is_busy(st) and R.process_closing(st), st
        res = R.rename_run(d, dst, notes="x", sync_wandb=False)
        assert not res["ok"] and "pas encore fermé" in res["error"] and "autre programme" not in res["error"], res
        assert res["attempts"] == 0, "refusé avant toute tentative de déplacement du dossier"
        res_t = R.trash_run(d)
        assert not res_t["ok"] and "pas encore fermé" in res_t["error"], res_t
        try:
            R.delete_run(d)
            raise AssertionError("delete_run aurait dû refuser")
        except RuntimeError:
            pass
        assert d.is_dir() and not (RUNS / dst).exists() and cfg_of(d)["notes"] == FAKE_NOTES
    finally:
        child.stop()
    st = R.read_json(d / "status.json")
    assert not R.run_is_busy(st), "processus fermé : le run doit être libre"
    res = R.rename_run(d, dst, sync_wandb=False)
    assert res["ok"], res
    time.sleep(1.0)  # plus de heartbeat : l'ancien dossier ne doit pas réapparaître
    names = [r["name"] for r in R.list_runs()]
    assert not d.exists() and dst in names and src not in names, names
    return "refus pendant la fermeture, puis renommage sans run fantôme"


def test_refuse_bad_names():
    a = fake("ui_test_bad_a")
    fake("ui_test_bad_b")
    for new, expected in (("ui_test_bad_b", "existe déjà"), ("UI_TEST_BAD_B", "existe déjà"),
                          ("mauvais nom", "Nom invalide"), ("", "vide")):
        res = R.rename_run(a, new, notes="ne doit pas être écrite", sync_wandb=False)
        assert not res["ok"] and expected in res["error"], (new, res)
    assert a.is_dir() and cfg_of(a)["notes"] == FAKE_NOTES
    res = R.rename_run(RUNS / "_cache", "ui_test_x", sync_wandb=False)
    assert not res["ok"] and "pas un dossier de run" in res["error"], res
    res = R.rename_run("ui_test_inexistant", "ui_test_y", sync_wandb=False)
    assert not res["ok"] and "n'existe plus" in res["error"], res


def test_wandb_sync_ok():
    WANDB_CALLS.clear()
    _FakeApi.fail = None
    d = fake("ui_test_wb_src", "finished", wandb_url=FAKE_URL)
    res = R.rename_run(d, "ui_test_wb_dst", notes="note pour wandb", sync_wandb=True)
    assert res["ok"] and res["wandb"] == "ok" and res["warnings"] == [], res
    assert WANDB_CALLS == [("Api", 30), ("run", "ent-test/proj-test/ui0test0"),
                           ("update", "ent-test/proj-test/ui0test0", "ui_test_wb_dst", "note pour wandb")], WANDB_CALLS
    # notes=None : seul le nom est envoyé (la note WandB n'est pas écrasée)
    WANDB_CALLS.clear()
    res = R.rename_run("ui_test_wb_dst", "ui_test_wb_dst2", notes=None, sync_wandb=True)
    assert res["ok"] and res["wandb"] == "ok"
    assert WANDB_CALLS[-1] == ("update", "ent-test/proj-test/ui0test0", "ui_test_wb_dst2", "note_avant_wandb")
    # sync_wandb=False : aucun appel
    WANDB_CALLS.clear()
    res = R.rename_run("ui_test_wb_dst2", "ui_test_wb_dst3", notes="x", sync_wandb=False)
    assert res["ok"] and res["wandb"] == "skipped" and WANDB_CALLS == [], (res, WANDB_CALLS)
    # pas de wandb_url : aucun appel même si sync_wandb=True
    d2 = fake("ui_test_wb_nourl", "finished")
    res = R.rename_run(d2, "ui_test_wb_nourl2", sync_wandb=True)
    assert res["ok"] and res["wandb"] == "skipped" and WANDB_CALLS == [], (res, WANDB_CALLS)
    # chemin WandB déduit de l'URL réelle de l'utilisateur (sans appel)
    assert R.wandb_run_path("https://forge.coreweave.com/wandb/louis-vincent-juju-le-tigre-bastien/"
                            "devenir-riche/runs/v183si5w?nw=abc") == \
        "louis-vincent-juju-le-tigre-bastien/devenir-riche/v183si5w"
    assert R.wandb_run_path("https://exemple/v183si5w", {"wandb_entity": "e", "wandb_project": "p"}) == "e/p/v183si5w"


def test_wandb_sync_error():
    WANDB_CALLS.clear()
    _FakeApi.fail = ConnectionError("réseau coupé")
    try:
        d = fake("ui_test_wbe_src", "finished", wandb_url=FAKE_URL)
        res = R.rename_run(d, "ui_test_wbe_dst", notes="note locale", sync_wandb=True)
    finally:
        _FakeApi.fail = None
    assert res["ok"], res
    assert res["wandb"].startswith("error: ConnectionError") and "réseau coupé" in res["wandb"], res
    assert len(res["warnings"]) == 1 and "en local" in res["warnings"][0], res
    new = RUNS / "ui_test_wbe_dst"
    assert not d.exists() and new.is_dir(), "le renommage local doit être fait malgré l'erreur WandB"
    assert cfg_of(new)["run_name"] == "ui_test_wbe_dst" and cfg_of(new)["notes"] == "note locale"
    assert not any(c[0] == "update" for c in WANDB_CALLS)


def test_windows_locked_file():
    """Un fichier du run ouvert (comme l'app qui lit status.json) bloque le renommage du dossier
    sous Windows : réessais toutes les 0,5 s, puis succès une fois le fichier fermé."""
    d = fake("ui_test_lock_src", "finished")
    f = open(d / "train.log", "rb")
    timer = threading.Timer(1.2, f.close)
    t0 = time.time()
    timer.start()
    try:
        res = R.rename_run(d, "ui_test_lock_dst", notes="après verrou", sync_wandb=False)
    finally:
        timer.join()
        f.close()
    elapsed = time.time() - t0
    assert res["ok"], res
    if os.name == "nt":
        assert res["attempts"] >= 2, f"aucun réessai ({res['attempts']} essai) : fichier pas verrouillé ?"
        assert elapsed >= 1.0, elapsed
    assert (RUNS / "ui_test_lock_dst").is_dir() and not d.exists()
    assert cfg_of(RUNS / "ui_test_lock_dst")["notes"] == "après verrou"
    if os.name != "nt":
        return f"{res['attempts']} essai(s)"

    # Fichier jamais fermé : échec propre après RENAME_RETRIES essais, rien n'a changé
    d2 = fake("ui_test_lock2_src", "finished")
    old = (R.RENAME_RETRIES, R.RENAME_DELAY)
    R.RENAME_RETRIES, R.RENAME_DELAY = 3, 0.05
    f2 = open(d2 / "status.json", "rb")
    try:
        res2 = R.rename_run(d2, "ui_test_lock2_dst", notes="ne doit pas être écrite", sync_wandb=False)
        res3 = R.trash_run(d2)
    finally:
        f2.close()
        R.RENAME_RETRIES, R.RENAME_DELAY = old
    assert not res2["ok"] and res2["attempts"] == 3 and "ouvert par un autre programme" in res2["error"], res2
    assert d2.is_dir() and not (RUNS / "ui_test_lock2_dst").exists() and cfg_of(d2)["notes"] == FAKE_NOTES
    assert not res3["ok"] and "ouvert par un autre programme" in res3["error"], res3
    assert d2.is_dir()
    return f"{res['attempts']} essais en {elapsed:.1f} s puis succès ; échec propre si le fichier reste ouvert"


def test_trash():
    d = fake("ui_test_trash_src", "finished")
    before = files_of(d)
    res = R.trash_run(d)
    assert res["ok"], res
    dst = Path(res["trash_dir"])
    assert dst.parent == TRASH.resolve() and dst.name.startswith("ui_test_trash_src_"), dst
    assert not d.exists() and dst.is_dir() and files_of(dst) == before
    # même nom remis à la corbeille dans la même seconde : nom unique
    d = fake("ui_test_trash_src", "finished")
    res2 = R.trash_run(d)
    assert res2["ok"] and res2["trash_dir"] != res["trash_dir"], (res, res2)
    names = [r["name"] for r in R.list_runs()]
    assert "_corbeille" not in names and "_cache" not in names
    assert not any(n.startswith("ui_test_trash_src") for n in names), names
    # la corbeille n'empêche pas de réutiliser le nom
    assert R.validate_new_name("ui_test_trash_src") is None


# ----------------------------------------------------------------------------- interface
def test_ui_rename():
    src, dst = "ui_test_ui_src", "ui_test_ui_dst"
    fake(src, "finished")
    at = monitor_app(src)
    assert at.text_input(key="rename_name").value == src
    assert at.text_area(key="rename_notes").value == FAKE_NOTES
    cb = at.checkbox(key="rename_wandb")
    assert cb.disabled and cb.value is False, "case WandB : désactivée et décochée sans wandb_url"
    assert any(b.key == "trash_btn" for b in at.button)

    # nom invalide : message d'erreur, rien ne bouge
    at.text_input(key="rename_name").input("nom invalide")
    at.button(key="rename_save").click().run(timeout=TIMEOUT)
    check_no_exception(at, "renommage invalide")
    assert any("Nom invalide" in e.value for e in at.error), texts(at)
    assert (RUNS / src).is_dir()

    # renommage + note
    at.text_input(key="rename_name").input(dst)
    at.text_area(key="rename_notes").input("Note écrite depuis l'interface")
    at.button(key="rename_save").click().run(timeout=TIMEOUT)
    check_no_exception(at, "renommage")
    assert not (RUNS / src).exists() and (RUNS / dst).is_dir(), "dossier non renommé"
    cfg = cfg_of(RUNS / dst)
    assert cfg["run_name"] == dst and cfg["notes"] == "Note écrite depuis l'interface", cfg
    assert at.session_state["selected_run"] == dst, at.session_state["selected_run"]
    assert at.selectbox(key="monitor_run").value == dst, "la page doit rester sur le run renommé"
    txt = texts(at)
    assert f"Run renommé : « {src} » → « {dst} »" in txt and "Note enregistrée" in txt, txt[:600]
    assert at.text_input(key="rename_name").value == dst, "le champ nom doit être prérempli avec le nouveau nom"
    assert "Note écrite depuis l'interface" in txt  # note affichée dans l'en-tête du run


def test_ui_rename_wandb():
    WANDB_CALLS.clear()
    _FakeApi.fail = None
    name = "ui_test_ui_wb"
    fake(name, "finished", wandb_url=FAKE_URL)
    at = monitor_app(name)
    cb = at.checkbox(key="rename_wandb")
    assert not cb.disabled and cb.value is True, "case WandB : cochée par défaut si wandb_url"
    at.text_area(key="rename_notes").input("Note synchronisée")
    at.button(key="rename_save").click().run(timeout=TIMEOUT)
    check_no_exception(at, "renommage + WandB")
    assert ("update", "ent-test/proj-test/ui0test0", name, "Note synchronisée") in WANDB_CALLS, WANDB_CALLS
    assert ("Api", 30) in WANDB_CALLS
    assert "WandB mis à jour" in texts(at)
    # erreur WandB : avertissement, mais modification locale faite
    WANDB_CALLS.clear()
    _FakeApi.fail = TimeoutError("WandB ne répond pas")
    try:
        at.text_input(key="rename_name").input(name + "_2")
        at.button(key="rename_save").click().run(timeout=TIMEOUT)
    finally:
        _FakeApi.fail = None
    check_no_exception(at, "renommage + erreur WandB")
    assert (RUNS / (name + "_2")).is_dir() and not (RUNS / name).exists()
    assert any("WandB n'a pas pu être mis à jour" in w.value for w in at.warning), texts(at)
    assert at.selectbox(key="monitor_run").value == name + "_2"


def test_ui_running():
    name = "ui_test_ui_running"
    fake(name, "training")
    at = monitor_app(name)
    keys = {b.key for b in at.button}
    assert "rename_save" not in keys and "trash_btn" not in keys, keys
    assert "Le run tourne encore" in texts(at)


def test_ui_closing():
    """Suivi : run « Erreur » dont le processus n'est pas encore fermé -> pas de formulaire de
    renommage ni de corbeille, message clair ; après fermeture + Actualiser, ils reviennent."""
    name = "ui_test_ui_closing"
    d = fake(name, "error")
    child = ClosingProcess(d)
    try:
        at = monitor_app(name)
        keys = {b.key for b in at.button}
        assert "rename_save" not in keys and "trash_btn" not in keys, keys
        assert "pas encore fermé" in texts(at), texts(at)[:800]
    finally:
        child.stop()
    at.button(key="refresh_btn").click().run(timeout=TIMEOUT)
    check_no_exception(at, "suivi après fermeture du processus")
    keys = {b.key for b in at.button}
    assert "rename_save" in keys and "trash_btn" in keys, keys
    assert (RUNS / name).is_dir()


def test_ui_trash():
    name = "ui_test_ui_trash"
    fake(name, "finished")
    at = monitor_app(name)
    assert at.button(key="trash_btn").disabled, "le bouton doit attendre la case de confirmation"
    at.checkbox(key=f"trash_confirm_{name}").check().run(timeout=TIMEOUT)
    assert not at.button(key="trash_btn").disabled
    at.button(key="trash_btn").click().run(timeout=TIMEOUT)
    check_no_exception(at, "corbeille")
    assert not (RUNS / name).exists()
    trashed = [p for p in TRASH.iterdir() if p.name.startswith(name + "_")]
    assert len(trashed) == 1, trashed
    newest = B.run_summaries()[0]["name"]
    assert at.selectbox(key="monitor_run").value == newest != name, (at.selectbox(key="monitor_run").value, newest)
    assert "mis à la corbeille" in texts(at)
    return f"retour sur « {newest} »"


def test_ui_launch_reminder():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    at.switch_page(LAUNCH).run(timeout=TIMEOUT)
    check_no_exception(at, "page lancement")

    def reminders():
        return [w.value for w in at.warning if "Pense à donner" in w.value]

    assert B.is_auto_name(at.text_input(key="cfg_run_name").value)
    r = reminders()
    assert len(r) == 1 and "un nom parlant et une note" in r[0] and "Suivi en direct" in r[0], r
    assert not at.button(key="btn_launch").disabled, "le rappel ne doit pas bloquer le lancement"
    at.text_input(key="cfg_run_name").input("ui_test_rappel").run(timeout=TIMEOUT)
    r = reminders()
    assert len(r) == 1 and "Pense à donner une note" in r[0], r
    at.text_area(key="cfg_notes").input("Test du rappel").run(timeout=TIMEOUT)
    assert reminders() == [], reminders()
    # « Test rapide » : nom automatique test_MMJJ_HHMMSS (note remplie) -> rappel du nom seul
    next(b for b in at.button if b.label == "Test rapide").click().run(timeout=TIMEOUT)
    r = reminders()
    assert len(r) == 1 and "Pense à donner un nom parlant à ce run" in r[0], r
    assert not (RUNS / "ui_test_rappel").exists(), "aucun run ne doit être créé"


def main() -> int:
    tests = [
        ("validate_new_name", test_validate_new_name),
        ("rename_run : run terminé (nom, note, casse)", test_rename_finished),
        ("rename_run : run en erreur", test_rename_error_state),
        ("rename_run : run planté", test_rename_crashed_state),
        ("refus si le run tourne (rename + corbeille)", test_refuse_running),
        ("refus si le processus d'un run en erreur n'est pas fermé", test_refuse_closing_process),
        ("refus : nom pris / invalide / pas un run", test_refuse_bad_names),
        ("WandB simulé : appels corrects", test_wandb_sync_ok),
        ("WandB simulé : erreur -> renommage local fait", test_wandb_sync_error),
        ("Windows : fichier ouvert pendant le renommage", test_windows_locked_file),
        ("trash_run", test_trash),
        ("UI suivi : renommer + note", test_ui_rename),
        ("UI suivi : renommer avec WandB (simulé)", test_ui_rename_wandb),
        ("UI suivi : run actif -> pas de renommage", test_ui_running),
        ("UI suivi : processus pas encore fermé -> pas de renommage", test_ui_closing),
        ("UI suivi : corbeille", test_ui_trash),
        ("UI lancement : rappel nom / note", test_ui_launch_reminder),
    ]
    cleanup()
    failures = 0
    try:
        for name, fn in tests:
            t0 = time.time()
            try:
                res = fn()
                print(f"OK    {name}" + (f" ({res})" if isinstance(res, str) else "")
                      + f"  [{time.time() - t0:.1f} s]")
            except Exception:
                failures += 1
                print(f"ECHEC {name}")
                traceback.print_exc()
    finally:
        cleanup()
        left = [p.name for p in RUNS.iterdir() if p.name.lower().startswith(PREFIX)]
        left += [p.name for p in TRASH.iterdir() if p.name.lower().startswith(PREFIX)] if TRASH.exists() else []
        print("Nettoyage : " + ("OK (aucun ui_test_* restant)" if not left else f"RESTE {left}"))
    print(f"\n{len(tests) - failures}/{len(tests)} tests OK")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
