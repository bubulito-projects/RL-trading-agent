"""Page « Comparer les runs » : tableau de tous les runs, groupes de seeds (moyenne ± écart-type),
graphiques et réglages qui diffèrent. Les runs avec test hors échantillon sont montrés à part, en
bas de page (leur score porte sur la partie test). Tous les calculs sont dans compare_data.py."""

from __future__ import annotations

import math

import numpy as np
import streamlit as st

from stan_sac_ui import backend as B
from stan_sac_ui import charts as C
from stan_sac_ui import compare_data as CD
from stan_sac_ui import fmt as F

NUM = "localized"  # nombres au format de la langue du navigateur (1 234,5 en français)
PLACEHOLDER = "—"


def _round(df, decimals: dict):
    out = df.copy()
    for col, dec in decimals.items():
        if col in out:
            out[col] = out[col].round(dec)
    return out


def _download(df, label: str, file_name: str, key: str) -> None:
    st.download_button(label, CD.to_csv_bytes(df), file_name=file_name, mime="text/csv", key=key,
                       icon=":material/download:", on_click="ignore", type="tertiary",
                       help="CSV au format Excel français (séparateur « ; », virgule décimale).")


# =========================================================================== en-tête
with st.container(horizontal=True, vertical_alignment="bottom"):
    st.title("Comparer les runs", width="content")
    st.space("stretch")
    st.button("Actualiser", icon=":material/refresh:", key="cmp_refresh",
              help="Relit les dossiers runs/ (nouveaux runs, run qui vient de finir…).")
st.caption("Compare les **évaluations finales** des runs (modèle retenu, joué sur chaque dataset complet). "
           "Le score d'un run est la valeur finale moyenne du portefeuille (départ = 1 000) ; on le compare au "
           "buy & hold, qui reste investi à 100 % du début à la fin. Les runs avec test hors échantillon ont "
           "leur propre section, en bas de page.")

records = CD.load_records(state_fn=B.effective_state,
                          state_labels={k: v[0] for k, v in B.STATE_INFO.items()})
if not records:
    st.info("Aucun run pour l'instant : lance un entraînement depuis la page « Lancer un entraînement ». "
            "Ses résultats apparaîtront ici à la fin de son évaluation finale.", icon=":material/info:")
    st.stop()

# Runs avec test hors échantillon : score sur la partie test, jamais mélangé au score officiel
holdout_records = [r for r in records if CD.is_holdout(r)]
main_records = [r for r in records if not CD.is_holdout(r)]
with_result = [r for r in main_records if CD.has_result(r)]
holdout_with_result = [r for r in holdout_records if CD.has_result(r)]
by_name = {r["name"]: r for r in records}
datasets = CD.all_datasets(with_result + holdout_with_result)

# =========================================================================== réglages
with st.container(border=True):
    options = [r["name"] for r in with_result]
    default = CD.default_selection(with_result)
    # Runs renommés depuis la page « Suivi en direct » (ancien nom -> nouveau), pour qu'un run
    # sélectionné le reste sous son nouveau nom. Seulement si l'ancien nom n'existe plus.
    renamed = st.session_state.pop("renamed_runs", None) or {}

    def _current(n: str) -> str:
        return renamed.get(n, n) if n not in options else n

    if "cmp_runs" in st.session_state:  # sélection mémorisée (gardée quand on change de page)
        sel = [n for n in dict.fromkeys(_current(n) for n in st.session_state["cmp_runs"]) if n in options]
        # Runs entrés dans la sélection par défaut depuis le dernier affichage (run qui vient de finir,
        # y compris s'il était déjà proposé pendant son évaluation finale ; run renommé dans un autre
        # onglet) : ajoutés. Un run par défaut que l'utilisateur a retiré reste « connu » : il n'est pas
        # remis. Un run supprimé, mis à la corbeille ou renommé disparaît des choix.
        known = {_current(n) for n in st.session_state.get("cmp_known_runs") or []}
        sel += [n for n in default if n not in known and n not in sel]
        st.session_state["cmp_runs"] = sel
    else:
        st.session_state["cmp_runs"] = default
    # Seulement les runs de la sélection par défaut (pas tous les choix) : un run proposé mais pas
    # encore « terminé » (évaluation finale écrite, WandB en cours d'envoi) sera ajouté à sa fin.
    st.session_state["cmp_known_runs"] = default
    st.multiselect(
        "Runs à comparer", options, key="cmp_runs", persist_state="session",
        placeholder="Choisis un ou plusieurs runs",
        help="Par défaut : tous les runs terminés, sauf les runs de test (nom qui commence par « test_ » "
             "ou « ui_test_ »). Seuls les runs qui ont une évaluation finale peuvent être comparés.")
    if "cmp_excluded" in st.session_state:
        st.session_state["cmp_excluded"] = [d for d in st.session_state["cmp_excluded"] if d in datasets]
    st.multiselect(
        "Exclure des datasets de la moyenne", datasets, key="cmp_excluded", format_func=F.dataset_label,
        persist_state="session",
        placeholder=f"Aucun : moyennes sur les {len(datasets)} datasets",
        help="Ex. DOGEEUR, dont l'énorme hausse pèse très lourd dans la moyenne. Tous les scores, buy & hold, "
             "écarts, datasets battus, groupes et graphiques de la page sont recalculés sans eux.")
    no_result = [r for r in records if not CD.has_result(r)]
    if no_result:
        st.caption("Pas encore comparables (aucune évaluation finale) : "
                   + ", ".join(f"{r['name']} ({r['state_label']})" for r in no_result) + ".")

excluded = list(st.session_state.get("cmp_excluded") or [])
n_inc = len([d for d in datasets if d not in excluded])
if excluded:
    st.warning(f"**Datasets exclus : {', '.join(F.dataset_label(d) for d in excluded)}.** Toutes les moyennes "
               f"de la page (scores, buy & hold, écarts, datasets battus, groupes, graphiques) sont calculées "
               f"sur **{n_inc} datasets au lieu de {len(datasets)}** : elles ne sont plus comparables au score "
               f"officiel du projet (moyenne sur les {len(datasets)} datasets).", icon=":material/filter_alt:")
if datasets and n_inc == 0:
    st.error("Tous les datasets sont exclus : il ne reste rien pour calculer une moyenne.", icon=":material/error:")
    st.stop()

# =========================================================================== test hors échantillon
def _holdout_section() -> None:
    """Runs avec test hors échantillon : à part, comparés entre eux et à leur buy & hold (appelée à
    la fin de la page, ou juste avant un st.stop() qui sauterait la suite)."""
    if not holdout_records:
        return
    st.subheader("Test hors échantillon", divider="gray")
    st.caption("Runs qui ont gardé la fin des données pour un test : les 9 datasets sont coupés à une même date ; "
               "entraînés (et leur meilleur modèle choisi) sur les heures d'avant, puis joués **une seule fois** sur "
               "les heures d'après, jamais vues. Leurs scores portent sur une période plus courte et plus récente : "
               "ils se comparent entre eux et à leur buy & hold, **pas au score officiel**. La question : l'avance "
               "sur le buy & hold vue à l'entraînement tient-elle sur des données inconnues ? Attention : choisir "
               "ses réglages en regardant ces scores de test les « use » (ils deviennent un peu optimistes) ; "
               "s'en servir surtout pour mesurer, pas pour choisir.")
    if not holdout_with_result:
        st.info("Aucun run avec test n'a encore fini son évaluation finale.", icon=":material/info:")
        return
    df_h = CD.holdout_table(holdout_with_result, excluded, n_datasets=n_inc)
    beaten_h = next(c for c in df_h.columns if c.startswith("Test : datasets battus"))
    st.dataframe(
        _round(df_h, {"Test : agent": 0, "Test : buy & hold": 0, "Test : écart vs B&H (%)": 1,
                      "Entraînement : agent": 0, "Entraînement : buy & hold": 0,
                      "Entraînement : écart vs B&H (%)": 1, "Écart test − entraînement (points)": 1,
                      "Part test (%)": 0}),
        hide_index=True, key="cmp_table_holdout", placeholder=PLACEHOLDER,
        column_config={
            "Run": st.column_config.TextColumn("Run", pinned=True),
            "Lancé le": st.column_config.DatetimeColumn("Lancé le", format="DD/MM/YYYY HH:mm"),
            "Notes": st.column_config.TextColumn("Notes", width="medium"),
            "Test : agent": st.column_config.NumberColumn(
                format=NUM, help="Valeur finale moyenne du portefeuille sur la partie test (départ = 1 000)."),
            "Test : buy & hold": st.column_config.NumberColumn(format=NUM, help="Même moyenne pour le buy & hold, "
                                                                               "sur la même période."),
            "Test : écart vs B&H (%)": st.column_config.NumberColumn(
                format=NUM, help="(agent / buy & hold − 1) × 100 sur la partie test, jamais vue."),
            beaten_h: st.column_config.NumberColumn(format=NUM, help="Datasets où l'agent finit au-dessus du "
                                                                     "buy & hold sur la partie test."),
            "Entraînement : agent": st.column_config.NumberColumn(
                format=NUM, help="Le même modèle sur la partie entraînement (déjà vue)."),
            "Entraînement : buy & hold": st.column_config.NumberColumn(format=NUM),
            "Entraînement : écart vs B&H (%)": st.column_config.NumberColumn(format=NUM),
            "Écart test − entraînement (points)": st.column_config.NumberColumn(
                format=NUM, help="Écart vs B&H en test moins écart vs B&H à l'entraînement. Très négatif = "
                                 "l'avance de l'agent ne tient pas sur des données inconnues."),
            "Part test (%)": st.column_config.NumberColumn(format=NUM, help="Part de chaque dataset gardée "
                                                                           "pour le test (les heures les "
                                                                           "plus récentes)."),
            "Seed": st.column_config.NumberColumn(format=NUM),
            "Pas d'entraînement": st.column_config.NumberColumn(format=NUM),
        },
    )
    _download(df_h, "Télécharger le tableau des runs avec test (CSV)", "comparaison_test_hors_echantillon.csv",
              "cmp_dl_holdout")

    options_h = [r["name"] for r in holdout_with_result]
    default_h = CD.default_selection(holdout_with_result)

    def _cur(n: str) -> str:
        return renamed.get(n, n) if n not in options_h else n

    if "cmp_runs_holdout" in st.session_state:
        sel_h = [n for n in dict.fromkeys(_cur(n) for n in st.session_state["cmp_runs_holdout"]) if n in options_h]
        known_h = {_cur(n) for n in st.session_state.get("cmp_known_holdout") or []}
        sel_h += [n for n in default_h if n not in known_h and n not in sel_h]
        st.session_state["cmp_runs_holdout"] = sel_h
    else:
        st.session_state["cmp_runs_holdout"] = default_h
    st.session_state["cmp_known_holdout"] = default_h
    st.multiselect("Runs avec test à comparer", options_h, key="cmp_runs_holdout", persist_state="session",
                   placeholder="Choisis un ou plusieurs runs avec test",
                   help="Par défaut : les runs avec test terminés, sauf les runs de test (nom qui commence par "
                        "« test_ » ou « ui_test_ »).")
    sel_recs = [r for r in holdout_with_result if r["name"] in (st.session_state.get("cmp_runs_holdout") or [])]
    if not sel_recs:
        st.info("Sélectionne au moins un run avec test pour voir les groupes et les graphiques.",
                icon=":material/info:")
        return

    groups_h = CD.make_groups(sel_recs)
    df_hg = CD.holdout_groups_table(groups_h, excluded)
    st.markdown("**Groupes de seeds (runs avec test)**")
    hg_display = _round(df_hg, {"Test : écart moyen vs B&H (%)": 1, "Entraînement : écart moyen vs B&H (%)": 1})
    hg_display["Battent le B&H en test"] = [f"{int(b)} / {int(n)}" for b, n in
                                            zip(df_hg["Battent le B&H en test"], df_hg["Runs"])]
    st.dataframe(
        hg_display, hide_index=True, key="cmp_table_holdout_groups", placeholder=PLACEHOLDER,
        column_order=["Groupe", "Runs", "Test : moyenne ± écart-type", "Test : écart moyen vs B&H (%)",
                      "Entraînement : écart moyen vs B&H (%)", "Battent le B&H en test", "Seeds", "Noms des runs"],
        column_config={
            "Groupe": st.column_config.TextColumn("Groupe", pinned=True, width="large"),
            "Runs": st.column_config.NumberColumn("Runs", format=NUM),
            "Test : écart moyen vs B&H (%)": st.column_config.NumberColumn(format=NUM),
            "Entraînement : écart moyen vs B&H (%)": st.column_config.NumberColumn(format=NUM),
        },
    )
    _download(df_hg, "Télécharger les groupes avec test (CSV)", "comparaison_test_groupes.csv", "cmp_dl_holdout_groups")

    m_test = {r["name"]: CD.run_metrics(r, excluded) for r in sel_recs}
    m_train = {r["name"]: CD.run_metrics(CD.train_record(r), excluded) for r in sel_recs}
    order_h = sorted(m_test, key=lambda n: -m_test[n]["gap_pct"] if not math.isnan(m_test[n]["gap_pct"]) else 0)
    st.plotly_chart(
        C.train_test_gap_figure(order_h, [m_train[n]["gap_pct"] for n in order_h],
                                [m_test[n]["gap_pct"] for n in order_h]),
        key="cmp_fig_holdout", config=C.PLOTLY_CONFIG)
    st.caption("Pour chaque run, écart au buy & hold sur la partie entraînement (gris, données déjà vues) et sur "
               f"la partie test (bleu, jamais vue). Moyennes {scope}.")
    mat_h = CD.gap_matrix([by_name[n] for n in order_h], excluded)
    if not mat_h.empty:
        mat_h = mat_h[[n for n in order_h if n in mat_h.columns]]
        fig_h, sat_h = C.gap_heatmap_figure(list(mat_h.index), list(mat_h.columns), mat_h.to_numpy(dtype=float))
        st.plotly_chart(fig_h, key="cmp_fig_holdout_heatmap", config=C.PLOTLY_CONFIG)
        st.caption("Écart au buy & hold sur la partie test de chaque dataset, en % (bleu = l'agent fait mieux, "
                   f"rouge = moins bien ; couleurs saturées au-delà de ± {F.num(sat_h)} %).")


scope = f"sur {n_inc} datasets" + (f" (sans {', '.join(F.dataset_label(d) for d in excluded)})" if excluded else "")

# =========================================================================== 1. tous les runs
st.subheader("Tous les runs", divider="gray")
if not main_records:
    st.info("Aucun run classique (évalué sur tout l'historique) : seulement des runs avec test hors échantillon, "
            "plus bas.", icon=":material/info:")
    _holdout_section()
    st.stop()
df_runs = CD.runs_table(main_records, excluded, n_datasets=n_inc)
beaten_col = next(c for c in df_runs.columns if c.startswith("Datasets battus"))
st.dataframe(
    _round(df_runs, {"Score final": 0, "Buy & hold": 0, "Écart vs B&H (%)": 1,
                     "Heures tradées (%)": 2, "Position moyenne (%)": 0}),
    hide_index=True, key="cmp_table_runs", placeholder=PLACEHOLDER,
    column_config={
        "Run": st.column_config.TextColumn("Run", pinned=True),
        "Lancé le": st.column_config.DatetimeColumn("Lancé le", format="DD/MM/YYYY HH:mm"),
        "Notes": st.column_config.TextColumn("Notes", width="medium"),
        "Bande morte": st.column_config.NumberColumn(format=NUM, help="Changements de position plus petits ignorés."),
        "Pénalité": st.column_config.NumberColumn(format=NUM, help="Pénalité par unité de position échangée."),
        "Seed": st.column_config.NumberColumn(format=NUM),
        "Pas d'entraînement": st.column_config.NumberColumn(format=NUM),
        "Score final": st.column_config.NumberColumn(
            format=NUM, help="Valeur finale moyenne du portefeuille sur les datasets retenus (départ = 1 000)."),
        "Buy & hold": st.column_config.NumberColumn(format=NUM, help="Même moyenne pour le buy & hold."),
        "Écart vs B&H (%)": st.column_config.NumberColumn(
            format=NUM, help="(score / buy & hold − 1) × 100. Positif = mieux que le buy & hold."),
        beaten_col: st.column_config.NumberColumn(
            format=NUM, help="Nombre de datasets où l'agent finit au-dessus du buy & hold."),
        "Heures tradées (%)": st.column_config.NumberColumn(
            format=NUM, help="Part des heures où l'agent change de position (moyenne sur les datasets)."),
        "Position moyenne (%)": st.column_config.NumberColumn(
            format=NUM, help="0 % = tout en cash, 100 % = tout investi, 200 % = levier ×2."),
    },
)
st.caption("Clique sur un en-tête de colonne pour trier. Les runs sans évaluation finale sont listés avec leur "
           "état mais exclus de tous les calculs.")
_download(df_runs, "Télécharger le tableau des runs (CSV)", "comparaison_runs.csv", "cmp_dl_runs")

if not with_result:
    st.info("Aucun run classique (évalué sur tout l'historique) n'a encore d'évaluation finale"
            + (" ; les runs avec test hors échantillon sont plus bas." if holdout_with_result
               else " : rien à comparer pour l'instant."), icon=":material/info:")
    _holdout_section()
    st.stop()

selected = [by_name[n] for n in st.session_state.get("cmp_runs") or [] if n in by_name]
if not selected:
    st.info("Sélectionne au moins un run dans « Runs à comparer » (en haut de la page).", icon=":material/info:")
    _holdout_section()
    st.stop()

# =========================================================================== 2. groupes de seeds
groups = CD.make_groups(selected)
colors = {g["label"]: C.group_color(i) for i, g in enumerate(groups)}
group_of = {r["name"]: g["label"] for g in groups for r in g["records"]}
df_groups = CD.groups_table(groups, excluded)
metrics = {r["name"]: CD.run_metrics(r, excluded) for r in selected}
bh_vals = [m["bh"] for m in metrics.values() if not math.isnan(m["bh"])]
bh_ref = float(np.mean(bh_vals)) if bh_vals else None
lever = [r for r in selected if CD.position_max(r) >= 2]
bh_x2_vals = [metrics[r["name"]]["bh_x2"] for r in lever if not math.isnan(metrics[r["name"]]["bh_x2"])]
bh_x2 = float(np.mean(bh_x2_vals)) if bh_x2_vals else None

st.subheader("Groupes de seeds", divider="gray")
st.caption("Un groupe = des runs dont **tous les réglages sont identiques sauf la seed** (on ignore aussi le nom, "
           "les notes, WandB et les threads torch, sans effet sur le résultat). La fréquence des évaluations "
           "intermédiaires compte, elle : c'est pendant ces évaluations qu'est gardé le meilleur modèle "
           "(model_best), que l'évaluation finale peut retenir. Un run arrêté avant la fin n'est jamais mélangé "
           "avec des runs allés au bout. Écart-type d'échantillon (divisé par n − 1) ; « — » pour un groupe "
           f"d'un seul run. Moyennes {scope}" + (f", buy & hold de référence {F.num(bh_ref)}." if bh_ref else "."))
if not df_groups.empty:
    best = df_groups.iloc[0]
    if len(df_groups) > 1 or int(best["Runs"]) > 1:
        st.markdown(f"Meilleur groupe : **{best['Groupe']}** — {best['Moyenne ± écart-type']} "
                    f"({int(best['Runs'])} run{'s' if int(best['Runs']) > 1 else ''}, "
                    f"{int(best['Battent le B&H'])} / {int(best['Runs'])} battent le buy & hold).")
groups_display = _round(df_groups, {"Min": 0, "Max": 0, "Écart moyen vs B&H (%)": 1})
groups_display["Battent le B&H"] = [f"{int(b)} / {int(n)}" for b, n in zip(df_groups["Battent le B&H"],
                                                                           df_groups["Runs"])]
st.dataframe(
    groups_display, hide_index=True, key="cmp_table_groups", placeholder=PLACEHOLDER,
    column_order=["Groupe", "Runs", "Moyenne ± écart-type", "Min", "Max", "Battent le B&H",
                  "Écart moyen vs B&H (%)", "Seeds", "Noms des runs"],
    column_config={
        "Groupe": st.column_config.TextColumn("Groupe", pinned=True, width="large"),
        "Runs": st.column_config.NumberColumn("Runs", format=NUM, help="Nombre de runs (= de seeds) du groupe."),
        "Moyenne ± écart-type": st.column_config.TextColumn(help="Score moyen du groupe ± écart-type."),
        "Min": st.column_config.NumberColumn(format=NUM),
        "Max": st.column_config.NumberColumn(format=NUM),
        "Battent le B&H": st.column_config.TextColumn(help="Runs du groupe dont le score dépasse le buy & hold."),
        "Écart moyen vs B&H (%)": st.column_config.NumberColumn(
            format=NUM, help="(moyenne du groupe / buy & hold − 1) × 100."),
    },
)
_download(df_groups, "Télécharger le tableau des groupes (CSV)", "comparaison_groupes.csv", "cmp_dl_groups")

st.plotly_chart(
    C.compare_groups_figure(
        list(df_groups["Groupe"]), list(df_groups["Moyenne"]), list(df_groups["Écart-type"]),
        [int(n) for n in df_groups["Runs"]], colors,
        [(group_of[n], n, metrics[n]["score"]) for n in metrics if n in group_of],
        bh_ref, bh_x2),
    key="cmp_fig_groups", config=C.PLOTLY_CONFIG)
st.caption("Barre = moyenne du groupe, trait = ± 1 écart-type, points = chaque run (une seed).")

# =========================================================================== 3. score par run
st.subheader("Score par run", divider="gray")
order = [n for g in df_groups["Groupe"] for n in
         sorted([r["name"] for r in selected if group_of.get(r["name"]) == g],
                key=lambda n: -metrics[n]["score"] if not math.isnan(metrics[n]["score"]) else 0)]
st.plotly_chart(
    C.compare_runs_figure(order, [metrics[n]["score"] for n in order], [group_of[n] for n in order],
                          colors, bh_ref, bh_x2),
    key="cmp_fig_runs", config=C.PLOTLY_CONFIG)
ref_txt = "Ligne tiretée : buy & hold (toujours investi à 100 %), valeur dans la légende."
if bh_x2 is not None:
    ref_txt += (" Ligne pointillée : buy & hold avec levier ×2, affichée car au moins un run peut monter à "
                "la position 2 (position 2 prise au début puis gardée : rendement du marché doublé, soit "
                "≈ 2 × buy & hold − 1 000 par dataset ; sans les intérêts d'emprunt, c'est donc une borne haute).")
st.caption(f"Couleur = groupe de seeds. {ref_txt} Scores {scope}.")

# =========================================================================== 4. détail par dataset
st.subheader("Détail par dataset", divider="gray")
mat = CD.gap_matrix([by_name[n] for n in order], excluded)
if mat.empty:
    st.info("Pas de détail par dataset dans les évaluations finales sélectionnées.", icon=":material/info:")
else:
    mat = mat[[n for n in order if n in mat.columns]]
    fig, sat = C.gap_heatmap_figure(list(mat.index), list(mat.columns), mat.to_numpy(dtype=float))
    st.plotly_chart(fig, key="cmp_fig_heatmap", config=C.PLOTLY_CONFIG)
    st.caption("Écart entre la valeur finale de l'agent et celle du buy & hold sur chaque dataset, en % "
               "(bleu = l'agent fait mieux, rouge = moins bien). Couleurs saturées au-delà de "
               f"± {F.num(sat)} % ; la vraie valeur est écrite dans la case."
               + (f" Datasets exclus non affichés : {', '.join(F.dataset_label(d) for d in excluded)}."
                  if excluded else ""))
df_detail = CD.dataset_detail_table(selected, excluded, group_of)
_download(df_detail, "Télécharger le détail par dataset (CSV)", "comparaison_par_dataset.csv", "cmp_dl_detail")

# =========================================================================== 5. ce qui diffère
st.subheader("Ce qui diffère", divider="gray")
if len(selected) < 2:
    st.info("Un seul run sélectionné : rien à comparer. Ajoute d'autres runs en haut de la page.",
            icon=":material/info:")
else:
    diff = CD.differences_table([by_name[n] for n in order])  # même ordre que les graphiques
    if diff.empty:
        st.info("Les runs sélectionnés ont exactement les mêmes réglages (hors nom et notes).",
                icon=":material/info:")
    else:
        st.caption("Seuls les réglages qui ne sont pas identiques pour tous les runs sélectionnés.")
        st.dataframe(diff, key="cmp_table_diff")

_holdout_section()
