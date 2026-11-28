# -*- coding: utf-8 -*-
"""
generate_html_report.py
========================
Transforme le générateur de graphiques matplotlib (PattCirc_*.png / PattCirc_Sigma_*.png)
en un rapport HTML/D3.js autonome et interactif, alimenté par F/GB9/data/meteo_archive.db.

Le fichier HTML produit contient DEUX blocs :

  BLOC A — Exploration circadienne (jourmoinsn x heure)
    - <select> pour choisir la variable ET la vue :
        * Moyenne (valeur brute)
        * Médiane
        * Écart-type (σ)
        * Variance (σ²)
        * Q1 (quartile 25%)
        * Q3 (quartile 75%)
        * Passe-bas (lissage temporel de la moyenne sur N jours, wrap circulaire)
    - heatmap D3 avec curseur d'axe vertical (brush jour) pour zoomer
    - infobulle par cellule : moyenne, sigma, Q1, Q3 de la cellule survolée
    - panneau de stats globales sous le graphique : mu, médiane, sigma, Q1, Q3
    - hauteur des lignes ADAPTATIVE : chaque ligne fait CELL_HEIGHT_PX px
      (indépendant du nombre de jours -> cellules toujours lisibles)

  BLOC B — Score d'anomalie par date (séquence de dates choisie par l'utilisateur)
    - 2 champs date (début / fin de séquence)
    - champ DAYS_BACK (défaut -90) : profondeur d'historique à aller chercher
    - case à cocher "normaliser/atténuer les effets nuit"
    - pondération des variables à égalité (XGBoost retiré)

FUSEAU HORAIRE :
    Les heures stockées dans la base (heuremoinsn) sont en UTC. Elles sont
    converties en heure locale Paris via UTC_OFFSET_HOURS (défaut +1) au moment
    de l'extraction SQL. L'appel Open-Meteo côté JS utilise
    timezone=Europe/Paris, donc les heures fraîches et les heures baseline
    sont alignées sur la même convention locale.

CONFIG à adapter en tête de fichier avant exécution.
"""

import os
import sys
import json
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd

# ============================== CONFIG ======================================

DB_PATH = "/home/gael/Téléchargements/meteo_archive_365Paris.db"
TABLE_NAME = "meteo"
OUTPUT_HTML = "F/GB9/rapport_meteo_interactif.html"

# Décalage horaire appliqué aux heures de la base (UTC) pour obtenir l'heure
# locale de Paris. Hiver : +1 (UTC+1). Si vous voulez gérer l'été, passez à +2.
UTC_OFFSET_HOURS = 1

# ------------------------- Heatmap : dimensions ----------------------------
# Hauteur de chaque ligne (jour) en pixels. La hauteur totale du SVG devient
# nb_jours * CELL_HEIGHT_PX : les cellules gardent une hauteur constante et
# lisible quel que soit le nombre de jours (4x plus hautes qu'avant).
HEATMAP_CELL_HEIGHT_PX = 10     # <-- était ~2.5px effectifs : x4 -> 10px par ligne
HEATMAP_MIN_HEIGHT_PX = 320    # hauteur minimale (peu de jours)
HEATMAP_WIDTH_TOTAL = 900
HEATMAP_PADDING = 0.01

# Nombre maximal de labels (ticks) affichés sur l'axe Y de la heatmap
# (un par ligne de jour). 400 >= nb de jours d'une archive annuelle ->
# un label par jour, densité maximale possible. Réduisez pour aérer.
HEATMAP_Y_TICKS_MAX = 400      # <-- un label "J-…" par ligne de jour

# Fenêtre du filtre passe-bas (en jours, impaire). Lissage de la moyenne par
# moyenne glissante circulaire le long de l'axe des jours.
LOWPASS_WINDOW_DAYS = 5

# Variables météo à analyser (doivent exister comme colonnes dans TABLE_NAME)
VARIABLES = [
    "vapour_pressure_deficit",
    "relative_humidity_2m",
    "wet_bulb_temperature_2m",
    "dewpoint_2m",
    "boundary_layer_height",
    "temperature_2m",
    "apparent_temperature",
    "surface_pressure",
    "wind_speed_10m",
    #"shortwave_radiation",
    #"soil_temperature_0_to_7cm",
    "precipitation",
]

# Correspondance nom_colonne_db -> nom_parametre_open_meteo (si différent)
OPENMETEO_VAR_MAP = {
    "dewpoint_2m": "dew_point_2m",
}

# Coordonnées utilisées pour l'appel Open-Meteo côté JS (défaut : Rouen, Normandie)
LATITUDE = 49.4404
LONGITUDE = 1.0939

# Profondeur d'historique par défaut à récupérer avant le premier jour de la séquence
DAYS_BACK_DEFAULT = -90

# Heures considérées comme "nuit" pour l'atténuation (bornes incluses)
NIGHT_HOURS = list(range(22, 24)) + list(range(0, 6))  # 22h -> 5h59
NIGHT_ATTENUATION_FACTOR = 0.35  # poids appliqué aux heures de nuit quand la case est cochée

# ============================================================================


def extract_data(db_path: str, table: str, variables: list[str]) -> pd.DataFrame:
    """
    Charge case_id, jourmoinsn, heure_du_jour + toutes les variables depuis la db.

    Les heures de la base (heuremoinsn) sont en UTC. On applique le décalage
    UTC_OFFSET_HOURS pour obtenir l'heure locale Paris :
        heure_locale = ((heure_utc % 24) + 24 + UTC_OFFSET_HOURS) % 24
    Le modulo double garantit un résultat dans [0, 23] même pour des heures
    négatives (ex: heuremoinsn = -1 -> 0 en UTC -> 1 en heure Paris).
    """
    if not os.path.exists(db_path):
        sys.exit(f"[ERREUR] Base introuvable : {db_path}")

    conn = sqlite3.connect(db_path)
    cols_sql = ", ".join(variables)
    query = f"""
        SELECT
            case_id,
            jourmoinsn,
            ((ABS(heuremoinsn) % 24) + 24 + {UTC_OFFSET_HOURS}) % 24 AS heure_du_jour,
            {cols_sql}
        FROM {table}
    """
    df = pd.read_sql_query(query, conn)
    conn.close()

    print(f"[INFO] Décalage horaire appliqué : UTC -> Paris (+{UTC_OFFSET_HOURS}h)")
    return df


def quantile_pivot(df: pd.DataFrame, var: str, q: float) -> pd.DataFrame:
    return df.pivot_table(
        index="jourmoinsn", columns="heure_du_jour", values=var,
        aggfunc=lambda s: float(np.nanquantile(s, q)) if len(s.dropna()) else np.nan,
    )


def compute_pivots_and_stats(df: pd.DataFrame, variables: list[str]) -> dict:
    """
    Pour chaque variable, construit :
      - les 5 grilles (jourmoinsn x heure) :
          moyenne, médiane, sigma, Q1, Q3
          (la variance et le passe-bas sont dérivés côté JS : variance = sigma²,
           passe-bas = moyenne glissante circulaire de la moyenne sur N jours)
      - les stats globales : mu, médiane, sigma, Q1, Q3 (une fois sur la variable brute,
        une fois sur la distribution des sigma de cellule -> vue "sigma")
    Le tout sérialisé en listes JSON-compatibles, indexées par (jour, heure).
    """
    payload_variables = {}

    for var in variables:
        pivot_mean = df.pivot_table(index="jourmoinsn", columns="heure_du_jour", values=var, aggfunc="mean")
        pivot_std = df.pivot_table(index="jourmoinsn", columns="heure_du_jour", values=var, aggfunc="std")
        pivot_q1 = quantile_pivot(df, var, 0.25)
        pivot_q2 = quantile_pivot(df, var, 0.50)   # médiane par cellule
        pivot_q3 = quantile_pivot(df, var, 0.75)

        # aligne tous les pivots sur le même index/colonnes
        jours = sorted(set(pivot_mean.index) | set(pivot_std.index))
        heures = sorted(set(pivot_mean.columns) | set(pivot_std.columns))
        pivot_mean = pivot_mean.reindex(index=jours, columns=heures)
        pivot_std = pivot_std.reindex(index=jours, columns=heures)
        pivot_q1 = pivot_q1.reindex(index=jours, columns=heures)
        pivot_q2 = pivot_q2.reindex(index=jours, columns=heures)
        pivot_q3 = pivot_q3.reindex(index=jours, columns=heures)

        def to_grid(pivot):
            return [
                None if pd.isna(v) else round(float(v), 4)
                for row in pivot.values
                for v in row
            ]

        raw_series = df[var].dropna()
        sigma_series = pivot_std.values.flatten()
        sigma_series = pd.Series(sigma_series).dropna()

        def stat_block(series: pd.Series) -> dict:
            if series.empty:
                return {"mu": None, "med": None, "sigma": None, "q1": None, "q3": None}
            return {
                "mu": round(float(series.mean()), 4),
                "med": round(float(series.median()), 4),
                "sigma": round(float(series.std()), 4),
                "q1": round(float(series.quantile(0.25)), 4),
                "q3": round(float(series.quantile(0.75)), 4),
            }

        payload_variables[var] = {
            "jours": jours,
            "heures": heures,
            "grid_mean": to_grid(pivot_mean),
            "grid_median": to_grid(pivot_q2),
            "grid_sigma": to_grid(pivot_std),
            "grid_q1": to_grid(pivot_q1),
            "grid_q3": to_grid(pivot_q3),
            "stats_raw": stat_block(raw_series),
            "stats_sigma": stat_block(sigma_series),
        }

    return payload_variables


def equal_variable_importance(variables: list[str]) -> dict:
    """
    Poids de variables à égalité (1/N chacun). Chaque variable contribue
    autant au score d'anomalie.
    """
    equal = round(1.0 / len(variables), 4)
    weights = {v: equal for v in variables}
    # corrige l'arrondi pour que la somme fasse exactement 1
    weights[variables[-1]] = round(1.0 - equal * (len(variables) - 1), 4)
    return weights


def build_payload(db_path: str) -> dict:
    df = extract_data(db_path, TABLE_NAME, VARIABLES)
    print(f"[INFO] {len(df)} lignes chargées depuis {db_path}")

    variables_payload = compute_pivots_and_stats(df, VARIABLES)
    variable_importance = equal_variable_importance(VARIABLES)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "variables": VARIABLES,
        "openmeteo_var_map": OPENMETEO_VAR_MAP,
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "days_back_default": DAYS_BACK_DEFAULT,
        "night_hours": NIGHT_HOURS,
        "night_attenuation_factor": NIGHT_ATTENUATION_FACTOR,
        "lowpass_window_days": LOWPASS_WINDOW_DAYS,
        "variable_importance": variable_importance,
        "data": variables_payload,
    }
    return payload


# ============================== TEMPLATE HTML ===============================

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Rapport météo interactif — patterns circadiens &amp; score d'anomalie</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
<style>
  :root{
    --bg:#080810; --panel:#111120; --border:#26263a; --text:#e8e8f0;
    --muted:#8f8fa8; --accent:#5ec8ff; --accent2:#ff8a5e;
  }
  *{box-sizing:border-box;}
  body{
    background:var(--bg); color:var(--text); font-family:'Segoe UI',Roboto,Arial,sans-serif;
    margin:0; padding:24px 32px 60px;
  }
  h1{font-size:20px; font-weight:600; margin:0 0 4px;}
  h2{font-size:15px; font-weight:600; color:var(--accent); margin:0 0 14px; letter-spacing:.02em;}
  .sub{color:var(--muted); font-size:12.5px; margin-bottom:28px;}
  .panel{
    background:var(--panel); border:1px solid var(--border); border-radius:10px;
    padding:18px 22px; margin-bottom:26px;
  }
  .controls{display:flex; flex-wrap:wrap; gap:16px; align-items:flex-end; margin-bottom:16px;}
  .control{display:flex; flex-direction:column; gap:4px;}
  label{font-size:11.5px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em;}
  select, input[type=date], input[type=number]{
    background:#0d0d18; color:var(--text); border:1px solid var(--border);
    border-radius:6px; padding:6px 10px; font-size:13px; min-width:140px;
  }
  button{
    background:var(--accent); color:#04121a; border:none; border-radius:6px;
    padding:8px 16px; font-size:13px; font-weight:600; cursor:pointer;
  }
  button:hover{filter:brightness(1.1);}
  .checkbox-row{display:flex; align-items:center; gap:8px;}
  .checkbox-row label{text-transform:none; font-size:12.5px; color:var(--text);}
  .stats-grid{display:flex; gap:22px; flex-wrap:wrap; margin-top:14px;}
  .stat{background:#0d0d18; border:1px solid var(--border); border-radius:8px; padding:10px 16px; min-width:90px;}
  .stat .k{font-size:10.5px; color:var(--muted); text-transform:uppercase;}
  .stat .v{font-size:16px; font-weight:600; margin-top:2px;}
  #tooltip{
    position:absolute; pointer-events:none; background:#0d0d18ee; border:1px solid var(--border);
    border-radius:6px; padding:8px 11px; font-size:12px; line-height:1.5; color:var(--text);
    opacity:0; transition:opacity .1s; z-index:10;
  }
  #tooltip b{color:var(--accent);}
  .axis text{fill:var(--muted); font-size:10px;}
  .axis path, .axis line{stroke:var(--border);}
  .brush .selection{fill:var(--accent); fill-opacity:.15; stroke:var(--accent);}
  #score-status{font-size:12.5px; color:var(--muted); margin-top:10px; min-height:16px;}
  .bar{fill:var(--accent2);}
  .bar:hover{fill:var(--accent);}
  .legend-label{font-size:10.5px; fill:var(--muted);}
</style>
</head>
<body>

<h1>Rapport météo interactif — Normandie</h1>
<div class="sub">Généré le __GENERATED_AT__ &nbsp;·&nbsp; source : F/GB9/data/meteo_archive.db &nbsp;·&nbsp; heures locales Paris (UTC+__UTC_OFFSET__)</div>

<!-- ======================= BLOC A — Exploration circadienne ======================= -->
<div class="panel">
  <h2>A · Pattern circadien par variable</h2>
  <div class="controls">
    <div class="control">
      <label>Variable</label>
      <select id="sel-variable"></select>
    </div>
    <div class="control">
      <label>Vue</label>
      <select id="sel-view">
        <option value="mean">Valeur brute (moyenne)</option>
        <option value="median">Médiane</option>
        <option value="sigma">Écart-type (σ)</option>
        <option value="variance">Variance (σ²)</option>
        <option value="q1">Q1 (quartile 25%)</option>
        <option value="q3">Q3 (quartile 75%)</option>
        <option value="lowpass">Passe-bas (lissage __LOWPASS__ jours)</option>
      </select>
    </div>
    <div class="control" style="max-width:260px;">
      <label>Zoom jour (glisser sur l'axe gauche)</label>
    </div>
  </div>
  <div style="position:relative;">
    <svg id="heatmap"></svg>
    <div id="tooltip"></div>
  </div>
  <div class="stats-grid" id="stats-panel"></div>
</div>

<!-- ======================= BLOC B — Score d'anomalie par date ======================= -->
<div class="panel">
  <h2>B · Score d'anomalie par date (Open-Meteo, pondération égale par variable)</h2>
  <div class="controls">
    <div class="control">
      <label>Date début séquence</label>
      <input type="date" id="date-start">
    </div>
    <div class="control">
      <label>Date fin séquence</label>
      <input type="date" id="date-end">
    </div>
    <div class="control">
      <label>Days back (J-…)</label>
      <input type="number" id="days-back" value="__DAYS_BACK_DEFAULT__">
    </div>
    <div class="control checkbox-row" style="padding-bottom:7px;">
      <input type="checkbox" id="chk-night">
      <label for="chk-night">Normaliser / atténuer les effets nuit</label>
    </div>
    <div class="control">
      <button id="btn-analyser">Analyser</button>
    </div>
  </div>
  <div id="score-status"></div>
  <svg id="score-chart"></svg>
</div>

<script>
const DATA = __DATA_JSON__;

// ---------------------------------------------------------------------------
// BLOC A — Heatmap D3 interactive
// ---------------------------------------------------------------------------
const selVariable = d3.select("#sel-variable");
const selView = d3.select("#sel-view");
const tooltip = d3.select("#tooltip");
const statsPanel = d3.select("#stats-panel");

selVariable.selectAll("option")
  .data(DATA.variables)
  .join("option")
  .attr("value", d => d)
  .text(d => d);

const CELL_HEIGHT = __CELL_HEIGHT__;      // px par ligne (jour) -> cellules x4
const MIN_HEIGHT  = __MIN_HEIGHT__;       // hauteur minimale du tracé
const Y_TICKS_MAX = __Y_TICKS_MAX__;      // nb max de labels sur l'axe Y de la heatmap
const margin = {top: 20, right: 30, bottom: 40, left: 60};
const width = __HEATMAP_WIDTH__ - margin.left - margin.right;

const svg = d3.select("#heatmap");

const g = svg.append("g").attr("transform", `translate(${margin.left},${margin.top})`);
const gCells = g.append("g");
const gAxisX = g.append("g").attr("class", "axis");
const gAxisY = g.append("g").attr("class", "axis");
const gBrushY = g.append("g").attr("class", "brush-y");

const LOWPASS_WINDOW = DATA.lowpass_window_days || 5;
const lowpassCache = {};   // cache par variable : grille moyenne lissée

// Grille affichée selon la vue choisie
function getGrid(d, view){
  switch (view){
    case "mean":    return d.grid_mean;
    case "median":  return d.grid_median;
    case "sigma":   return d.grid_sigma;
    case "variance": return d.grid_sigma.map(v => (v === null || v === undefined) ? null : v * v);
    case "q1":      return d.grid_q1;
    case "q3":      return d.grid_q3;
    case "lowpass": return lowpassGrid(d);
    default:        return d.grid_mean;
  }
}

// Passe-bas : moyenne glissante circulaire de grid_mean le long de l'axe jour
function lowpassGrid(d){
  const varName = d.jours ? d : null;   // identité de variable via objets ; on cache clé implicite
  // clé de cache : on utilise l'objet lui-même
  if (lowpassCache._current && lowpassCache._current.d === d) return lowpassCache._current.grid;
  const nJ = d.jours.length, nH = d.heures.length;
  const k = Math.max(0, Math.floor(LOWPASS_WINDOW / 2));
  const src = d.grid_mean;
  const out = new Array(nJ * nH).fill(null);
  d.jours.forEach((j, ji) => {
    d.heures.forEach((h, hi) => {
      let s = 0, c = 0;
      for (let off = -k; off <= k; off++){
        const jj = (ji + off + nJ) % nJ;   // wrap circulaire sur l'axe jour
        const v = src[jj * nH + hi];
        if (v !== null && v !== undefined){ s += v; c++; }
      }
      out[ji * nH + hi] = c ? Math.round((s / c) * 10000) / 10000 : null;
    });
  });
  lowpassCache._current = {d, grid: out};
  return out;
}

function colorScale(values, view){
  const extent = d3.extent(values.filter(v => v !== null && v !== undefined));
  // vues de "niveau" (moyenne, médiane, Q1, Q3, passe-bas) -> RdBu inversé
  // vues de dispersion (sigma, variance) -> Viridis
  if (view === "sigma" || view === "variance")
    return d3.scaleSequential(d3.interpolateViridis).domain(extent);
  return d3.scaleSequential(d3.interpolateRdBu).domain([extent[1], extent[0]]);
}

function renderHeatmap(){
  const varName = selVariable.property("value");
  const view = selView.property("value");
  const d = DATA.data[varName];
  const jours = d.jours, heures = d.heures;
  const grid = getGrid(d, view);

  // --- hauteur ADAPTATIVE : nb_jours * CELL_HEIGHT -> cellules toujours lisibles
  const plotHeight = Math.max(MIN_HEIGHT, jours.length * CELL_HEIGHT);
  svg.attr("width", width + margin.left + margin.right)
     .attr("height", plotHeight + margin.top + margin.bottom);
  gAxisX.attr("transform", `translate(0,${plotHeight})`);

  const x = d3.scaleBand().domain(heures).range([0, width]).padding(0.02);
  const yFull = d3.scaleBand().domain(jours).range([0, plotHeight]).padding(__HEATMAP_PADDING__);
  const color = colorScale(grid, view);

  gAxisX.call(d3.axisBottom(x).tickValues(heures.filter((h,i)=> i % 2 === 0)));
  gAxisY.call(d3.axisLeft(yFull).tickValues(jours.filter((j,i)=> i % Math.max(1, Math.ceil(jours.length/Y_TICKS_MAX)) === 0)));

  const cellsData = [];
  jours.forEach((j, ji) => {
    heures.forEach((h, hi) => {
      const idx = ji * heures.length + hi;
      cellsData.push({
        jour: j, heure: h,
        mean: d.grid_mean[idx], sigma: d.grid_sigma[idx],
        q1: d.grid_q1[idx], q3: d.grid_q3[idx],
        val: grid[idx],
      });
    });
  });

  const cells = gCells.selectAll("rect").data(cellsData, dd => dd.jour + "_" + dd.heure);
  cells.join("rect")
    .attr("x", dd => x(dd.heure))
    .attr("y", dd => yFull(dd.jour))
    .attr("width", x.bandwidth())
    .attr("height", dd => Math.max(1, yFull.bandwidth()))
    .attr("fill", dd => dd.val === null ? "#1a1a2a" : color(dd.val))
    .style("display", null)
    .on("mousemove", (event, dd) => {
      tooltip.style("opacity", 1)
        .style("left", (event.pageX + 14) + "px")
        .style("top", (event.pageY - 10) + "px")
        .html(`
          <b>Jour J-${dd.jour} · ${dd.heure}h (Paris)</b><br>
          Température / valeur moyenne : ${dd.mean ?? "—"}<br>
          σ (écart-type) : ${dd.sigma ?? "—"}<br>
          Q1 cellule : ${dd.q1 ?? "—"} &nbsp; Q3 cellule : ${dd.q3 ?? "—"}
        `);
    })
    .on("mouseleave", () => tooltip.style("opacity", 0));

  // Brush vertical (zoom jour) — recalcule juste l'échelle Y affichée
  const brushY = d3.brushY()
    .extent([[0,0],[0,plotHeight]])
    .on("end", (event) => {
      if (!event.selection) return;
      const [y0, y1] = event.selection;
      const visibleJours = jours.filter(j => {
        const yy = yFull(j);
        return yy >= y0 && yy <= y1;
      });
      if (visibleJours.length > 1) {
        yFull.domain(visibleJours);
        gAxisY.call(d3.axisLeft(yFull).tickValues(visibleJours.filter((j,i)=> i % Math.max(1,Math.ceil(visibleJours.length/Y_TICKS_MAX)) === 0)));
        gCells.selectAll("rect")
          .attr("y", dd => yFull(dd.jour) ?? -100)
          .attr("height", dd => Math.max(1, yFull.bandwidth()))
          .style("display", dd => visibleJours.includes(dd.jour) ? null : "none");
      }
      gBrushY.call(brushY.move, null);
    });
  gBrushY.call(brushY);

  // panneau de stats : vues de dispersion -> stats sigma, sinon stats brutes
  const dispersive = (view === "sigma" || view === "variance");
  renderStats(dispersive ? d.stats_sigma : d.stats_raw, varName, view);
}

function renderStats(stats, varName, view){
  const labels = {
    mean: "valeur brute (moyenne)", median: "médiane",
    sigma: "σ (variabilité)", variance: "variance (σ²)",
    q1: "Q1 (quartile 25%)", q3: "Q3 (quartile 75%)",
    lowpass: "passe-bas (" + LOWPASS_WINDOW + " jours)",
  };
  const items = [
    ["mu", "μ moyenne"], ["med", "médiane"], ["sigma", "σ global"],
    ["q1", "Q1"], ["q3", "Q3"],
  ];
  statsPanel.html("");
  statsPanel.append("div").style("width","100%").style("font-size","11.5px").style("color","var(--muted)")
    .text(`${varName} — ${labels[view] || view}`);
  items.forEach(([k, lab]) => {
    const s = statsPanel.append("div").attr("class", "stat");
    s.append("div").attr("class", "k").text(lab);
    s.append("div").attr("class", "v").text(stats[k] ?? "—");
  });
}

selVariable.on("change", renderHeatmap);
selView.on("change", renderHeatmap);
renderHeatmap();

// ---------------------------------------------------------------------------
// BLOC B — Score d'anomalie par date (fetch Open-Meteo côté client)
// ---------------------------------------------------------------------------
const statusEl = document.getElementById("score-status");

function toISO(d){ return d.toISOString().slice(0,10); }

async function fetchOpenMeteo(dateFrom, dateTo){
  const varNames = DATA.variables.map(v => DATA.openmeteo_var_map[v] || v);
  const url = `https://archive-api.open-meteo.com/v1/archive?latitude=${DATA.latitude}&longitude=${DATA.longitude}` +
              `&start_date=${dateFrom}&end_date=${dateTo}&hourly=${varNames.join(",")}&timezone=Europe%2FParis`;
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Open-Meteo HTTP ${resp.status}`);
  return await resp.json();
}

function computeScoreForDate(hourlyByVar, dateStr, jourBaselineIndex, attenuateNight){
  let total = 0, weightSum = 0;
  const contributions = [];

  DATA.variables.forEach(varName => {
    const d = DATA.data[varName];
    const importance = DATA.variable_importance[varName] || 0;
    const heures = d.heures;

    for (let h = 0; h < 24; h++){
      const key = `${dateStr}T${String(h).padStart(2,"0")}:00`;  // heure locale Paris
      const arr = hourlyByVar[varName];
      if (!arr) continue;
      const idxTime = arr.time.indexOf(key);
      if (idxTime === -1) continue;
      const rawVal = arr.values[idxTime];
      if (rawVal === null || rawVal === undefined) continue;

      const hi = heures.indexOf(h);
      if (hi === -1) continue;
      const cellIdx = jourBaselineIndex * heures.length + hi;
      const mu = d.grid_mean[cellIdx];
      const sigma = d.grid_sigma[cellIdx];
      if (mu === null || sigma === null || sigma === 0) continue;

      let z = Math.abs((rawVal - mu) / sigma);
      let w = importance;
      if (attenuateNight && DATA.night_hours.includes(h)){
        w *= DATA.night_attenuation_factor;
      }
      total += z * w;
      weightSum += w;
      contributions.push({varName, h, z: Math.round(z*100)/100});
    }
  });

  const score = weightSum > 0 ? total / weightSum : null;
  contributions.sort((a,b) => b.z - a.z);
  return {score: score === null ? null : Math.round(score*1000)/1000, top: contributions.slice(0,3)};
}

async function runAnalysis(){
  const startStr = document.getElementById("date-start").value;
  const endStr = document.getElementById("date-end").value;
  const daysBack = parseInt(document.getElementById("days-back").value, 10) || DATA.days_back_default;
  const attenuateNight = document.getElementById("chk-night").checked;

  if (!startStr || !endStr){
    statusEl.textContent = "Merci de renseigner les deux dates de la séquence.";
    return;
  }

  const start = new Date(startStr + "T00:00:00");
  const end = new Date(endStr + "T00:00:00");
  const fetchFrom = new Date(start);
  fetchFrom.setDate(fetchFrom.getDate() + daysBack);

  statusEl.textContent = `Récupération Open-Meteo du ${toISO(fetchFrom)} au ${toISO(end)}…`;

  let json;
  try {
    json = await fetchOpenMeteo(toISO(fetchFrom), toISO(end));
  } catch (err){
    statusEl.textContent = "Échec de la récupération Open-Meteo : " + err.message;
    return;
  }

  const hourlyByVar = {};
  DATA.variables.forEach(varName => {
    const omKey = DATA.openmeteo_var_map[varName] || varName;
    if (json.hourly && json.hourly[omKey]){
      hourlyByVar[varName] = {time: json.hourly.time, values: json.hourly[omKey]};
    }
  });

  const jourBaselineIndex = 0;

  const results = [];
  let cursor = new Date(start);
  while (cursor <= end){
    const dateStr = toISO(cursor);
    const r = computeScoreForDate(hourlyByVar, dateStr, jourBaselineIndex, attenuateNight);
    results.push({date: dateStr, ...r});
    cursor.setDate(cursor.getDate() + 1);
  }

  statusEl.textContent = `${results.length} date(s) analysée(s). Survolez les barres pour le détail.`;
  renderScoreChart(results);
}



function renderScoreChart(results){
  const svgS = d3.select("#score-chart");
  svgS.selectAll("*").remove();
  const m = {top: 20, right: 20, bottom: 60, left: 50};
  const w = 900 - m.left - m.right;
  const h = 260 - m.top - m.bottom;
  svgS.attr("width", w + m.left + m.right).attr("height", h + m.top + m.bottom);
  const gS = svgS.append("g").attr("transform", `translate(${m.left},${m.top})`);

  const x = d3.scaleBand().domain(results.map(r => r.date)).range([0, w]).padding(0.15);

  // --- Échelle Y : max arrondi, 8 divisions principales, 8 subdivisions chacune ---
  const yMax = d3.max(results, r => r.score || 0) * 1.15 || 1;
  const y = d3.scaleLinear().domain([0, yMax]).range([h, 0]);

  const mainTicks = d3.ticks(0, yMax, 8);              // ~8 valeurs "propres"
  const step = mainTicks[1] - mainTicks[0];
  const allTicks = d3.range(0, yMax + step, step / 8); // 8 subdivisions par intervalle

  // Axe X (inchangé)
  gS.append("g").attr("class","axis").attr("transform",`translate(0,${h})`)
    .call(d3.axisBottom(x).tickFormat(d => d.slice(5)))
    .selectAll("text").attr("transform","rotate(-45)").style("text-anchor","end");

  // Grille horizontale légère sur les ticks principaux (facilite la lecture des barres)
  gS.selectAll("line.grid")
    .data(mainTicks).join("line")
    .attr("class","grid")
    .attr("x1", 0).attr("x2", w)
    .attr("y1", d => y(d)).attr("y2", d => y(d))
    .style("stroke","#e0e0e0").style("stroke-dasharray","3,3");

  // Axe Y : principaux longs et labellisés, subdivisions courtes et muettes
  gS.append("g").attr("class","axis")
    .call(d3.axisLeft(y)
      .tickValues(allTicks)
      .tickSize((d) => (d % step === 0) ? -6 : -3)
      .tickFormat((d) => (Math.abs(d % step) < 1e-9) ? d : "")
    )
    .call(g => g.selectAll("line")
      .attr("stroke", (d) => (Math.abs(d % step) < 1e-9) ? null : "#aaa"));

  // Barres (inchangé)
  gS.selectAll("rect").data(results).join("rect")
    .attr("class","bar")
    .attr("x", r => x(r.date))
    .attr("y", r => y(r.score || 0))
    .attr("width", x.bandwidth())
    .attr("height", r => h - y(r.score || 0))
    .on("mousemove", (event, r) => {
      const topStr = r.top.map(t => `${t.varName} (${t.h}h) z=${t.z}`).join("<br>");
      tooltip.style("opacity",1)
        .style("left",(event.pageX+14)+"px")
        .style("top",(event.pageY-10)+"px")
        .html(`<b>${r.date}</b><br>Score : ${r.score ?? "—"}<br><br>Top contributions :<br>${topStr || "—"}`);
    })
    .on("mouseleave", () => tooltip.style("opacity",0));
}

document.getElementById("btn-analyser").addEventListener("click", runAnalysis);
</script>
</body>
</html>
"""


def render_html(payload: dict, output_path: str) -> None:
    html = HTML_TEMPLATE
    html = html.replace("__GENERATED_AT__", payload["generated_at"])
    html = html.replace("__DAYS_BACK_DEFAULT__", str(payload["days_back_default"]))
    html = html.replace("__UTC_OFFSET__", str(UTC_OFFSET_HOURS))
    html = html.replace("__HEATMAP_WIDTH__", str(HEATMAP_WIDTH_TOTAL))
    html = html.replace("__HEATMAP_PADDING__", str(HEATMAP_PADDING))
    html = html.replace("__CELL_HEIGHT__", str(HEATMAP_CELL_HEIGHT_PX))
    html = html.replace("__MIN_HEIGHT__", str(HEATMAP_MIN_HEIGHT_PX))
    html = html.replace("__Y_TICKS_MAX__", str(HEATMAP_Y_TICKS_MAX))
    html = html.replace("__LOWPASS__", str(LOWPASS_WINDOW_DAYS))
    html = html.replace("__DATA_JSON__", json.dumps(payload, ensure_ascii=False))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[OK] Rapport généré : {output_path}")


def main():
    payload = build_payload(DB_PATH)
    render_html(payload, OUTPUT_HTML)


if __name__ == "__main__":
    main()
