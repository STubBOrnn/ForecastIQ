/* ForecastIQ dashboard logic
 * 1. Load data/forecastiq.json
 * 2. Fill the controls
 * 3. Draw cards, charts, insights and table for the selected series
 * 4. Redraw whenever a control changes
 */
"use strict";

const DATA_URL = "data/forecastiq.json";
const COLORS = { actual: "#2a6f97", forecast: "#d9480f", band: "rgba(217,72,15,0.15)",
                 good: "#2b8a3e", bad: "#c92a2a", muted: "#9aa5b1" };

// Everything the page needs to remember lives in one object.
const state = { data: null, sectorId: null, group: "all", range: "all",
                showInterval: true, compareKey: "forecast_yoy_pct" };
const charts = {};   // Chart.js objects, so we can destroy them before redrawing

// ---------- small formatting helpers ----------
const monthFmt = new Intl.DateTimeFormat("en-IN", { month: "short", year: "numeric", timeZone: "UTC" });
function monthLabel(iso) { return monthFmt.format(new Date(iso + "T00:00:00Z")); }
function num(x, d = 1) { return x === null || x === undefined ? "n/a" : x.toFixed(d); }
function pct(x, d = 1) {
  if (x === null || x === undefined) return "n/a";
  return (x > 0 ? "+" : "") + x.toFixed(d) + "%";
}
function cls(x) { return x === null || x === undefined ? "" : x >= 0 ? "up" : "down"; }

// ---------- start-up ----------
async function init() {
  try {
    const response = await fetch(DATA_URL);
    if (!response.ok) throw new Error(`HTTP ${response.status} while loading ${DATA_URL}`);
    state.data = await response.json();
  } catch (err) {
    document.getElementById("meta").textContent =
      "Could not load forecast data. If you opened index.html by double-clicking, " +
      "start a local server instead (see README). Details: " + err.message;
    return;
  }
  if (typeof Chart === "undefined") {
    document.getElementById("meta").textContent = "Chart.js failed to load (check your internet connection).";
    return;
  }
  renderMeta();
  state.sectorId = state.data.sectors[0].id;
  fillSectorSelect();
  wireControls();
  renderAll();
}

function renderMeta() {
  const m = state.data.metadata;
  const meta = document.getElementById("meta");
  const generated = new Date(m.generated_at).toLocaleDateString("en-IN",
    { day: "numeric", month: "short", year: "numeric" });
  meta.textContent = `Latest data: ${monthLabel(m.last_actual_date)} · ` +
    `Forecast horizon: ${m.forecast_horizon_months} months · Last updated: ${generated} · ` +
    `Base: ${m.base_year} · Source: `;
  if (m.data_source_url) {
    const a = document.createElement("a");
    a.href = m.data_source_url; a.target = "_blank"; a.rel = "noopener";
    a.textContent = m.data_source;
    meta.appendChild(a);
  } else {
    meta.append(m.data_source);
  }
  document.getElementById("synthetic-banner").hidden = !m.is_synthetic;
  document.getElementById("footer").textContent =
    `ForecastIQ · Data: ${m.data_source} · Model: ${m.model.name} · Insights: ${m.insights_method}`;
}

function visibleSectors() {
  return state.data.sectors.filter(s => state.group === "all" || s.group === state.group);
}

function fillSectorSelect() {
  const select = document.getElementById("sector-select");
  select.innerHTML = "";
  for (const s of visibleSectors()) {
    const opt = document.createElement("option");
    opt.value = s.id; opt.textContent = s.name;
    select.appendChild(opt);
  }
  if (!visibleSectors().some(s => s.id === state.sectorId)) {
    state.sectorId = visibleSectors()[0].id;
  }
  select.value = state.sectorId;
}

function wireControls() {
  document.getElementById("group-select").addEventListener("change", e => {
    state.group = e.target.value; fillSectorSelect(); renderAll();
  });
  document.getElementById("sector-select").addEventListener("change", e => {
    state.sectorId = e.target.value; renderAll();
  });
  document.getElementById("range-select").addEventListener("change", e => {
    state.range = e.target.value; renderAll();
  });
  document.getElementById("interval-toggle").addEventListener("change", e => {
    state.showInterval = e.target.checked; renderAll();
  });
  document.querySelectorAll('input[name="compare"]').forEach(r =>
    r.addEventListener("change", e => { state.compareKey = e.target.value; renderCompare(); }));
}

function currentSector() {
  return state.data.sectors.find(s => s.id === state.sectorId);
}

function renderAll() {
  const s = currentSector();
  renderCards(s);
  renderTrend(s);
  renderBacktest(s);
  renderYoY(s);
  renderCompare();
  renderInsights();
  renderTable(s);
}

// ---------- KPI cards ----------
function renderCards(s) {
  const sum = s.summary, m = s.metrics;
  const cards = [
    { label: `Latest index (${sum.latest_label})`, value: num(sum.last_actual_value),
      sub: "Base year = 100" },
    { label: "Latest year-on-year growth", value: pct(sum.latest_yoy_pct),
      cls: cls(sum.latest_yoy_pct), sub: `vs ${sum.latest_label.replace(/\d{4}/, y => y - 1)}` },
    { label: `Forecast for ${sum.forecast_end_label}`, value: num(sum.forecast_end_value),
      sub: `${pct(sum.forecast_yoy_pct)} vs a year earlier`, subCls: cls(sum.forecast_yoy_pct) },
    { label: "Hold-out error (MAPE)", value: m ? num(m.holdout_mape, 2) + "%" : "n/a",
      sub: m ? (m.beats_best_baseline ? `Beats the best simple baseline (${m.best_baseline})` :
                `Less accurate than the ${m.best_baseline} baseline`) : "" },
  ];
  const box = document.getElementById("cards");
  box.innerHTML = "";
  for (const c of cards) {
    const div = document.createElement("div");
    div.className = "card";
    div.innerHTML = `<div class="label"></div><div class="value"></div><div class="sub"></div>`;
    div.querySelector(".label").textContent = c.label;
    div.querySelector(".value").textContent = c.value;
    if (c.cls) div.querySelector(".value").classList.add(c.cls);
    div.querySelector(".sub").textContent = c.sub;
    if (c.subCls) div.querySelector(".sub").classList.add(c.subCls);
    box.appendChild(div);
  }
}

// ---------- chart helpers ----------
function draw(id, config) {
  if (charts[id]) charts[id].destroy();          // remove the old chart first
  charts[id] = new Chart(document.getElementById(id), config);
}

const baseOptions = {
  responsive: true, maintainAspectRatio: false,
  interaction: { mode: "index", intersect: false },
  plugins: { legend: { labels: { boxWidth: 14 } } },
};

function sliceHistory(history) {
  if (state.range === "all") return history;
  return history.slice(-Number(state.range));
}

// ---------- main trend + forecast chart ----------
function renderTrend(s) {
  const hist = sliceHistory(s.history);
  const fc = s.forecast;
  const labels = [...hist.map(p => p.date), ...fc.map(p => p.date)].map(monthLabel);
  const pad = n => Array(n).fill(null);
  const last = hist[hist.length - 1];

  const actual = [...hist.map(p => p.value), ...pad(fc.length)];
  // Start the forecast line at the last actual point so the two lines join.
  const forecast = [...pad(hist.length - 1), last.value, ...fc.map(p => p.yhat)];
  const lower = [...pad(hist.length - 1), last.value, ...fc.map(p => p.yhat_lower)];
  const upper = [...pad(hist.length - 1), last.value, ...fc.map(p => p.yhat_upper)];

  const datasets = [
    { label: "Actual", data: actual, borderColor: COLORS.actual, backgroundColor: COLORS.actual,
      pointRadius: 0, borderWidth: 2, tension: 0.2 },
    { label: "Forecast", data: forecast, borderColor: COLORS.forecast, backgroundColor: COLORS.forecast,
      borderDash: [6, 4], pointRadius: 3, borderWidth: 2 },
  ];
  if (state.showInterval) {
    datasets.push(
      { label: "Lower 80%", data: lower, borderColor: "transparent", pointRadius: 0, fill: false },
      { label: "Upper 80%", data: upper, borderColor: "transparent", pointRadius: 0,
        backgroundColor: COLORS.band, fill: "-1" });   // fill down to the previous dataset
  }
  draw("trend-chart", {
    type: "line", data: { labels, datasets },
    options: { ...baseOptions,
      plugins: { ...baseOptions.plugins,
        legend: { labels: { boxWidth: 14, filter: item => !item.text.includes("80%") } },
        tooltip: { callbacks: { label: c => c.raw === null ? null : `${c.dataset.label}: ${c.raw.toFixed(1)}` } } },
      scales: { y: { title: { display: true, text: "Index" } },
                x: { ticks: { maxTicksLimit: 12 } } } },
  });
}

// ---------- actual vs predicted ----------
function renderBacktest(s) {
  const b = s.backtest;
  const hint = document.getElementById("backtest-hint");
  if (!b.length) { hint.textContent = "No back-test results in the data file."; return; }
  hint.textContent = `Trained only on data before ${monthLabel(b[0].date)}; ` +
    `these ${b.length} months were hidden from the model. MAE ${num(s.metrics.holdout_mae, 2)} points, ` +
    `interval coverage ${num(s.metrics.holdout_interval_coverage_pct, 0)}%.`;
  draw("backtest-chart", {
    type: "line",
    data: { labels: b.map(p => monthLabel(p.date)), datasets: [
      { label: "Actual", data: b.map(p => p.actual), borderColor: COLORS.actual,
        backgroundColor: COLORS.actual, pointRadius: 4 },
      { label: "Predicted", data: b.map(p => p.predicted), borderColor: COLORS.forecast,
        backgroundColor: COLORS.forecast, borderDash: [6, 4], pointRadius: 4 },
      { label: "Lower 80%", data: b.map(p => p.lower), borderColor: "transparent", pointRadius: 0, fill: false },
      { label: "Upper 80%", data: b.map(p => p.upper), borderColor: "transparent", pointRadius: 0,
        backgroundColor: COLORS.band, fill: "-1" },
    ] },
    options: { ...baseOptions,
      plugins: { legend: { labels: { boxWidth: 14, filter: i => !i.text.includes("80%") } } } },
  });
}

// ---------- YoY growth bars ----------
function renderYoY(s) {
  const pts = sliceHistory(s.history).filter(p => p.yoy_growth_pct !== null);
  draw("yoy-chart", {
    type: "bar",
    data: { labels: pts.map(p => monthLabel(p.date)), datasets: [{
      label: "YoY growth %", data: pts.map(p => p.yoy_growth_pct),
      backgroundColor: pts.map(p => p.yoy_growth_pct >= 0 ? COLORS.good : COLORS.bad) }] },
    options: { ...baseOptions, plugins: { legend: { display: false } },
      scales: { y: { title: { display: true, text: "%" } }, x: { ticks: { maxTicksLimit: 10 } } } },
  });
}

// ---------- comparison across sectors ----------
function renderCompare() {
  const key = state.compareKey;
  const rows = visibleSectors().map(s => ({ id: s.id, name: s.name, v: s.summary[key] }))
                               .filter(r => r.v !== null)
                               .sort((a, b) => b.v - a.v);
  const isVol = key === "mom_volatility_pct";
  draw("compare-chart", {
    type: "bar",
    data: { labels: rows.map(r => r.name), datasets: [{
      label: key, data: rows.map(r => r.v),
      backgroundColor: rows.map(r => r.id === state.sectorId ? COLORS.forecast :
        isVol ? COLORS.actual : (r.v >= 0 ? COLORS.good : COLORS.bad)) }] },
    options: { ...baseOptions, indexAxis: "y", plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: isVol ? "percentage points" : "%" } } } },
  });
}

// ---------- insights ----------
function renderInsights() {
  const ul = document.getElementById("insights");
  ul.innerHTML = "";
  for (const ins of state.data.insights) {
    const li = document.createElement("li");
    li.textContent = ins.text;          // textContent: never interpret data as HTML
    li.className = ins.type;
    ul.appendChild(li);
  }
}

// ---------- forecast table ----------
function renderTable(s) {
  document.getElementById("table-title").textContent = s.name;
  const body = document.getElementById("forecast-table");
  body.innerHTML = "";
  for (const p of s.forecast) {
    const tr = document.createElement("tr");
    for (const cell of [monthLabel(p.date), num(p.yhat), num(p.yhat_lower), num(p.yhat_upper)]) {
      const td = document.createElement("td");
      td.textContent = cell;
      tr.appendChild(td);
    }
    body.appendChild(tr);
  }
}

document.addEventListener("DOMContentLoaded", init);
