/* Caudal-COL: página de consulta. Habla con la API (window.CAUDAL_API, o el mismo origen). Sin datos, muestra la estructura con marcadores x,xx. */
(() => {
"use strict";

const COLOR = {"Magdalena-Cauca": "#1f5fa8", "Caribe": "#eb6834", "Orinoco": "#1baf7a", "Pacífico": "#eda100", "Amazonas": "#e87ba4"};
const ORDEN = Object.keys(COLOR);
const COLOR_MOD = {"Ridge": "#8b9099", "Random Forest": "#1baf7a", "Gradient boosting": "#1f5fa8", "LSTM": "#eda100",
                   "Gradient boosting v2": "#0e9aa7", "LSTM v3 global": "#9b59b6", "LSTM v3 ajustado": "#d62728"};
const ETIQUETA = {"Ridge": "Ridge · línea base", "Random Forest": "Random Forest · v1", "Gradient boosting": "Gradient boosting · v1", "LSTM": "LSTM Keras · v1",
                  "Gradient boosting v2": "Gradient boosting con pesos · v2", "LSTM v3 global": "LSTM global · v3", "LSTM v3 ajustado": "LSTM ajustado por región · v3"};
const DESCR_MOD = {"Ridge": "regresión lineal con regularización · línea base", "Random Forest": "bosque aleatorio", "Gradient boosting": "árboles potenciados",
                   "LSTM": "red recurrente regional (Keras, CPU) · ventanas de 365 días", "Gradient boosting v2": "con pesos por cuenca, tras ocho cambios de objetivo, variables, capacidad y región",
                   "LSTM v3 global": "LSTM en GPU preentrenado con todas las cuencas", "LSTM v3 ajustado": "el global con un ajuste fino por región"};
const et = m => ETIQUETA[m] || m;
const BASE = "Ridge";
const API_BASE = (window.CAUDAL_API || "").replace(/\/$/, "");      // la inyecta la aplicación de Streamlit que aloja esta página
const $ = id => document.getElementById(id);
const fmt = (x, d = 2) => (x == null || Number.isNaN(x)) ? "x,xx" : x.toFixed(d).replace(".", ",");
const fmtQ = x => x == null ? "x,xx" : fmt(x, x >= 100 ? 0 : x >= 10 ? 1 : 2);
const miles = x => x == null ? "x,xx" : Math.round(x).toLocaleString("es-CO");
const pct = (x, d = 0) => x == null ? "x,xx" : fmt(100 * x, d) + " %";
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const fechaLarga = iso => new Date(iso + "T12:00:00").toLocaleDateString("es-CO", {day: "numeric", month: "long", year: "numeric"});
const MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"];
const mesCorto = m => { const [y, mo] = m.split("-"); return MESES[+mo - 1] + " " + y.slice(2); };
const med = a => { const x = a.filter(v => v != null && !Number.isNaN(v)).sort((p, q) => p - q); return x.length ? (x[(x.length - 1) >> 1] + x[x.length >> 1]) / 2 : null; };

/* insignias y avisos con las clases de Bootstrap */
const INS = {verde: "text-bg-success", ambar: "text-bg-warning", rojo: "text-bg-danger", naranja: "text-bg-orange", azul: "text-bg-primary", nd: "text-bg-secondary"};
const AVISO = {alta: "alert-success", media: "alert-warning", baja: "alert-orange", muybaja: "alert-danger", nd: "alert-secondary"};
function insignia(el, color, texto) { el.className = "badge rounded-pill " + INS[color]; el.textContent = texto; }
const sello = ok => ok == null ? "" : `<span class="badge ${ok ? "text-bg-success" : "text-bg-danger"}">${ok ? "cumple" : "no cumple"}</span>`;
const barraHtml = (valor, meta) => `<div class="progress mt-2 position-relative" style="height:6px;overflow:visible"><div class="progress-bar" style="width:${clamp(valor, 0, 1) * 100}%"></div>${meta != null ? `<span class="meta-tick" style="left:${clamp(meta, 0, 1) * 100}%"></span>` : ""}</div>`;

const E = {salud: null, metas: {}, cuencas: [], porId: {}, modelos: [], modelo: null, como: "no_vista", comoGlobal: "no_vista", gid: null, region: "Todas", unidad: "m3s",
           colorMapa: "region", serie: null, alertas: null, vol: null, mets: [], dia: null, diaGid: null, cache: {}, geo: null, mapa: null, mapaListo: false, graf: {}, comoDiag: "no_vista"};

async function api(ruta, params) {
  const q = new URLSearchParams(Object.entries(params || {}).filter(([, v]) => v != null));
  const r = await fetch(API_BASE + ruta + (q.toString() ? "?" + q : ""));
  if (!r.ok) { const j = await r.json().catch(() => ({detail: r.statusText})); throw new Error(j.detail || r.statusText); }
  return r.json();
}
async function metricas(modelo, como) {            // métricas de todas las cuencas para un modelo (una llamada, con caché)
  const k = `${modelo}|${como}`;
  if (!E.cache[k]) E.cache[k] = Object.fromEntries((await api("/metricas", {modelo, como})).map(r => [r.gauge_id, r]));
  return E.cache[k];
}
function banner(html) { const b = $("banner"); b.innerHTML = html; b.hidden = !html; }

/* ------------------------------------------------------------------ pestañas y controles */
function pestanas() {
  document.querySelectorAll(".tab").forEach(t => t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(x => x.classList.toggle("active", x === t));
    document.querySelectorAll(".vista").forEach(v => v.classList.toggle("on", v.id === "v-" + t.dataset.vista));
    setTimeout(() => { E.mapa && E.mapa.resize(); Object.values(E.graf).forEach(g => g.resize()); }, 30);
    if (t.dataset.vista === "modelos") renderModelos();
    if (t.dataset.vista === "metodo") renderMetas();
    if (t.dataset.vista === "diagnostico") renderDiagnostico();
  }));
  document.querySelectorAll("[data-ir]").forEach(b => b.addEventListener("click", () => document.querySelector(`.tab[data-vista="${b.dataset.ir}"]`).click()));
}
function segmentado(id, clave, alCambiar) {
  $(id).addEventListener("click", e => {
    const b = e.target.closest("button"); if (!b) return;
    $(id).querySelectorAll("button").forEach(x => x.classList.toggle("active", x === b));
    alCambiar(b.dataset[clave]);
  });
}
function evaluacionTexto() {
  $("f-evaluacion").textContent = E.como === "no_vista" ? "· el modelo no vio esta cuenca al entrenarse" : "· la cuenca sí estuvo en el entrenamiento";
}

/* región y cuenca: dos listas, el código escrito y el mapa están siempre sincronizados */
function poblarRegiones() {
  const n = r => E.cuencas.filter(c => c.region === r).length;
  $("f-region").innerHTML = `<option value="Todas">Todas las regiones (${E.cuencas.length})</option>` + ORDEN.filter(n).map(r => `<option value="${r}">${r} (${n(r)})</option>`).join("");
  $("f-region").value = E.region;
}
const cuencasDeRegion = () => E.cuencas.filter(c => E.region === "Todas" || c.region === E.region).sort((a, b) => a.gauge_id.localeCompare(b.gauge_id));
function poblarCuencas() {
  const lista = cuencasDeRegion();
  $("f-cuenca").innerHTML = lista.map(c => `<option value="${c.gauge_id}">${c.gauge_id} · ${miles(c.area_km2)} km²</option>`).join("");
  if (E.gid && E.porId[E.gid] && lista.includes(E.porId[E.gid])) $("f-cuenca").value = E.gid;
  return lista;
}
function filtrarMapaPorRegion(ajustar) {
  if (!E.mapaListo) return;
  const f = E.region === "Todas" ? null : ["==", ["get", "region"], E.region];
  for (const id of ["c-fill", "c-line", "puntos"]) E.mapa.setFilter(id, f);
  if (ajustar) {
    const pts = cuencasDeRegion().filter(c => c.lon != null);
    if (pts.length) { const b = new maplibregl.LngLatBounds(); pts.forEach(c => b.extend([c.lon, c.lat])); E.mapa.fitBounds(b, {padding: 60, duration: 800, maxZoom: 8}); }
  }
}
function cambiarRegion(r) {
  E.region = r; $("f-region").value = r;
  const lista = poblarCuencas();
  filtrarMapaPorRegion(true);
  if (lista.length && !(E.gid && E.porId[E.gid] && lista.includes(E.porId[E.gid]))) seleccionar(lista[0].gauge_id, {sinMover: true});
}

async function init() {
  pestanas();
  segmentado("seg-color", "color", v => { E.colorMapa = v; actualizarMapa(); leyendaMapa(); });
  segmentado("seg-base", "base", cambiarBase);
  segmentado("seg-unidad", "u", v => { E.unidad = v; if (E.serie) { pintarResultado(); dibujarSerie(); } });
  segmentado("seg-como", "como", v => { E.comoGlobal = v; renderModelos(); });
  segmentado("seg-diag", "como", v => { E.comoDiag = v; renderDiagnostico(); });
  $("c-relieve").addEventListener("change", relieve);
  $("c-exag").addEventListener("input", () => { $("c-exag-v").textContent = fmt(+$("c-exag").value, 1) + "×"; relieve(); });
  evaluacionTexto();
  initMapa();
  try { E.salud = await api("/salud"); } catch (e) { banner(`<b>No se pudo contactar la API.</b> ${e.message}`); return vacio(); }
  E.metas = await api("/metas").catch(() => ({}));
  if (!E.salud.datos_disponibles) {
    banner("<b>Sin datos todavía.</b> La API está activa pero no tiene cuencas ni estimaciones cargadas. Genere <code>datos_app/</code> con <code>python app/scripts/exportar_datos_app.py</code>. Mientras tanto se muestra la estructura de la aplicación con marcadores <b>x,xx</b>.");
    return vacio();
  }
  E.cuencas = await api("/cuencas"); E.porId = Object.fromEntries(E.cuencas.map(c => [c.gauge_id, c]));
  E.modelos = Object.keys(ETIQUETA).filter(m => E.salud.modelos.includes(m)).concat(E.salud.modelos.filter(m => !(m in ETIQUETA)));
  E.modelo = E.modelos.includes("Gradient boosting") ? "Gradient boosting" : E.modelos[E.modelos.length - 1];
  $("f-modelo").innerHTML = E.modelos.map(m => `<option value="${m}" ${m === E.modelo ? "selected" : ""}>${et(m)}</option>`).join("");
  $("lista-codigos").innerHTML = E.cuencas.map(c => `<option value="${c.gauge_id}">${c.region} · ${miles(c.area_km2)} km²</option>`).join("");
  poblarRegiones(); poblarCuencas();
  $("f-region").addEventListener("change", () => cambiarRegion($("f-region").value));
  $("f-cuenca").addEventListener("change", () => seleccionar($("f-cuenca").value, {sinMover: false}));
  $("f-modelo").addEventListener("change", async () => { E.modelo = $("f-modelo").value; await actualizarMapa(); cargarCuenca(); });
  $("f-noaforada").addEventListener("change", async () => { E.como = $("f-noaforada").checked ? "no_vista" : "vista"; evaluacionTexto(); await actualizarMapa(); cargarCuenca(); });
  $("d-fecha").addEventListener("change", () => { const v = $("d-fecha").value; if (E.serie && E.serie.fecha.includes(v)) { E.dia = v; pintarResultado(); pintarComo(); marcarDia(); } });
  const porCodigo = () => { const v = $("f-codigo").value.trim(); if (E.porId[v]) seleccionar(v); else if (v) $("r-sub").textContent = `No existe la cuenca ${v}. Escriba uno de los 248 códigos de la lista.`; };
  $("f-codigo").addEventListener("change", porCodigo); $("f-codigo").addEventListener("keydown", e => { if (e.key === "Enter") porCodigo(); });
  $("b-csv").addEventListener("click", () => {
    if (!E.gid) return;
    const a = document.createElement("a");      // la API responde con Content-Disposition: attachment, así que el navegador descarga el CSV
    a.href = `${API_BASE}/cuencas/${E.gid}/serie?modelo=${encodeURIComponent(E.modelo)}&como=${E.como}&formato=csv`; a.download = ""; document.body.appendChild(a); a.click(); a.remove();
  });
  E.geo = await api("/geojson").catch(() => null);
  await actualizarMapa(true);
  // cuenca inicial: la de NSE más cercano a la mediana (ni la mejor ni la peor)
  const mets = await metricas(E.modelo, E.como), nses = E.cuencas.map(c => [c.gauge_id, mets[c.gauge_id]?.NSE]).filter(x => x[1] != null);
  const m = med(nses.map(x => x[1]));
  seleccionar(nses.length ? nses.reduce((a, b) => Math.abs(b[1] - m) < Math.abs(a[1] - m) ? b : a)[0] : E.cuencas[0].gauge_id);
  const dest = location.hash.replace("#", "");
  if (["modelos", "metodo"].includes(dest)) document.querySelector(`.tab[data-vista="${dest}"]`).click();
}

function vacio() {
  ["f-region", "f-cuenca", "f-codigo", "f-modelo", "f-noaforada", "d-fecha", "b-csv"].forEach(i => $(i).disabled = true);
  $("f-region").innerHTML = "<option>Sin datos</option>"; $("f-cuenca").innerHTML = "<option>Sin datos</option>"; $("f-modelo").innerHTML = "<option>Sin datos</option>";
  $("mapa-vacio").hidden = false; leyendaMapa();
  $("r-conf").textContent = "sin datos";
  $("calidad").innerHTML = ["Región", "Área", "Días con caudal válido", "Cobertura del registro", "Umbral de creciente (p95)"].map(t => filaDato(t, "x,xx")).join("");
  $("aviso").className = "alert alert-secondary mb-0 small"; $("aviso").innerHTML = "<b>Aviso de confianza</b><br>Aparecerá cuando haya una cuenca seleccionada.";
  ["graf-serie", "graf-disp", "graf-volumen", "graf-ecdf", "graf-caja", "graf-par", "graf-region", "graf-kge", "graf-extremos", "graf-lluvia", "graf-conf", "graf-area", "graf-cobertura"].forEach(i => textoGraf(i, "Sin datos"));
  $("v-texto").textContent = "Sin datos."; $("c-texto").textContent = "Sin datos.";
  $("m-efic").innerHTML = $("m-error").innerHTML = $("m-comparar").innerHTML = '<p class="small text-secondary">Aparecerá cuando haya datos.</p>';
  $("tabla-modelos").innerHTML = '<p class="small text-secondary">La tabla aparecerá cuando haya modelos con resultados.</p>';
  $("kpis-globales").innerHTML = ["Cuencas evaluadas", "NSE mediano", "KGE mediano", "Cuencas con NSE ≥ meta", "Error de volumen mensual"].map(t => kpiHtml({et: t, v: "x,xx", pie: "sin datos"})).join("");
  renderMetas();
}
const filaDato = (t, v) => `<div class="d-flex justify-content-between border-bottom py-2"><span class="text-secondary">${t}</span><span class="fw-semibold">${v}</span></div>`;

/* ------------------------------------------------------------------ elegir una cuenca */
async function seleccionar(gid, opc = {}) {
  if (!gid || !E.porId[gid]) return;
  const c = E.porId[gid];
  if (E.region !== "Todas" && c.region !== E.region) { E.region = "Todas"; $("f-region").value = "Todas"; poblarCuencas(); filtrarMapaPorRegion(false); }
  E.gid = gid; $("f-codigo").value = gid; $("f-cuenca").value = gid;
  if (E.mapaListo) {
    E.mapa.setFilter("c-sel", ["==", ["get", "gauge_id"], gid]); E.mapa.setFilter("p-sel", ["==", ["get", "gauge_id"], gid]);
    if (c.lon != null && !opc.sinMover) E.mapa.flyTo({center: [c.lon, c.lat], zoom: Math.max(E.mapa.getZoom(), 6.4), duration: 900});
  }
  cargarCuenca();
}

async function cargarCuenca() {
  const gid = E.gid, modelo = E.modelo, como = E.como; if (!gid) return;
  try {
    const [serie, alertas, vol, mets] = await Promise.all([
      api(`/cuencas/${gid}/serie`, {modelo, como}), api(`/cuencas/${gid}/alertas`, {modelo, como}),
      api(`/cuencas/${gid}/volumen-mensual`, {modelo, como}), api(`/cuencas/${gid}/metricas`)]);
    if (gid !== E.gid || modelo !== E.modelo || como !== E.como) return;      // el usuario ya cambió de selección
    E.serie = serie; E.alertas = alertas; E.vol = vol; E.mets = mets;
    const f = serie.fecha;
    if (E.diaGid !== gid || !f.includes(E.dia)) E.dia = f[f.length - 1];
    E.diaGid = gid;
    const inp = $("d-fecha"); inp.min = f[0]; inp.max = f[f.length - 1]; inp.value = E.dia;
    pintarResultado(); pintarComo(); dibujarSerie(); dibujarDispersion(); dibujarVolumen(); pintarCrecientes(); pintarMetricas(); pintarCalidad();
    banner("");
  } catch (e) { banner(`<b>No se pudo cargar la cuenca.</b> ${e.message}`); }
}

/* ------------------------------------------------------------------ resultado de la cuenca */
const metrica = (modelo, como) => E.mets.find(r => r.modelo === modelo && r.evaluacion === como);
function confianza(nse) {
  if (nse == null) return {clase: "nd", chip: "sin medida", color: "nd", txt: "No hay una métrica de esta cuenca para medir qué tan confiable es."};
  if (nse >= .7) return {clase: "alta", chip: "Confianza alta", color: "verde", txt: "El modelo reproduce bien el caudal de esta cuenca."};
  if (nse >= .5) return {clase: "media", chip: "Confianza media", color: "ambar", txt: "Sigue la forma del caudal, pero con errores moderados: úselo con margen."};
  if (nse >= 0) return {clase: "baja", chip: "Confianza baja", color: "naranja", txt: "Sirve para ver la tendencia, no el valor exacto de cada día."};
  return {clase: "muybaja", chip: "Confianza muy baja", color: "rojo", txt: "En esta cuenca el modelo falla más que usar el caudal medio histórico: no lo use para decidir."};
}
function nivel(q, c) {
  if (q == null || c.umbral_p95 == null) return {txt: "—", color: "nd"};
  if (q > c.umbral_p95) return {txt: "Creciente", color: "rojo"};
  if (q > c.umbral_p75) return {txt: "Caudal alto", color: "ambar"};
  if (q >= c.umbral_p25) return {txt: "Caudal normal", color: "verde"};
  return {txt: "Caudal bajo", color: "azul"};
}
function pintarResultado() {
  const S = E.serie, c = E.porId[E.gid], i = S.fecha.indexOf(E.dia), aQ = c.area_km2 / 86.4;
  const enM3 = E.unidad === "m3s", f = enM3 ? aQ : 1, u = enM3 ? "m³/s" : "mm/día";
  const qe = i >= 0 ? S.q_est[i] : null, qo = i >= 0 ? S.q_obs[i] : null;
  $("r-codigo").textContent = E.gid; $("r-sub").textContent = `${c.region} · ${miles(c.area_km2)} km²`; $("r-fecha").textContent = fechaLarga(E.dia);
  $("r-q").textContent = qe == null ? "—" : fmtQ(qe * f); $("r-q").classList.toggle("text-secondary", qe == null); $("r-q").classList.toggle("text-primary", qe != null); $("r-u").textContent = u;
  $("r-mm").textContent = qe == null ? "El modelo no tiene estimación para este día." : (enM3 ? `${fmt(qe)} mm/día: caudal repartido sobre el área de la cuenca` : `${fmtQ(qe * aQ)} m³/s`);
  $("r-obs-et").textContent = E.como === "no_vista" ? "Medido (el modelo no lo usó)" : "Medido por la estación";
  $("r-obs").textContent = qo == null ? "sin dato" : `${fmtQ(qo * f)} ${u}`;
  if (qe != null && qo != null && qo > 0) { const d = qe - qo, s = d >= 0 ? "+" : "−"; $("r-dif").textContent = `${s}${fmtQ(Math.abs(d) * f)} (${s}${fmt(Math.abs(100 * d / qo), 0)} %)`; } else $("r-dif").textContent = "—";
  const nv = nivel(qe, c); insignia($("r-nivel"), nv.color, nv.txt);
  $("r-alerta").hidden = !(qe != null && c.umbral_p95 != null && qe > c.umbral_p95);
  const m = metrica(E.modelo, E.como), b = metrica(BASE, E.como), cf = confianza(m?.NSE);
  $("resultado").className = "card shadow-sm h-100 resultado " + cf.clase;
  insignia($("r-conf"), cf.color, cf.chip);
  const extra = [];
  if (m?.NSE != null) extra.push(`NSE ${fmt(m.NSE)} en esta cuenca (${E.como === "no_vista" ? "estimada sin usar su estación" : "la cuenca estuvo en el entrenamiento"}).`);
  if (m?.NSE != null && b?.NSE != null && E.modelo !== BASE) extra.push(`Frente a la regresión lineal: ${m.NSE - b.NSE >= 0 ? "+" : "−"}${fmt(Math.abs(m.NSE - b.NSE))}.`);
  if (c.aviso) extra.push(c.aviso);
  $("r-confbloque").className = "alert mb-0 small " + AVISO[cf.clase];
  $("r-confbloque").innerHTML = `<b>Qué tan confiable es: ${cf.chip.replace("Confianza ", "").toLowerCase()}</b><br>${cf.txt}${extra.map(t => `<br><span class="opacity-75">${t}</span>`).join("")}`;
}

/* explicación del cálculo con los números reales del día elegido */
function pintarComo() {
  const S = E.serie, c = E.porId[E.gid], i = S.fecha.indexOf(E.dia), qe = i >= 0 ? S.q_est[i] : null;
  const p = S.lluvia && i >= 0 ? S.lluvia[i] : null;
  let p30 = null;
  if (S.lluvia && i >= 0) { p30 = 0; for (let k = Math.max(0, i - 30); k < i; k++) p30 += S.lluvia[k] || 0; }
  $("e-p").textContent = fmt(p, 1); $("e-p30").textContent = fmt(p30, 0); $("e-a").textContent = miles(c.area_km2); $("e-a2").textContent = miles(c.area_km2); $("e-r").textContent = c.region;
  $("e-mod").textContent = et(E.modelo); $("e-mod-d").textContent = (DESCR_MOD[E.modelo] || "") + ". Aprendió de las demás cuencas la relación entre lluvia, características y caudal.";
  $("e-q").textContent = fmt(qe); $("e-qm").textContent = qe == null ? "x,xx" : fmtQ(qe * c.area_km2 / 86.4);
}
function dibujarDispersion() {
  const S = E.serie, pts = [];
  S.fecha.forEach((d, i) => { if (S.q_obs[i] != null && S.q_est[i] != null) pts.push([S.q_obs[i], S.q_est[i], d]); });
  if (!pts.length) return textoGraf("graf-disp", "Sin datos");
  const mx = Math.ceil(Math.max(...pts.map(p => Math.max(p[0], p[1]))));
  grafica("graf-disp").setOption({animation: false, textStyle: {fontFamily: FUENTE}, grid: {left: 58, right: 20, top: 14, bottom: 46},
    tooltip: {formatter: p => `${p.data[2]}<br>medido ${fmt(p.data[0])} · estimado ${fmt(p.data[1])} mm/día`},
    xAxis: {type: "value", min: 0, max: mx, name: "Medido (mm/día)", nameLocation: "middle", nameGap: 28, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    yAxis: {type: "value", min: 0, max: mx, name: "Estimado (mm/día)", nameLocation: "middle", nameGap: 40, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    series: [{type: "scatter", data: pts, symbolSize: 4, itemStyle: {color: "#1f5fa8", opacity: .35}, large: true,
      markLine: {silent: true, symbol: "none", lineStyle: {color: "#555", type: "dashed"}, data: [[{coord: [0, 0]}, {coord: [mx, mx]}]], label: {show: false}}}]}, true);
}

/* ------------------------------------------------------------------ gráficas */
function grafica(id) {
  if (!E.graf[id]) { E.graf[id] = echarts.init($(id), null, {renderer: "canvas"}); window.addEventListener("resize", () => E.graf[id] && E.graf[id].resize()); }
  return E.graf[id];
}
function textoGraf(id, texto) {
  grafica(id).setOption({title: {text: texto, left: "center", top: "middle", textStyle: {color: "#8a949e", fontWeight: 400, fontSize: 14}}, xAxis: {show: false}, yAxis: {show: false}, series: [], grid: {}, dataZoom: []}, true);
}
const etiquetaX = v => { const d = new Date(v); return d.getUTCMonth() === 0 ? String(d.getUTCFullYear()) : d.toLocaleDateString("es-CO", {month: "short", timeZone: "UTC"}); };
const factor = () => E.unidad === "m3s" ? E.porId[E.gid].area_km2 / 86.4 : 1;
const unidadTxt = () => E.unidad === "m3s" ? "m³/s" : "mm/día";
const FUENTE = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif";

function lineaDia(u, f) {
  return (u != null ? [{yAxis: u * f, lineStyle: {type: "dotted", color: "#555", width: 1.2}, label: {formatter: "umbral de creciente", position: "insideEndTop", color: "#555", fontSize: 11}}] : [])
    .concat([{xAxis: E.dia, lineStyle: {color: "#212529", width: 1.8, type: "solid"}, label: {show: false}}]);
}
function dibujarSerie() {
  const S = E.serie; if (!S) return textoGraf("graf-serie", "Sin datos");
  const f = factor(), c = E.porId[E.gid], u = c.umbral_p95;
  const par = (fe, v) => {                              // los días sin dato no están en la serie: se inserta un hueco para que la línea no una tramos separados
    const out = [];
    fe.forEach((d, i) => {
      if (i && (Date.parse(d) - Date.parse(fe[i - 1])) > 864e5 * 1.5) out.push([new Date(Date.parse(fe[i - 1]) + 864e5).toISOString().slice(0, 10), null]);
      out.push([d, v[i] == null ? null : v[i] * f]);
    });
    return out;
  };
  const lluvia = S.lluvia ? S.fecha.map((d, i) => [d, S.lluvia[i]]) : null;
  const idx = Object.fromEntries(S.fecha.map((d, i) => [d, i]));
  const alertas = (E.alertas?.dias_alerta || []).filter(d => idx[d] != null && S.q_est[idx[d]] != null).map(d => [d, S.q_est[idx[d]] * f]);
  $("ley-modelo").textContent = `Estimado · ${et(E.modelo)}`;
  document.querySelector(".l.lluvia").parentElement.style.display = lluvia ? "" : "none";
  const g = grafica("graf-serie"), arriba = !!lluvia, ult = S.fecha[S.fecha.length - 1], ini = new Date(new Date(ult) - 730 * 864e5).toISOString().slice(0, 10);
  const ix = arriba ? 1 : 0, ejesX = arriba ? [0, 1] : [0];
  g.setOption({
    animation: false, textStyle: {fontFamily: FUENTE},
    grid: arriba ? [{left: 58, right: 18, top: 6, height: 54}, {left: 58, right: 18, top: 92, bottom: 74}] : [{left: 58, right: 18, top: 10, bottom: 74}],
    axisPointer: {link: [{xAxisIndex: "all"}]},
    tooltip: {trigger: "axis", confine: true, valueFormatter: v => v == null ? "—" : fmt(v, 2), backgroundColor: "rgba(255,255,255,.97)", borderColor: "#dee2e6", textStyle: {color: "#212529", fontSize: 12}},
    xAxis: ejesX.map(i => ({type: "time", gridIndex: i, show: i === ix, axisLine: {lineStyle: {color: "#ced4da"}}, axisLabel: {color: "#6c757d", formatter: etiquetaX}, splitLine: {show: false}})),
    yAxis: (arriba ? [{gridIndex: 0, inverse: true, splitNumber: 2, axisLabel: {color: "#6c757d", fontSize: 10}, splitLine: {show: false}}] : [])
      .concat([{gridIndex: ix, name: `Caudal (${unidadTxt()})`, nameLocation: "middle", nameGap: 40, nameTextStyle: {color: "#6c757d"}, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}}]),
    dataZoom: [{type: "inside", xAxisIndex: ejesX, startValue: ini, endValue: ult}, {type: "slider", xAxisIndex: ejesX, bottom: 8, height: 34, startValue: ini, endValue: ult, borderColor: "#dee2e6", fillerColor: "rgba(31,95,168,.14)"}],
    series: [].concat(arriba ? [{name: "Lluvia", type: "bar", xAxisIndex: 0, yAxisIndex: 0, data: lluvia, itemStyle: {color: "#8db7ea"}, barMaxWidth: 3, large: true}] : [],
      [{name: "Medido", type: "line", xAxisIndex: ix, yAxisIndex: ix, data: par(S.fecha, S.q_obs), showSymbol: false, lineStyle: {width: 1.4, color: "#111"}, z: 4, markLine: {silent: true, symbol: "none", animation: false, data: lineaDia(u, f)}},
       {name: et(E.modelo), type: "line", xAxisIndex: ix, yAxisIndex: ix, data: par(S.fecha, S.q_est), showSymbol: false, lineStyle: {width: 1.6, color: "#1f5fa8", type: "dashed"}, z: 3},
       {name: "Alerta", type: "scatter", xAxisIndex: ix, yAxisIndex: ix, data: alertas, symbolSize: 6, itemStyle: {color: "#e0302b"}, z: 5, tooltip: {show: false}}])
  }, true);
  g.getZr().off("click"); g.getZr().on("click", ev => {
    const p = g.convertFromPixel({xAxisIndex: ix}, [ev.offsetX, ev.offsetY]);
    if (p && Number.isFinite(p[0])) { const d = new Date(p[0]).toISOString().slice(0, 10); if (idx[d] != null) { E.dia = d; $("d-fecha").value = d; pintarResultado(); pintarComo(); marcarDia(); } }
  });
}
function marcarDia() {
  const g = E.graf["graf-serie"]; if (!g || !E.serie) return;
  g.setOption({series: [{name: "Medido", markLine: {silent: true, symbol: "none", animation: false, data: lineaDia(E.porId[E.gid].umbral_p95, factor())}}]});
}

function dibujarVolumen() {
  const V = E.vol, ev = V?.EVM, meses = V?.meses || [];
  $("k-evm").textContent = ev == null ? "x,xx" : fmt(100 * ev, 0) + " %"; $("k-evm").classList.toggle("text-danger", ev != null && ev > (E.metas.KPI1_EVM_max ?? .15));
  $("k-evm-s").textContent = ev == null ? "KPI 1 · sin meses completos" : `KPI 1 · meta ≤ 15 % · ${ev <= (E.metas.KPI1_EVM_max ?? .15) ? "cumple" : "no cumple"}`;
  if (ev == null) { insignia($("v-chip"), "nd", "sin meses completos"); $("v-texto").textContent = "Esta cuenca no tiene meses con suficientes días para calcular el volumen mensual."; return textoGraf("graf-volumen", "Sin datos"); }
  const ok = ev <= (E.metas.KPI1_EVM_max ?? .15);
  insignia($("v-chip"), ok ? "verde" : "rojo", ok ? "Cumple la meta" : "No cumple la meta");
  $("v-texto").innerHTML = `El volumen mensual estimado se aleja un <b>${fmt(100 * ev, 0)} %</b> del medido (la meta es 15 % o menos). Si el modelo acertara, las barras azules y las grises serían iguales.`;
  grafica("graf-volumen").setOption({animation: false, textStyle: {fontFamily: FUENTE}, grid: {left: 54, right: 14, top: 34, bottom: 56},
    legend: {top: 0, icon: "roundRect", textStyle: {color: "#6c757d", fontSize: 12}}, tooltip: {trigger: "axis", valueFormatter: v => fmt(v, 2) + " millones de m³"},
    xAxis: {type: "category", data: meses.map(m => m.mes), axisLabel: {formatter: mesCorto, color: "#6c757d", interval: Math.max(0, Math.round(meses.length / 14) - 1)}, axisLine: {lineStyle: {color: "#ced4da"}}},
    yAxis: {type: "value", name: "millones de m³", nameTextStyle: {color: "#6c757d", align: "left"}, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    dataZoom: [{type: "inside"}, {type: "slider", height: 18, bottom: 6, borderColor: "#dee2e6", fillerColor: "rgba(31,95,168,.14)"}],
    series: [{name: "Medido", type: "bar", data: meses.map(m => m.V_obs / 1e6), itemStyle: {color: "#9aa5b1"}}, {name: "Estimado", type: "bar", data: meses.map(m => m.V_est / 1e6), itemStyle: {color: "#1f5fa8"}}]}, true);
}

function medida(nom, sub, val, {meta, barra, cumple, pie} = {}) {
  return `<div class="py-2 border-bottom"><div class="d-flex justify-content-between align-items-baseline gap-2"><span class="fw-semibold">${nom} <small class="fw-normal text-secondary">${sub}</small></span><span class="fs-3 fw-bold">${val}</span></div>`
    + `<div class="small text-secondary d-flex gap-2 align-items-center flex-wrap">${pie || ""}${sello(cumple)}</div>${barra == null ? "" : barraHtml(barra, meta)}</div>`;
}
function pintarCrecientes() {
  const R = E.alertas?.resumen, c = E.porId[E.gid];
  $("k-rec").textContent = !R || R.recall == null ? "x,xx" : fmt(R.recall); $("k-rec-s").textContent = !R ? "KPI 2 · sin umbral" : `KPI 2 · recall; precisión ${fmt(R.precision)} · meta 0,70 / 0,50`;
  if (!R) { insignia($("c-chip"), "nd", "sin umbral"); $("c-cifras").innerHTML = ""; $("c-texto").textContent = "No hay umbral de creciente para esta cuenca."; $("c-barras").innerHTML = ""; return; }
  const n = R.verdaderos_positivos + R.no_detectadas, ok = R.recall != null && R.precision != null && R.recall >= (E.metas.KPI2_recall ?? .7) && R.precision >= (E.metas.KPI2_precision ?? .5);
  insignia($("c-chip"), ok ? "verde" : "rojo", ok ? "Cumple la meta" : "No cumple la meta");
  const caja = (num, txt, mala) => `<div class="col"><div class="bg-body-tertiary rounded p-2 h-100"><div class="fs-3 fw-bold ${mala ? "text-danger" : ""}">${num}</div><div class="small text-secondary">${txt}</div></div></div>`;
  $("c-cifras").innerHTML = `<div class="row row-cols-3 g-2 mb-2">${caja(miles(n), "crecientes medidas")}${caja(miles(R.verdaderos_positivos), "detectadas por el modelo")}${caja(miles(R.falsas_alarmas), "falsas alarmas", R.falsas_alarmas > 0)}</div>`;
  $("c-texto").innerHTML = n === 0 ? "En el periodo evaluado no hubo crecientes medidas en esta cuenca."
    : `El modelo detectó <b>${miles(R.verdaderos_positivos)} de ${miles(n)}</b> crecientes (${pct(R.recall)}). Cuando avisó, acertó el <b>${pct(R.precision)}</b> de las veces. El umbral es ${fmtQ(c.umbral_p95 * c.area_km2 / 86.4)} m³/s (${fmt(c.umbral_p95)} mm/día).`;
  $("c-barras").innerHTML = medida("Crecientes detectadas", "recall", fmt(R.recall), {meta: E.metas.KPI2_recall ?? .7, barra: R.recall, cumple: R.recall == null ? null : R.recall >= (E.metas.KPI2_recall ?? .7), pie: "meta ≥ 0,70"})
    + medida("Avisos que acertaron", "precisión", fmt(R.precision), {meta: E.metas.KPI2_precision ?? .5, barra: R.precision, cumple: R.precision == null ? null : R.precision >= (E.metas.KPI2_precision ?? .5), pie: "meta ≥ 0,50"});
}

function pintarMetricas() {
  const m = metrica(E.modelo, E.como), c = E.porId[E.gid], aQ = c.area_km2 / 86.4;
  const metaN = E.como === "vista" ? (E.metas.P1_NSE ?? .7) : (E.metas.P2_NSE ?? .5), metaK = E.metas.P1_KGE ?? .7;
  $("k-nse").textContent = m ? `${fmt(m.NSE)} · ${fmt(m.KGE)}` : "x,xx"; $("k-nse").classList.toggle("text-danger", !!m && m.NSE < 0);
  $("k-nse-s").textContent = `${et(E.modelo)} · meta NSE ≥ ${fmt(metaN)}`;
  $("k-rmse").textContent = m ? `${fmt(m.RMSE)} · ${fmt(m.MAE)}` : "x,xx"; $("k-rmse-s").textContent = `${et(E.modelo)} · mm/día`;
  $("m-efic").innerHTML = m ? medida("NSE", "1 es perfecto; 0 o menos, peor que el promedio", fmt(m.NSE), {meta: metaN, barra: m.NSE, cumple: m.NSE >= metaN, pie: `meta ≥ ${fmt(metaN)}`})
    + medida("KGE", "reúne correlación, variabilidad y sesgo", fmt(m.KGE), {meta: E.como === "vista" ? metaK : null, barra: m.KGE, cumple: E.como === "vista" ? m.KGE >= metaK : null, pie: E.como === "vista" ? "meta ≥ 0,70" : "sin meta para cuencas sin estación"}) : '<p class="small text-secondary">Sin métricas.</p>';
  $("m-error").innerHTML = m ? medida("RMSE", "castiga más los errores grandes", fmt(m.RMSE), {pie: `mm/día · ${fmtQ(m.RMSE * aQ)} m³/s`})
    + medida("MAE", "error típico de un día", fmt(m.MAE), {pie: `mm/día · ${fmtQ(m.MAE * aQ)} m³/s`}) : '<p class="small text-secondary">Sin métricas.</p>';
  const filas = E.modelos.map(x => ({x, m: metrica(x, E.como)})).filter(r => r.m);
  const mejor = {NSE: Math.max(...filas.map(r => r.m.NSE)), KGE: Math.max(...filas.map(r => r.m.KGE)), RMSE: Math.min(...filas.map(r => r.m.RMSE)), MAE: Math.min(...filas.map(r => r.m.MAE))};
  $("m-comparar").innerHTML = `<table class="table table-sm table-hover align-middle mb-0"><thead><tr><th>Modelo</th><th class="text-end">NSE</th><th class="text-end">KGE</th><th class="text-end">RMSE</th><th class="text-end">MAE</th></tr></thead><tbody>` + filas.map(({x, m: r}) =>
    `<tr class="clic ${x === E.modelo ? "table-primary" : ""}" data-m="${x}"><td><b>${et(x)}</b></td>` + ["NSE", "KGE", "RMSE", "MAE"].map(k => `<td class="text-end ${r[k] === mejor[k] ? "mejor" : ""}">${fmt(r[k])}</td>`).join("") + "</tr>").join("") + "</tbody></table>";
  $("m-comparar").querySelectorAll("tr.clic").forEach(tr => tr.addEventListener("click", async () => { E.modelo = tr.dataset.m; $("f-modelo").value = E.modelo; await actualizarMapa(); cargarCuenca(); }));
}

function pintarCalidad() {
  const c = E.porId[E.gid];
  $("calidad").innerHTML = filaDato("Región", c.region) + filaDato("Área de la cuenca", `${miles(c.area_km2)} km²`) + filaDato("Días con caudal válido", miles(c.dias_validos))
    + (c.cobertura != null ? filaDato("Cobertura del registro", pct(c.cobertura, 1)) : "") + filaDato("Umbral de creciente (percentil 95)", c.umbral_p95 == null ? "x,xx" : `${fmt(c.umbral_p95)} mm/día`);
  const k = c.aviso && c.calidad === "alta" ? "media" : (c.calidad || "media");
  const texto = c.aviso || ({alta: `Registro con buena cobertura: ${miles(c.dias_validos)} días con caudal válido.`, media: "Cobertura intermedia: las métricas pueden variar según qué días falten.", baja: "Registro con poca información: tome la estimación con cautela."})[k];
  const sellos = ({alta: "Confianza alta", media: "Confianza media", baja: "Confianza baja"})[k];
  $("aviso").className = "alert mb-0 small " + ({alta: "alert-success", media: "alert-warning", baja: "alert-danger"})[k];
  $("aviso").innerHTML = `<b>Aviso de confianza del registro · ${sellos}</b><br>${texto}`;
}

/* ------------------------------------------------------------------ mapa */
const ESTILOS = {
  satelite: {t: ["https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"], a: "Imágenes © Esri, Maxar, Earthstar Geographics", z: 18},
  topo: {t: ["https://a.tile.opentopomap.org/{z}/{x}/{y}.png"], a: "© OpenTopoMap (CC-BY-SA), © OpenStreetMap", z: 17},
  claro: {t: ["https://basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png"], a: "© OpenStreetMap, © CARTO", z: 19}};
function colorExpr() {
  if (E.colorMapa === "region") return ["match", ["get", "region"], ...ORDEN.flatMap(r => [r, COLOR[r]]), "#8b9099"];
  return ["case", ["has", "nse"], ["interpolate", ["linear"], ["get", "nse"], -0.5, "#b42318", 0.2, "#f0c24b", 0.7, "#12805c"], "#9aa0a8"];
}
function initMapa() {
  if (typeof maplibregl === "undefined") { $("mapa-vacio").hidden = false; $("mapa-vacio").textContent = "No se pudo cargar el mapa (sin conexión a internet)."; return; }
  const style = {version: 8, sources: {dem: {type: "raster-dem", tiles: ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"], encoding: "terrarium", tileSize: 256, maxzoom: 14}}, layers: []};
  for (const [k, s] of Object.entries(ESTILOS)) {
    style.sources[k] = {type: "raster", tiles: s.t, tileSize: 256, maxzoom: s.z, attribution: s.a};
    style.layers.push({id: "base-" + k, type: "raster", source: k, layout: {visibility: k === "satelite" ? "visible" : "none"}});
  }
  const m = E.mapa = new maplibregl.Map({container: "mapa", style, center: [-74.2, 5.3], zoom: 4.9, pitch: 38, bearing: 0, maxPitch: 75, attributionControl: {compact: true}});
  window.__mapa = m;
  m.addControl(new maplibregl.NavigationControl({visualizePitch: true}), "top-right");
  const alCargar = () => {
    m.addSource("cuencas", {type: "geojson", data: {type: "FeatureCollection", features: []}});
    m.addSource("puntos", {type: "geojson", data: {type: "FeatureCollection", features: []}});
    m.addLayer({id: "c-fill", type: "fill", source: "cuencas", paint: {"fill-color": colorExpr(), "fill-opacity": 0.45}});
    m.addLayer({id: "c-line", type: "line", source: "cuencas", paint: {"line-color": "#fff", "line-width": 0.9, "line-opacity": 0.9}});
    m.addLayer({id: "c-sel", type: "line", source: "cuencas", filter: ["==", ["get", "gauge_id"], ""], paint: {"line-color": "#ffe14d", "line-width": 3.5}});
    m.addLayer({id: "puntos", type: "circle", source: "puntos", paint: {"circle-radius": ["interpolate", ["linear"], ["zoom"], 4, 5, 9, 8], "circle-color": colorExpr(), "circle-stroke-color": "#fff", "circle-stroke-width": 1.6}});
    m.addLayer({id: "p-sel", type: "circle", source: "puntos", filter: ["==", ["get", "gauge_id"], ""], paint: {"circle-radius": 12, "circle-color": "rgba(0,0,0,0)", "circle-stroke-color": "#ffe14d", "circle-stroke-width": 3.5}});
    E.mapaListo = true; relieve();
    // un solo manejador de clic: elige la cuenca bajo el cursor (el punto de la estación tiene prioridad sobre el polígono)
    m.on("click", e => {
      const fs = m.queryRenderedFeatures(e.point, {layers: ["puntos", "c-fill"]});
      if (fs.length) seleccionar(fs[0].properties.gauge_id);
    });
    for (const capa of ["puntos", "c-fill"]) {
      m.on("mouseenter", capa, () => m.getCanvas().style.cursor = "pointer"); m.on("mouseleave", capa, () => m.getCanvas().style.cursor = "");
    }
    const pop = new maplibregl.Popup({closeButton: false, closeOnClick: false, offset: 12});
    m.on("mousemove", "puntos", e => { const p = e.features[0].properties; pop.setLngLat(e.lngLat).setHTML(`<b>${p.gauge_id}</b><br>${p.region}${p.nse != null && p.nse !== "" ? `<br>NSE ${fmt(+p.nse)}` : ""}`).addTo(m); });
    m.on("mouseleave", "puntos", () => pop.remove());
    if (E.cuencas.length) { actualizarMapa(true); filtrarMapaPorRegion(false); }
    if (E.gid) { m.setFilter("c-sel", ["==", ["get", "gauge_id"], E.gid]); m.setFilter("p-sel", ["==", ["get", "gauge_id"], E.gid]); }
  };
  if (m.isStyleLoaded()) alCargar(); else m.once("style.load", alCargar);
  leyendaMapa();
}
function cambiarBase(k) {
  if (!E.mapaListo) return;
  for (const s of Object.keys(ESTILOS)) E.mapa.setLayoutProperty("base-" + s, "visibility", s === k ? "visible" : "none");
}
function relieve() {
  if (!E.mapaListo) return;
  const on = $("c-relieve").checked;
  E.mapa.setTerrain(on ? {source: "dem", exaggeration: +$("c-exag").value} : null);
  if (!on && E.mapa.getPitch() > 0) E.mapa.easeTo({pitch: 0, duration: 500});
}
async function actualizarMapa(ajustar) {
  if (!E.mapaListo || !E.cuencas.length) return;
  const mets = await metricas(E.modelo, E.como).catch(() => ({}));
  const props = c => ({gauge_id: c.gauge_id, region: c.region, ...(mets[c.gauge_id]?.NSE != null ? {nse: mets[c.gauge_id].NSE} : {})});
  const pts = {type: "FeatureCollection", features: E.cuencas.filter(c => c.lon != null).map(c => ({type: "Feature", properties: props(c), geometry: {type: "Point", coordinates: [c.lon, c.lat]}}))};
  E.mapa.getSource("puntos").setData(pts);
  if (E.geo) E.mapa.getSource("cuencas").setData({type: "FeatureCollection", features: E.geo.features.map(f => ({...f, properties: props(E.porId[f.properties.gauge_id] || f.properties)}))});
  for (const c of ["c-fill", "puntos"]) E.mapa.setPaintProperty(c, c === "puntos" ? "circle-color" : "fill-color", colorExpr());
  $("mapa-vacio").hidden = true; leyendaMapa();
  if (ajustar && pts.features.length && E.region === "Todas") { const b = new maplibregl.LngLatBounds(); pts.features.forEach(f => b.extend(f.geometry.coordinates)); E.mapa.fitBounds(b, {padding: 50, duration: 0, pitch: 38}); }
}
function leyendaMapa() {
  $("leyenda").innerHTML = (E.colorMapa === "region"
    ? ORDEN.map(r => `<span><i style="background:${COLOR[r]}"></i>${r}</span>`).join("")
    : `<span>NSE −0,5</span><span class="escala"></span><span>0,7</span><span>· ${E.modelo ? et(E.modelo) : "modelo"}, ${E.como === "no_vista" ? "cuenca no vista" : "cuenca vista"}</span>`)
    + `<span class="der">Clic en una cuenca para verla</span>`;
}

/* ------------------------------------------------------------------ comparar modelos */
function kpiHtml({et: etq, ayuda, v, meta, cumple, barra, pie}) {
  return `<div class="col"><div class="card h-100 shadow-sm"><div class="card-body"><div class="small text-secondary">${etq}${ayuda ? ` <span title="${ayuda}" style="cursor:help">ⓘ</span>` : ""}</div>`
    + `<div class="fs-2 fw-bold ${v === "x,xx" ? "text-secondary" : ""}">${v}</div><div class="small text-secondary d-flex gap-2 flex-wrap align-items-center">${pie || ""}${sello(cumple)}</div>${barra == null ? "" : barraHtml(barra, meta)}</div></div></div>`;
}
async function renderModelos() {
  if (!E.salud?.datos_disponibles) return;
  const como = E.comoGlobal, metaN = como === "vista" ? (E.metas.P1_NSE ?? .7) : (E.metas.P2_NSE ?? .5);
  const res = (await api("/modelos", {como})).modelos;
  const todas = Object.fromEntries(await Promise.all(res.map(async r => [r.modelo, await metricas(r.modelo, como)])));
  const mejor = res.reduce((a, b) => (b.NSE > a.NSE ? b : a), res[0]);
  const kp = (await api("/kpis", {modelo: mejor.modelo, como})).resultado;
  const nse = Object.values(todas[mejor.modelo]).map(r => r.NSE), cumplen = nse.filter(v => v >= metaN).length;
  $("kpis-globales").innerHTML =
    kpiHtml({et: "Cuencas evaluadas", v: miles(mejor.cuencas), pie: `de ${miles(E.cuencas.length)} cuencas del modelo`}) +
    kpiHtml({et: `NSE mediano · ${et(mejor.modelo)}`, v: fmt(mejor.NSE), meta: metaN, barra: mejor.NSE, cumple: mejor.NSE >= metaN, pie: `meta ≥ ${fmt(metaN)}`}) +
    kpiHtml({et: `KGE mediano · ${et(mejor.modelo)}`, v: fmt(mejor.KGE), meta: .7, barra: mejor.KGE, cumple: como === "vista" ? mejor.KGE >= .7 : null, pie: como === "vista" ? "meta ≥ 0,70" : "sin meta para cuencas no vistas"}) +
    kpiHtml({et: `Cuencas con NSE ≥ ${fmt(metaN)}`, v: miles(cumplen), pie: `${pct(cumplen / nse.length, 0)} de las cuencas evaluadas`}) +
    kpiHtml({et: "Error de volumen mensual ≤ 15 %", ayuda: "KPI 1: porcentaje de cuencas con error de volumen mensual menor o igual a 15 %. Meta: 70 % de las cuencas.", v: kp.KPI1_pct_cuencas_EVM_menor_15 == null ? "x,xx" : fmt(kp.KPI1_pct_cuencas_EVM_menor_15, 0) + " %",
             meta: .7, barra: (kp.KPI1_pct_cuencas_EVM_menor_15 ?? 0) / 100, cumple: kp.KPI1_pct_cuencas_EVM_menor_15 == null ? null : kp.KPI1_pct_cuencas_EVM_menor_15 >= 70, pie: "meta ≥ 70 % de cuencas"});
  const col = (k, menor) => { const v = res.map(r => r[k]); return menor ? Math.min(...v) : Math.max(...v); };
  const mejores = {NSE: col("NSE"), KGE: col("KGE"), RMSE: col("RMSE", true), MAE: col("MAE", true)};
  $("tabla-modelos").innerHTML = `<table class="table table-sm align-middle mb-0"><thead><tr><th>Modelo</th><th class="text-end">NSE</th><th class="text-end">KGE</th><th class="text-end">RMSE</th><th class="text-end">MAE</th></tr></thead><tbody>` +
    res.map(r => `<tr><td><b>${et(r.modelo)}</b><div class="small text-secondary">${DESCR_MOD[r.modelo] || ""} · ${miles(r.cuencas)} cuencas</div></td>` +
      ["NSE", "KGE", "RMSE", "MAE"].map(k => `<td class="text-end ${r[k] === mejores[k] ? "mejor" : ""}">${fmt(r[k])}${k === "RMSE" || k === "MAE" ? '<div class="small text-secondary fw-normal">mm/día</div>' : ""}</td>`).join("") + `</tr>`).join("") +
    `<tr class="meta-fila"><td>Meta comprometida</td><td class="text-end">≥ ${fmt(metaN)}</td><td class="text-end">${como === "vista" ? "≥ 0,70" : "—"}</td><td class="text-end">—</td><td class="text-end">—</td></tr></tbody></table>`;
  const ecdf = res.map(r => { const v = Object.values(todas[r.modelo]).map(x => clamp(x.NSE, -1, 1)).sort((a, b) => a - b); return {name: `${et(r.modelo)} (mediana ${fmt(r.NSE)})`, type: "line", step: "end", showSymbol: false, lineStyle: {width: 2, color: COLOR_MOD[r.modelo] || "#555"}, color: COLOR_MOD[r.modelo] || "#555",
    data: v.map((x, i) => [x, 100 * (i + 1) / v.length])}; });
  ecdf[0].markLine = {silent: true, symbol: "none", data: [{xAxis: metaN, lineStyle: {type: "dashed", color: "#555"}, label: {formatter: `meta ${fmt(metaN)}`, color: "#555"}}]};
  grafica("graf-ecdf").setOption({animation: false, textStyle: {fontFamily: FUENTE}, grid: {left: 52, right: 20, top: 104, bottom: 46}, legend: {top: 0, textStyle: {color: "#6c757d", fontSize: 11}, icon: "roundRect"},
    tooltip: {trigger: "axis", valueFormatter: v => fmt(v, 1) + " %"}, xAxis: {type: "value", min: -1, max: 1, name: "NSE por cuenca (recortado a −1)", nameLocation: "middle", nameGap: 28, splitLine: {show: false}, axisLabel: {color: "#6c757d"}},
    yAxis: {type: "value", min: 0, max: 100, axisLabel: {formatter: "{value} %", color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}}, series: ecdf}, true);
  // diagrama de caja del NSE por modelo (cuartiles, bigotes a 1,5 RIC, atípicos)
  const cuantil = (v, q) => { const p = (v.length - 1) * q, b = Math.floor(p); return v[b] + (v[Math.min(b + 1, v.length - 1)] - v[b]) * (p - b); };
  const cajas = res.map(r => {
    const v = Object.values(todas[r.modelo]).map(x => x.NSE).filter(x => x != null).sort((a, b) => a - b);
    const q1 = cuantil(v, .25), q2 = cuantil(v, .5), q3 = cuantil(v, .75), ric = q3 - q1, lo = v.find(x => x >= q1 - 1.5 * ric), hi = [...v].reverse().find(x => x <= q3 + 1.5 * ric);
    return {box: [lo, q1, q2, q3, hi], out: v.filter(x => x < lo || x > hi)};
  });
  const nombres = res.map(r => et(r.modelo).split(" · ")[0]);
  grafica("graf-caja").setOption({animation: false, textStyle: {fontFamily: FUENTE}, grid: {left: 185, right: 20, top: 10, bottom: 44},
    tooltip: {trigger: "item"},
    yAxis: {type: "category", data: nombres, inverse: true, axisLabel: {color: "#333"}},
    xAxis: {type: "value", min: -1.5, max: 1, name: "NSE por cuenca (recortado a −1,5)", nameLocation: "middle", nameGap: 28, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    series: [{type: "boxplot", data: cajas.map(c => c.box.map(x => clamp(x, -1.5, 1))), layout: "horizontal", itemStyle: {color: "#cfe0f3", borderColor: "#1f5fa8"},
      markLine: {silent: true, symbol: "none", data: [{xAxis: metaN, lineStyle: {type: "dashed", color: "#555"}, label: {formatter: `meta ${fmt(metaN)}`}}]}},
      {type: "scatter", symbolSize: 4, itemStyle: {color: "#8b9099", opacity: .6}, tooltip: {show: false}, data: cajas.flatMap((c, i) => c.out.map(x => [clamp(x, -1.5, 1), i]))}]}, true);
  // cada cuenca: el mejor modelo contra Ridge
  $("t-par").textContent = `Cuenca por cuenca: ${et(mejor.modelo)} contra Ridge`;
  const base = todas[BASE] || {}, par = Object.values(todas[mejor.modelo]).filter(x => base[x.gauge_id]?.NSE != null).map(x => [clamp(base[x.gauge_id].NSE, -1, 1), clamp(x.NSE, -1, 1), x.gauge_id, base[x.gauge_id].NSE, x.NSE]);
  const mejoran = par.filter(p => p[4] > p[3]).length;
  grafica("graf-par").setOption({animation: false, textStyle: {fontFamily: FUENTE}, grid: {left: 54, right: 20, top: 30, bottom: 46},
    title: {text: `${mejoran} de ${par.length} cuencas mejoran (${pct(mejoran / Math.max(par.length, 1))})`, left: "center", textStyle: {fontSize: 12, fontWeight: 600, color: "#333"}},
    tooltip: {formatter: p => `${p.data[2]}<br>Ridge ${fmt(p.data[3])} · modelo ${fmt(p.data[4])}`},
    xAxis: {type: "value", min: -1, max: 1, name: "NSE de Ridge", nameLocation: "middle", nameGap: 28, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    yAxis: {type: "value", min: -1, max: 1, name: "NSE del modelo", nameLocation: "middle", nameGap: 36, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    series: [{type: "scatter", data: par, symbolSize: 7, itemStyle: {color: "#1f5fa8", opacity: .6},
      markLine: {silent: true, symbol: "none", lineStyle: {color: "#555", type: "dashed"}, data: [[{coord: [-1, -1]}, {coord: [1, 1]}]], label: {show: false}}}]}, true);
  $("t-region").textContent = `NSE de ${et(mejor.modelo)} por región`;
  const reg = ORDEN.filter(r => E.cuencas.some(c => c.region === r)), jitter = i => ((i * 2654435761 % 1000) / 1000 - .5) * .6;
  const etiqueta = r => `${r} (${Object.keys(todas[mejor.modelo]).filter(g => E.porId[g]?.region === r).length})`;
  const puntos = reg.map((r, yi) => ({name: r, type: "scatter", symbolSize: 9, itemStyle: {color: COLOR[r], opacity: .85},
    data: Object.values(todas[mejor.modelo]).filter(x => E.porId[x.gauge_id]?.region === r).map((x, i) => [clamp(x.NSE, -1, 1), yi + jitter(i + yi * 37), x.gauge_id, x.NSE])}));
  const medianas = {name: "mediana", type: "scatter", symbol: "rect", symbolSize: [3, 26], itemStyle: {color: "#111"}, z: 5,
    data: reg.map((r, yi) => [clamp(med(Object.values(todas[mejor.modelo]).filter(x => E.porId[x.gauge_id]?.region === r).map(x => x.NSE)), -1, 1), yi, "mediana", null])};
  grafica("graf-region").setOption({animation: false, textStyle: {fontFamily: FUENTE}, grid: {left: 150, right: 24, top: 14, bottom: 44},
    tooltip: {formatter: p => p.data[3] == null ? `Mediana de ${reg[p.data[1]]}: <b>${fmt(p.data[0])}</b>` : `${p.data[2]}<br>NSE <b>${fmt(p.data[3])}</b>`},
    xAxis: {type: "value", min: -1, max: 1, name: "NSE (recortado a −1)", nameLocation: "middle", nameGap: 28, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    yAxis: {type: "value", inverse: true, min: -1, max: reg.length, interval: 1, axisLabel: {formatter: v => (Number.isInteger(v) && v >= 0 && v < reg.length) ? etiqueta(reg[v]) : "", color: "#333"}, splitLine: {show: false}, axisLine: {show: false}, axisTick: {show: false}},
    series: puntos.concat([medianas, {type: "line", markLine: {silent: true, symbol: "none", data: [{xAxis: metaN, lineStyle: {type: "dashed", color: "#555"}, label: {formatter: `meta ${fmt(metaN)}`}}, {xAxis: 0, lineStyle: {color: "#ced4da"}, label: {show: false}}]}}])}, true);
}


/* ------------------------------------------------------------------ por qué falla */
const CAJA_COL = {itemStyle: {color: "#cfe0f3", borderColor: "#1f5fa8"}};
function cajaDe(v) {
  v = v.filter(x => x != null && Number.isFinite(x)).sort((a, b) => a - b);
  const q = p => { const k = (v.length - 1) * p, b = Math.floor(k); return v[b] + (v[Math.min(b + 1, v.length - 1)] - v[b]) * (k - b); };
  const q1 = q(.25), q3 = q(.75), ric = q3 - q1, lo = v.find(x => x >= q1 - 1.5 * ric), hi = [...v].reverse().find(x => x <= q3 + 1.5 * ric);
  return {box: [lo, q1, q(.5), q3, hi], out: v.filter(x => x < lo || x > hi), mediana: q(.5)};
}
async function renderDiagnostico() {
  if (!E.salud?.datos_disponibles) return;
  const como = E.comoDiag, modelo = E.modelo;
  $("d-modelo").textContent = `Modelo: ${et(modelo)}. Se cambia en la columna de filtros de «Mapa y cuenca».`;
  const [D, K] = await Promise.all([api("/diagnostico", {modelo, como}), api("/confusion", {modelo, como})]);
  const col = k => D.map(d => d[k]).filter(x => x != null);
  const rm = med(col("r")), am = med(col("alfa")), bm = med(col("beta")), pm = med(col("picos")), em = med(col("estiajes")), lm = med(col("r_lluvia"));
  const negativas = D.filter(d => d.NSE != null && d.NSE < 0).length;
  $("d-resumen").innerHTML = `<b>El problema principal: el modelo sigue la forma del caudal, pero no su tamaño.</b> Acierta el momento de las subidas y bajadas (correlación mediana ${fmt(rm)}), pero aplana la serie: en los días de creciente estima solo el <b>${fmt(100 * pm, 0)} %</b> del caudal medido y en los de caudal bajo estima <b>${fmt(100 * em, 0)} %</b> de lo que hubo. `
    + `Además, en la cuenca típica el caudal medido apenas se parece a la lluvia de 30 días (r = ${fmt(lm)}), y en <b>${negativas} de ${D.length} cuencas</b> el modelo es peor que usar el caudal medio (NSE < 0). Con solo clima no hay información para más.`;
  // 1 componentes del KGE
  const ck = ["r", "alfa", "beta"].map(k => cajaDe(col(k).map(x => clamp(x, 0, 2.5))));
  grafica("graf-kge").setOption({animation: false, textStyle: {fontFamily: FUENTE}, grid: {left: 190, right: 20, top: 10, bottom: 40}, tooltip: {trigger: "item"},
    yAxis: {type: "category", inverse: true, data: [`r correlación (med. ${fmt(rm)})`, `α variabilidad (med. ${fmt(am)})`, `β volumen (med. ${fmt(bm)})`], axisLabel: {color: "#333", fontSize: 11}},
    xAxis: {type: "value", min: 0, max: 2.5, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    series: [{type: "boxplot", data: ck.map(c => c.box), ...CAJA_COL, markLine: {silent: true, symbol: "none", data: [{xAxis: 1, lineStyle: {type: "dashed", color: "#555"}, label: {formatter: "ideal", color: "#555"}}]}},
      {type: "scatter", symbolSize: 4, itemStyle: {color: "#8b9099", opacity: .5}, tooltip: {show: false}, data: ck.flatMap((c, i) => c.out.map(x => [x, i]))}]}, true);
  // 2 picos y estiajes
  const ce = ["picos", "estiajes"].map(k => cajaDe(col(k).map(x => clamp(x, .05, 20))));
  grafica("graf-extremos").setOption({animation: false, textStyle: {fontFamily: FUENTE}, grid: {left: 150, right: 20, top: 10, bottom: 40}, tooltip: {trigger: "item"},
    yAxis: {type: "category", inverse: true, data: [`Crecientes (med. ${fmt(pm)})`, `Caudal bajo (med. ${fmt(em)})`], axisLabel: {color: "#333", fontSize: 11}},
    xAxis: {type: "log", min: .05, max: 20, name: "estimado / medido", nameLocation: "middle", nameGap: 26, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    series: [{type: "boxplot", data: ce.map(c => c.box), ...CAJA_COL, markLine: {silent: true, symbol: "none", data: [{xAxis: 1, lineStyle: {type: "dashed", color: "#555"}, label: {formatter: "acierta", color: "#555"}}]}},
      {type: "scatter", symbolSize: 4, itemStyle: {color: "#8b9099", opacity: .5}, tooltip: {show: false}, data: ce.flatMap((c, i) => c.out.map(x => [x, i]))}]}, true);
  // 3 histograma de la correlación lluvia-caudal
  const bins = Array.from({length: 10}, (_, i) => i / 10), cuenta = bins.map(b => col("r_lluvia").filter(x => x >= b && x < b + .1 + (b > .85 ? 1 : 0)).length);
  grafica("graf-lluvia").setOption({animation: false, textStyle: {fontFamily: FUENTE}, grid: {left: 48, right: 16, top: 24, bottom: 44},
    tooltip: {trigger: "axis", valueFormatter: v => v + " cuencas"},
    xAxis: {type: "category", data: bins.map(b => fmt(b, 1)), name: "correlación lluvia-caudal medido", nameLocation: "middle", nameGap: 28, axisLabel: {color: "#6c757d"}},
    yAxis: {type: "value", name: "cuencas", axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    series: [{type: "bar", data: cuenta.map((v, i) => ({value: v, itemStyle: {color: bins[i] < .5 ? "#eb6834" : "#1f5fa8"}})), barCategoryGap: "10%",
      markLine: {silent: true, symbol: "none", data: [{xAxis: Math.round(lm * 10), lineStyle: {type: "dashed", color: "#555"}, label: {formatter: `mediana ${fmt(lm)}`, color: "#555"}}]}}]}, true);
  // 4 matriz de confusión
  const tot = K.VP + K.FP + K.FN + K.VN, rec = K.VP / (K.VP + K.FN), pre = K.VP / (K.VP + K.FP);
  const celdas = [[0, 0, K.VP, "Creciente detectada"], [1, 0, K.FN, "Creciente sin alerta"], [0, 1, K.FP, "Falsa alarma"], [1, 1, K.VN, "Día normal sin alerta"]];
  grafica("graf-conf").setOption({animation: false, textStyle: {fontFamily: FUENTE}, grid: {left: 110, right: 20, top: 24, bottom: 44}, tooltip: {formatter: p => `${p.data[3]}: <b>${miles(p.data[2])}</b> días`},
    xAxis: {type: "category", data: ["Con alerta", "Sin alerta"], position: "top", axisLabel: {color: "#333"}, splitArea: {show: true}},
    yAxis: {type: "category", data: ["Hubo creciente", "No hubo"], inverse: true, axisLabel: {color: "#333"}, splitArea: {show: true}},
    visualMap: {show: false, min: 0, max: 1, dimension: 4, inRange: {color: ["#eef3fa", "#1f5fa8"]}},
    series: [{type: "heatmap", data: celdas.map(([x, y, v, n]) => [x, y, v, n, Math.log10(1 + v) / Math.log10(1 + tot)]), label: {show: true, formatter: p => miles(p.data[2]), fontSize: 15, fontWeight: 600, color: "#111"}}]}, true);
  $("d-conf").innerHTML = `Detecta el <b>${pct(rec)}</b> de las crecientes (recall; meta 70 %) y solo el <b>${pct(pre)}</b> de sus alertas son ciertas (precisión; meta 50 %).`;
  // 5 NSE contra el área; 6 NSE por cobertura
  const ptsA = D.filter(d => d.NSE != null && d.area_km2 > 0), grupos = ORDEN.filter(r => ptsA.some(d => d.region === r));
  grafica("graf-area").setOption({animation: false, textStyle: {fontFamily: FUENTE}, grid: {left: 52, right: 16, top: 10, bottom: 44}, tooltip: {formatter: p => `${p.data[2]}<br>área ${miles(p.data[0])} km² · NSE ${fmt(p.data[3])}`},
    xAxis: {type: "log", name: "área (km²)", nameLocation: "middle", nameGap: 26, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    yAxis: {type: "value", min: -1, max: 1, name: "NSE (recortado a −1)", nameLocation: "middle", nameGap: 36, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    series: grupos.map(r => ({name: r, type: "scatter", symbolSize: 6, itemStyle: {color: COLOR[r], opacity: .7}, data: ptsA.filter(d => d.region === r).map(d => [d.area_km2, clamp(d.NSE, -1, 1), d.gauge_id, d.NSE]),
      ...(r === grupos[0] ? {markLine: {silent: true, symbol: "none", data: [{yAxis: 0, lineStyle: {color: "#555", type: "dashed"}, label: {show: false}}]}} : {})}))}, true);
  const tr = [[0, .8, "< 80 %"], [.8, .9, "80-90 %"], [.9, .95, "90-95 %"], [.95, 1.01, "≥ 95 %"]], gr = tr.map(([a, b]) => ptsA.filter(d => d.cobertura != null && d.cobertura >= a && d.cobertura < b));
  const cc = gr.map(g => cajaDe(g.map(d => clamp(d.NSE, -1, 1))));
  grafica("graf-cobertura").setOption({animation: false, textStyle: {fontFamily: FUENTE}, grid: {left: 52, right: 16, top: 10, bottom: 44}, tooltip: {trigger: "item"},
    xAxis: {type: "category", data: tr.map((x, i) => `${x[2]} (${gr[i].length})`), axisLabel: {color: "#333", fontSize: 11}},
    yAxis: {type: "value", min: -1, max: 1, name: "NSE (recortado a −1)", nameLocation: "middle", nameGap: 36, axisLabel: {color: "#6c757d"}, splitLine: {lineStyle: {color: "#eceff2"}}},
    series: [{type: "boxplot", data: cc.map(c => c.box), ...CAJA_COL, markLine: {silent: true, symbol: "none", data: [{yAxis: 0, lineStyle: {color: "#555", type: "dashed"}, label: {show: false}}]}}]}, true);
  // peores cuencas
  const peores = [...ptsA].sort((a, b) => a.NSE - b.NSE).slice(0, 15);
  $("d-peores").innerHTML = `<table class="table table-sm table-hover align-middle mb-0"><thead><tr><th>Cuenca</th><th>Región</th><th class="text-end">Área km²</th><th class="text-end">NSE</th><th class="text-end">r</th><th class="text-end">α</th><th class="text-end">β</th></tr></thead><tbody>`
    + peores.map(d => `<tr class="clic" data-g="${d.gauge_id}"><td><b>${d.gauge_id}</b></td><td>${d.region}</td><td class="text-end">${miles(d.area_km2)}</td><td class="text-end text-danger">${Math.abs(d.NSE) >= 100 ? "< −100" : fmt(d.NSE)}</td><td class="text-end">${fmt(d.r)}</td><td class="text-end">${fmt(d.alfa)}</td><td class="text-end">${fmt(d.beta)}</td></tr>`).join("") + "</tbody></table>";
  $("d-peores").querySelectorAll("tr.clic").forEach(tr => tr.addEventListener("click", () => { document.querySelector('.tab[data-vista="cuenca"]').click(); seleccionar(tr.dataset.g); }));
}

/* ------------------------------------------------------------------ método: metas y resultados */
async function renderMetas() {
  const fila = (n, meta, v, ok) => `<tr><td>${n}</td><td>${meta}</td><td>${v}</td><td>${ok == null ? "—" : sello(ok)}</td></tr>`;
  let filas = "";
  if (E.salud?.datos_disponibles) {
    const [v, nv] = await Promise.all([api("/kpis", {modelo: E.modelo, como: "vista"}), api("/kpis", {modelo: E.modelo, como: "no_vista"})]);
    const a = v.resultado, b = nv.resultado;
    filas = fila("P1 · NSE mediano, cuencas con estación", "≥ 0,70", fmt(a.NSE_mediano), a.NSE_mediano >= .7) + fila("P1 · KGE mediano, cuencas con estación", "≥ 0,70", fmt(a.KGE_mediano), a.KGE_mediano >= .7)
      + fila("P2 · NSE mediano, cuencas sin estación", "≥ 0,50", fmt(b.NSE_mediano), b.NSE_mediano >= .5)
      + fila("KPI 1 · cuencas con error de volumen mensual ≤ 15 %", "≥ 70 %", fmt(b.KPI1_pct_cuencas_EVM_menor_15, 0) + " %", b.KPI1_pct_cuencas_EVM_menor_15 >= 70)
      + fila("KPI 2 · recall mediano de crecientes", "≥ 0,70", fmt(a.KPI2_recall_mediano), a.KPI2_recall_mediano >= .7) + fila("KPI 2 · precisión mediana de las alertas", "≥ 0,50", fmt(a.KPI2_precision_mediana), a.KPI2_precision_mediana >= .5)
      + fila("KPI 2 · valor esperado de la detección", "> 0", "pendiente (costos por validar)", null);
  } else {
    filas = [["P1 · NSE mediano, cuencas con estación", "≥ 0,70"], ["P1 · KGE mediano, cuencas con estación", "≥ 0,70"], ["P2 · NSE mediano, cuencas sin estación", "≥ 0,50"],
      ["KPI 1 · cuencas con error de volumen mensual ≤ 15 %", "≥ 70 %"], ["KPI 2 · recall mediano de crecientes", "≥ 0,70"], ["KPI 2 · precisión mediana de las alertas", "≥ 0,50"]].map(([n, m]) => fila(n, m, "x,xx", null)).join("");
  }
  $("metas-tabla").innerHTML = `<table class="table table-sm align-middle"><thead><tr><th>Indicador</th><th>Meta</th><th>Resultado${E.salud?.datos_disponibles ? ` · ${et(E.modelo)}` : ""}</th><th>¿Cumple?</th></tr></thead><tbody>${filas}</tbody></table>`;
}

// Dentro de Streamlit la página se muestra en un marco: se le da la altura de su contenido
function ajustarAltura() { try { const f = window.frameElement; if (f) f.style.height = (Math.ceil(document.body.getBoundingClientRect().height) + 4) + "px"; } catch (e) { /* marco de otro origen: queda la altura fija del anfitrión */ } }
if (window.frameElement) { document.body.classList.add("incrustada"); new ResizeObserver(ajustarAltura).observe(document.body); window.addEventListener("load", ajustarAltura); }

// el mapa toma el tamaño de su caja aunque el marco cambie de tamaño después de crearlo
const cajaMapa = document.querySelector(".mapa-caja");
if (cajaMapa) new ResizeObserver(() => { if (E.mapa) E.mapa.resize(); }).observe(cajaMapa);

init();
})();
