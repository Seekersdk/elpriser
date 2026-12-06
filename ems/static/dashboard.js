const content = document.getElementById("content");
const dk = new Intl.NumberFormat("da-DK", { maximumFractionDigits: 2 });
const stamp = new Intl.DateTimeFormat("da-DK", {
  month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  timeZone: "Europe/Copenhagen", timeZoneName: "short",
});
const dayFmt = new Intl.DateTimeFormat("da-DK", { weekday: "short", day: "numeric", month: "short", timeZone: "Europe/Copenhagen" });
const axisDate = new Intl.DateTimeFormat("da-DK", { day: "numeric", month: "short", timeZone: "Europe/Copenhagen" });
const axisHour = new Intl.DateTimeFormat("da-DK", { hour: "2-digit", minute: "2-digit", timeZone: "Europe/Copenhagen" });
const fmt = value => value == null ? "—" : dk.format(value);
const when = value => value ? stamp.format(new Date(value)) : "—";
const day = value => value ? dayFmt.format(new Date(value + "T12:00:00Z")) : "—";
const pct = value => value == null ? "—" : fmt(value * 100) + " %";
const modelName = value => ({ baseline: "Baseline", "baseline-recent": "Baseline med nyere prisprofil", lightgbm: "LightGBM", "lightgbm-news": "LightGBM + nyheder", "lightgbm-de-weather": "LightGBM · Vejr og Tyskland", "lightgbm-de-coupled": "LightGBM · DE-LU → DK1", "lightgbm-restload-gas": "LightGBM · Restlast og gas" })[value] || value || "—";
const levelName = value => ({ cheap: "Billig", normal: "Normal", expensive: "Dyr", very_expensive: "Meget dyr" })[value] || "—";
const stateName = value => ({
  ok: "Opdateret", disabled: "Fravalgt", online: "Worker online", offline: "Worker offline",
  waiting_forecast: "Afventer prognose", waiting_release: "Afventer næste døgn",
  missing: "Mangler data", complete: "Fuldført", running: "Kører", error: "Fejl",
  insufficient_data: "For lidt historik", not_modified: "Uændret",
})[value] || value;
const routeNames = { oversigt: "Oversigt", prognose: "7-døgns prognose", praecision: "Prognosepræcision", marked: "Markedsanalyse", system: "Systemstatus" };
let viewId = 0;
let resizeChart;

function el(tag, label, css) {
  const node = document.createElement(tag);
  if (label != null) node.textContent = label;
  if (css) node.className = css;
  return node;
}
function meta(value) { return el("p", value, "meta"); }
function empty(value) { return el("p", value, "empty"); }
function safeLink(label, url) {
  const link = el("a", label);
  if (typeof url === "string" && url.startsWith("https://")) {
    link.href = url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  }
  return link;
}
async function api(path, params = {}, optional = false) {
  const query = new URLSearchParams(Object.entries(params).filter(([, value]) => value !== "" && value != null));
  const response = await fetch("/api/v1/" + path + "?" + query);
  if (optional && response.status === 404) return null;
  if (!response.ok) throw new Error("API-fejl (" + response.status + ")");
  return response.json();
}
function table(labels, rows) {
  const wrap = el("div", null, "scroll");
  const node = el("table", null, "numeric");
  const header = node.createTHead().insertRow();
  labels.forEach(label => header.append(el("th", label)));
  const body = node.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row) {
      const cell = tr.insertCell();
      if (value instanceof Node) cell.append(value);
      else cell.textContent = value ?? "—";
    }
  }
  wrap.append(node);
  return wrap;
}
function panel(title, ...children) {
  const section = el("section", null, "panel");
  const head = el("div", null, "panel-head");
  head.append(el("h2", title));
  section.append(head, ...children);
  return section;
}
function kpi(title, value, unit, detail, css = "") {
  const box = el("article", null, "tile " + css);
  const big = el("p", fmt(value), "number");
  if (unit) big.append(el("small", unit));
  box.append(el("h3", title), big, meta(detail));
  return box;
}
function selectControl(label, options, selection = "") {
  const wrap = el("label", label);
  const select = el("select");
  for (const [value, name] of options) {
    const opt = el("option", name);
    opt.value = value;
    opt.selected = value === selection;
    select.append(opt);
  }
  wrap.append(select);
  return { wrap, select };
}
function list(values) {
  const node = el("ul");
  for (const item of values || []) node.append(el("li", item));
  return node;
}

function chart(run, comparisons, hours, toggles) {
  const plot = el("div", null, "chart");
  const canvas = el("canvas");
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", "Prisgraf, EUR pr. MWh. Brug piletasterne til at læse timeværdier.");
  const readout = el("p", "Peg på grafen eller brug piletasterne for at se timeprisen.", "chart-readout");
  readout.setAttribute("aria-live", "polite");
  const data = run.points.slice(0, hours || run.points.length);
  const style = { official: "#6ee4bf", predicted: "#a1baff", grid: "#344356", text: "#b0bed1" };
  const colors = ["#ffe18d", "#ffa9ca", "#d2b5fd", "#ffa67b", "#91e0ef", "#c4db85"];
  const dashes = [[9, 3], [3, 3], [10, 3, 2, 3], [2, 4], [12, 4], [6, 2, 2, 2]];
  const primary = {
    label: modelName(run.model_id), color: style.predicted, dash: [6, 2], visible: true,
    price: row => row.status === "predicted" ? row.eur_mwh : null,
  };
  const official = { label: "Officiel spotpris", color: style.official, dash: [], visible: true,
    price: row => row.status === "official" ? row.eur_mwh : null };
  const forecastLines = [primary, ...comparisons.map((model, i) => {
    const prices = new Map(model.points.filter(row => row.status == null || row.status === "predicted")
      .map(row => [row.start, row.eur_mwh]));
    return {
      label: modelName(model.model_id), color: toggles ? colors[i % colors.length] : "#f4bc86",
      dash: toggles ? dashes[i % dashes.length] : [2, 4], visible: true,
      price: row => row.status === "official" ? null : prices.get(row.start),
    };
  })];
  if (!data.length) return empty("Der er endnu ingen timer i prognosearkivet.");
  if (toggles) {
    const choices = el("fieldset", null, "model-choices");
    choices.append(el("legend", "Vis prognosemodeller"));
    const options = el("div", null, "model-options");
    const inputs = [];
    for (const series of forecastLines) {
      const available = data.some(row => series.price(row) != null);
      const label = el("label", null, "model-option");
      const checkbox = el("input");
      checkbox.type = "checkbox";
      checkbox.checked = available;
      checkbox.disabled = !available;
      series.visible = available;
      const swatch = el("span", null, "model-swatch");
      swatch.setAttribute("aria-hidden", "true");
      swatch.style.borderColor = series.color;
      label.append(checkbox, swatch, document.createTextNode(series.label + (available ? "" : " · mangler prognose")));
      options.append(label);
      if (available) inputs.push({ checkbox, series });
      checkbox.addEventListener("change", () => {
        series.visible = checkbox.checked;
        refresh();
      });
    }
    const all = el("button");
    all.type = "button";
    function refresh() {
      all.textContent = inputs.every(({ checkbox }) => checkbox.checked) ? "Skjul alle modeller" : "Vis alle modeller";
      if (index != null) choose(index);
      else draw();
    }
    all.addEventListener("click", () => {
      const checked = inputs.some(({ checkbox }) => !checkbox.checked);
      for (const { checkbox, series } of inputs) {
        checkbox.checked = checked;
        series.visible = checked;
      }
      refresh();
    });
    all.textContent = "Skjul alle modeller";
    if (inputs.length > 1) options.append(all);
    choices.append(options);
    plot.append(choices);
  }
  plot.append(canvas, readout);
  let index = null;
  const ctx = canvas.getContext("2d");
  let dimensions;

  function draw() {
    if (!canvas.isConnected) return;
    const shown = [official, ...forecastLines.filter(series => series.visible)];
    const values = shown.flatMap(series => data.map(series.price)).filter(value => value != null);
    if (primary.visible) {
      for (const row of data) if (row.p10 != null && row.p90 != null) values.push(row.p10, row.p90);
    }
    const min = Math.min(0, ...values), max = Math.max(30, ...values);
    const range = max - min, floor = min - range * .07, ceiling = max + range * .08;
    const { width, height } = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const left = width > 500 ? 55 : 41;
    const right = width - 12;
    const top = 28;
    const bottom = height - 30;
    const x = i => left + (right - left) * i / Math.max(data.length - 1, 1);
    const y = value => top + (bottom - top) * (ceiling - value) / (ceiling - floor);
    dimensions = { left, right };

    const anchor = data.findIndex(row => row.start >= run.anchor);
    if (anchor !== 0 && width > 0) {
      const boundary = anchor < 0 ? right : x(anchor);
      ctx.fillStyle = "#24413d55";
      ctx.fillRect(left, top, boundary - left, bottom - top);
    }
    ctx.font = "11px system-ui";
    ctx.textAlign = "left";
    ctx.fillStyle = style.text;
    ctx.fillText("EUR/MWh", 1, 14);
    ctx.textAlign = "right";
    for (let tick = 0; tick <= 4; tick++) {
      const value = Math.round(floor + (ceiling - floor) * tick / 4);
      const py = y(value);
      ctx.strokeStyle = style.grid;
      ctx.beginPath();
      ctx.moveTo(left, py);
      ctx.lineTo(right, py);
      ctx.stroke();
      ctx.fillStyle = style.text;
      ctx.fillText(fmt(value), left - 7, py + 4);
    }
    const count = width > 690 ? 7 : width > 420 ? 5 : 3;
    for (let tick = 0; tick < count; tick++) {
      const i = Math.round((data.length - 1) * tick / (count - 1));
      const px = x(i);
      ctx.strokeStyle = "#293749";
      ctx.beginPath();
      ctx.moveTo(px, top);
      ctx.lineTo(px, bottom);
      ctx.stroke();
      ctx.textAlign = tick ? tick === count - 1 ? "right" : "center" : "left";
      ctx.fillStyle = style.text;
      ctx.fillText(axisDate.format(new Date(data[i].start)), px, bottom + 18);
    }
    let band = [];
    function fillBand() {
      if (band.length > 1) {
        ctx.beginPath();
        band.forEach(({ row, i }, k) => ctx[k ? "lineTo" : "moveTo"](x(i), y(row.p90)));
        [...band].reverse().forEach(({ row, i }) => ctx.lineTo(x(i), y(row.p10)));
        ctx.closePath();
        ctx.fillStyle = "#8c9de94a";
        ctx.fill();
      }
      band = [];
    }
    if (primary.visible) {
      data.forEach((row, i) => row.p10 == null || row.p90 == null ? fillBand() : band.push({ row, i }));
      fillBand();
    }

    function line(field, color, dash) {
      ctx.beginPath();
      let previous = false;
      data.forEach((row, i) => {
        const value = field(row);
        if (value == null) { previous = false; return; }
        ctx[previous ? "lineTo" : "moveTo"](x(i), y(value));
        previous = true;
      });
      ctx.lineWidth = 2;
      ctx.setLineDash(dash);
      ctx.strokeStyle = color;
      ctx.stroke();
      ctx.setLineDash([]);
    }
    for (const series of [...shown].reverse()) line(series.price, series.color, series.dash);
    if (index != null) {
      const selected = data[index];
      const px = x(index);
      ctx.strokeStyle = "#bccbe0";
      ctx.beginPath();
      ctx.moveTo(px, top);
      ctx.lineTo(px, bottom);
      ctx.stroke();
      for (const series of shown) {
        const price = series.price(selected);
        if (price == null) continue;
        ctx.fillStyle = series.color;
        ctx.beginPath();
        ctx.arc(px, y(price), 4, 0, 2 * Math.PI);
        ctx.fill();
      }
    }
  }
  function choose(i) {
    index = Math.max(0, Math.min(data.length - 1, i));
    const row = data[index];
    if (toggles) {
      readout.replaceChildren(el("strong", when(row.start)));
      const selected = row.status === "official" ? [official] : forecastLines.filter(series => series.visible);
      const labels = el("div", null, "model-readout");
      for (const series of selected) {
        const price = series.price(row);
        labels.append(el("span", series.label + " · " + (price == null ? "Mangler pris" : fmt(price) + " EUR/MWh")));
      }
      if (!selected.length) labels.append(el("span", "Ingen prognosekurver valgt"));
      readout.append(labels);
      draw();
      return;
    }
    const price = el("strong", row.eur_mwh == null ? "Mangler pris" : fmt(row.eur_mwh) + " EUR/MWh");
    readout.replaceChildren(document.createTextNode(when(row.start) + " · "), price);
    const kind = row.status === "official" ? "Officiel" : row.status === "predicted" ? "Prognose" : "Mangler data";
    readout.append(document.createTextNode(" · " + kind + " · " + levelName(row.weekly_level)));
    if (row.p10 != null) readout.append(document.createTextNode(" · P10–P90 " + fmt(row.p10) + " / " + fmt(row.p90)));
    draw();
  }
  canvas.addEventListener("pointermove", event => {
    if (!dimensions) return;
    const x = event.clientX - canvas.getBoundingClientRect().left;
    choose(Math.round((data.length - 1) * (x - dimensions.left) / (dimensions.right - dimensions.left)));
  });
  canvas.addEventListener("keydown", event => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    choose((index ?? 0) + (event.key === "ArrowLeft" ? -1 : 1));
  });
  if (resizeChart) resizeChart.disconnect();
  resizeChart = new ResizeObserver(draw);
  resizeChart.observe(canvas);
  requestAnimationFrame(draw);
  return plot;
}
function chartPanel(run, { alternate, overviewModels = null } = {}) {
  const section = panel("DK1-spotpris");
  if (!run) {
    section.append(empty("Prognosen vises efter workerens første kørsel."));
    return section;
  }
  const firstWeek = overviewModels != null;
  const comparisons = overviewModels ?? (alternate ? [alternate] : []);
  const legend = el("div", null, "legend");
  legend.append(el("span", "Officiel spotpris"));
  if (!firstWeek) legend.append(el("span", "Prognose", "pred"));
  if (run.points.some(row => row.p10 != null)) legend.append(el("span", firstWeek ? "P10–P90 for " + modelName(run.model_id) : "P10–P90", "band"));
  if (!firstWeek && alternate) legend.append(el("span", modelName(alternate.model_id), "other"));
  section.firstChild.append(legend);
  section.append(chart(run, comparisons, firstWeek ? 168 : null, firstWeek));
  return section;
}

function comparisonLabel(series, mode) {
  if (series.kind === "official") return "Officiel spotpris";
  return mode === "issue" ? "Arkiveret pris ved udstedelse" : series.calendar_days_before + " døgn før";
}

const spotOre = value => value?.dkk_kwh == null ? null : value.dkk_kwh * 100;

function compareChart(report) {
  const plot = el("div", null, "chart comparison-chart");
  const canvas = el("canvas");
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", "Historisk prisgraf i øre pr. kWh. Brug piletasterne til at vælge leveringstime.");
  const legend = el("div", null, "legend comparison-legend");
  const series = report.series.map((row, index) => ({ ...row, index, label: comparisonLabel(row, report.mode) }));
  const visible = series.filter(row => row.values.some(value => spotOre(value) != null));
  for (const row of visible) legend.append(el("span", row.label, "comparison-series-" + row.index));
  const readout = el("p", null, "chart-readout");
  readout.setAttribute("aria-live", "polite");
  const details = el("div");
  const { intervals } = report;
  const hourPicker = selectControl("Leveringstime", intervals.map((period, index) => [String(index), when(period.start)]));
  const selectedHour = el("div", null, "filters comparison-hour");
  selectedHour.append(hourPicker.wrap);
  if (visible.length) plot.append(legend, canvas, readout);
  else plot.append(empty("Ingen officielle priser eller arkiverede prognoser for den valgte dato."));
  plot.append(selectedHour, details);

  const prices = visible.flatMap(row => row.values.map(spotOre).filter(value => value != null));
  const low = Math.min(0, ...prices), high = Math.max(1, ...prices);
  const floor = low - (high - low) * .08, ceiling = high + (high - low) * .08;
  const ctx = canvas.getContext("2d");
  let dimensions;
  let selected = -1;

  function draw() {
    if (!canvas.isConnected) return;
    const { width, height } = canvas.getBoundingClientRect();
    const scale = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    const left = width > 500 ? 55 : 41, right = width - 12, top = 28, bottom = height - 28;
    dimensions = { left, right };
    const x = index => left + (right - left) * index / Math.max(intervals.length - 1, 1);
    const y = value => top + (bottom - top) * (ceiling - value) / (ceiling - floor);
    ctx.font = "11px system-ui";
    ctx.fillStyle = "#b0bed1";
    ctx.textAlign = "left";
    ctx.fillText("øre/kWh", 1, 14);
    ctx.textAlign = "right";
    for (let tick = 0; tick <= 4; tick++) {
      const value = Math.round(floor + (ceiling - floor) * tick / 4), py = y(value);
      ctx.strokeStyle = "#344356";
      ctx.beginPath();
      ctx.moveTo(left, py);
      ctx.lineTo(right, py);
      ctx.stroke();
      ctx.fillText(fmt(value), left - 7, py + 4);
    }
    const count = width > 690 ? 7 : width > 420 ? 5 : 3;
    for (let tick = 0; tick < count; tick++) {
      const index = Math.round((intervals.length - 1) * tick / (count - 1));
      const formatter = report.mode === "delivery" ? axisHour : axisDate;
      ctx.textAlign = tick === 0 ? "left" : tick === count - 1 ? "right" : "center";
      ctx.fillText(formatter.format(new Date(intervals[index].start)), x(index), bottom + 18);
    }
    const colors = getComputedStyle(plot);
    // Let the official series stay readable when archived prices overlap it.
    for (const row of [...visible].reverse()) {
      ctx.strokeStyle = colors.getPropertyValue("--comparison-" + row.index).trim();
      ctx.fillStyle = ctx.strokeStyle;
      ctx.lineWidth = row.kind === "official" ? 2.8 : 1.7;
      let segment = [];
      function flush() {
        if (!segment.length) return;
        ctx.setLineDash(row.kind === "official" ? [] : segment[0].status === "official" ? [2, 4] : [6, 4]);
        ctx.beginPath();
        if (segment.length === 1) {
          ctx.arc(x(segment[0].index), y(segment[0].price), 2, 0, 2 * Math.PI);
          ctx.fill();
        } else {
          segment.forEach(({ index, price }, i) => ctx[i ? "lineTo" : "moveTo"](x(index), y(price)));
          ctx.stroke();
        }
        segment = [];
      }
      row.values.forEach((value, index) => {
        const price = spotOre(value);
        if (price == null) return flush();
        if (segment.length && segment[0].status !== value.status) {
          const last = segment[segment.length - 1];
          flush();
          segment.push({ ...last, status: value.status });
        }
        segment.push({ index, price, status: value.status });
      });
      flush();
    }
    if (selected >= 0) {
      ctx.setLineDash([]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = "#d0dceb";
      ctx.beginPath();
      ctx.moveTo(x(selected), top);
      ctx.lineTo(x(selected), bottom);
      ctx.stroke();
    }
  }

  function choose(index) {
    const next = Math.max(0, Math.min(intervals.length - 1, index));
    if (next === selected) return;
    selected = next;
    const instant = intervals[selected];
    hourPicker.select.value = String(selected);
    readout.textContent = when(instant.start) + " – " + when(instant.end);
    details.replaceChildren(table(["Kurve", "Øre/kWh", "Udstedt", "Status"], series.map(row => {
      const value = row.values[selected];
      let status = "Mangler pris";
      if (value?.status === "official") status = row.kind === "official" ? "Officiel" : "Kendt ved udstedelsen";
      if (value?.status === "predicted") status = "Prognose";
      if (!row.forecast_id && row.kind === "archive") status = "Mangler arkiveret kørsel";
      return [row.label, fmt(spotOre(value)), row.issued_at ? when(row.issued_at) : "—", status];
    })));
    draw();
  }

  canvas.addEventListener("pointermove", event => {
    if (!dimensions) return;
    const position = event.clientX - canvas.getBoundingClientRect().left;
    choose(Math.round((intervals.length - 1) * (position - dimensions.left) / (dimensions.right - dimensions.left)));
  });
  canvas.addEventListener("keydown", event => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    choose(selected + (event.key === "ArrowLeft" ? -1 : 1));
  });
  hourPicker.select.addEventListener("change", () => choose(Number(hourPicker.select.value)));
  const firstVisible = intervals.findIndex((_, index) => visible.some(row => spotOre(row.values[index]) != null));
  choose(Math.max(0, firstVisible));
  if (resizeChart) resizeChart.disconnect();
  if (visible.length) {
    resizeChart = new ResizeObserver(draw);
    resizeChart.observe(canvas);
    requestAnimationFrame(draw);
  }
  return plot;
}

function comparisonDaily(report) {
  const dates = new Map();
  report.intervals.forEach((period, index) => {
    if (!dates.has(period.local_day)) dates.set(period.local_day, []);
    dates.get(period.local_day).push(index);
  });
  const rows = [...dates].map(([date, indexes], lead) => {
    const stats = report.series.map(series => {
      const values = indexes.map(index => spotOre(series.values[index])).filter(value => value != null);
      return values.length === indexes.length ? fmt(values.reduce((sum, value) => sum + value, 0) / values.length) : "—";
    });
    return [day(date), lead === 0 ? "Udstedelsesdøgn" : lead + " døgn frem", ...stats];
  });
  const section = el("div", null, "comparison-daily");
  section.append(el("h3", "Gennemsnit for komplette døgn"), table(["Leveringsdato", "Horisont", "Officiel øre/kWh", "Arkiveret øre/kWh"], rows));
  return section;
}

function archiveComparison(registry) {
  const section = panel("Officielle priser og tidligere prognoser");
  const mode = selectControl("Sammenlign efter", [["delivery", "Leveringsdato"], ["issue", "Udstedelsesdato"]], "delivery");
  const label = el("label", "Dato");
  const date = el("input");
  date.type = "date";
  date.required = true;
  const dateParts = Object.fromEntries(new Intl.DateTimeFormat("da-DK", {
    year: "numeric", month: "2-digit", day: "2-digit", timeZone: "Europe/Copenhagen",
  }).formatToParts(new Date()).map(part => [part.type, part.value]));
  date.value = `${dateParts.year}-${dateParts.month}-${dateParts.day}`;
  label.append(date);
  const models = [...new Set(registry.rows.map(row => row.model_id))];
  const model = selectControl("Model for kurver", [["", "Valgt model ved udstedelsen"], ...models.map(id => [id, modelName(id)])]);
  const form = el("form", null, "filters");
  form.append(mode.wrap, label, model.wrap, el("button", "Vis kurver"));
  const result = el("div");
  section.append(form, result);
  const activeView = viewId;
  let queryId = 0;
  async function load(event) {
    event?.preventDefault();
    if (!date.value) return;
    const current = ++queryId;
    const params = { date: date.value, mode: mode.select.value, model: model.select.value };
    result.replaceChildren(empty("Henter kurver…"));
    try {
      const report = await api("forecast/comparison", params);
      if (current !== queryId || activeView !== viewId) return;
      const archived = report.series.slice(1);
      const count = archived.filter(row => row.forecast_id).length;
      const description = report.mode === "delivery"
        ? `${count} af 7 arkiverede kørsler. Hver kurve bruger den seneste kørsel på den pågældende dato før levering.`
        : count ? `${modelName(archived[0].model_id)} · udstedt ${when(archived[0].issued_at)}`
          : "Der er ingen arkiveret kørsel på den valgte udstedelsesdato.";
      result.replaceChildren(meta(description), compareChart(report));
      if (report.mode === "issue") result.append(comparisonDaily(report));
    } catch (error) {
      if (current === queryId && activeView === viewId) result.replaceChildren(el("p", error.message, "error"));
    }
  }
  form.addEventListener("submit", load);
  load();
  return section;
}
function windows(title, rows) {
  return panel(title, rows.length ? table(["Fra", "Til", "EUR/MWh", "Grundlag"], rows.map(row => [
    when(row.start), when(row.end), fmt(row.average_eur_mwh), row.official ? "Officiel" : "Med prognose",
  ])) : empty("Afventer en dækkende prognose."));
}
function dailyPanel(run) {
  const days = run?.summary?.daily ?? [];
  return panel("Døgnpriser", days.length ? table(["Døgn", "Gns.", "Min.", "Maks.", "Officielle timer", "Dækning"], days.map(row => [
    day(row.day), fmt(row.average_eur_mwh), fmt(row.min_eur_mwh), fmt(row.max_eur_mwh),
    row.official_hours, row.hours + " / " + row.expected_hours,
  ])) : empty("Afventer prognose."));
}
function updateMeta(run) {
  return run ? "Opdateret " + when(run.created_at) + " · " + modelName(run.model_id) + " · " + run.model_version : "Afventer første prognose";
}
function heading(title, subtitle, status) {
  const heading = el("div", null, "heading");
  const titleBlock = el("div");
  titleBlock.append(el("h1", title));
  if (subtitle) titleBlock.append(meta(subtitle));
  heading.append(titleBlock);
  if (status) heading.append(el("span", stateName(status), "badge " + (status === "online" ? "online" : "warning")));
  return heading;
}
function describeJob(job) {
  const detail = job.detail || {};
  if (detail.unavailable_models?.length) return "Utilgængelige modeller · " + detail.unavailable_models.join(", ");
  return detail.message || detail.reason || (detail.error_type ? detail.error_type + " " + (detail.trace || []).join(" → ") : null);
}

function spikePanel(rows) {
  const title = "DK1 · Prishop og afladetimer";
  if (!rows?.length) return panel(title, empty(rows ? "Afventer første arkiverede varsel." : "Varselarkivet kunne ikke hentes."));
  const latest = rows[0], d = latest.decision;
  const flag = v => v == null ? "Mangler input" : v ? "Varsel" : "Intet varsel";
  const score = v => v == null ? "—" : v.toLocaleString("da-DK", { maximumFractionDigits: 4 });
  const windowTime = w => w.start ? axisHour.format(new Date(w.start)) + "–" + axisHour.format(new Date(w.end)) : "Mangler plan";
  const ruleLabels = { original: "Oprindeligt varsel", wind_rest: "Vind og restlast" };
  const names = { "chronos-weather": "Chronos · Vejr", "chronos-de-restload": "Chronos · Tysk restlast" };
  const windowsTable = row => table(["Batterimodel", "Afladning, dansk tid", "Forventet øre/kWh", "Officiel øre/kWh"],
    row.decision.windows.map(w => [names[w.model] || w.model, windowTime(w), fmt(w.expected_ore_kwh),
      row.outcome ? fmt(row.outcome.actual_windows[w.model]) : "Afventer"]));
  const result = panel(title, el("h3", day(latest.day)),
    meta("Prognosegrundlag " + when(d.forecast_created_at) + " · Varsler gemt " + when(latest.created_at)),
    table(["Prishop to døgn frem", "Beslutning"], Object.entries(ruleLabels).map(([k, label]) => [label, flag(d[k])])),
    meta("Modelscore " + score(d.score) + " · Alarmgrænse " + score(d.threshold) + ". Scoren er ukalibreret."),
    meta("Forventet fald i DK1-aftenvind: " + fmt(d.wind_fall_ms) + " m/s · Ændring i tysk aftenrestlast: " + fmt(d.rest_change_gw) + " GW."),
    el("h3", "Forventede dyre afladetimer"), windowsTable(latest),
    meta("Vinduerne viser to sammenhængende timer efter opladning. Priserne er gennemsnitlig spotpris før tariffer og moms."));
  if (d.missing_filter) result.append(meta("Der mangler input til vind- og restlastfilteret. Det følger det oprindelige varsel."));
  if (Date.now() - Date.parse(latest.created_at) > 36 * 3600000) result.prepend(empty("Seneste udstedelse er over 36 timer gammel."));
  const compare = rows.filter(r => r.outcome && Object.keys(ruleLabels).every(k => r.decision[k] != null));
  result.append(el("h3", "Sammenligning på officielle priser"),
    meta("Et prishop kræver en timetop på mindst 300 øre/kWh og mindst 100 øre/kWh over forrige døgns top."));
  if (compare.length) result.append(table(["Regel", "Fangede hop", "Falske alarmer", "Oversete hop", "Korrekt intet varsel"],
    Object.entries(ruleLabels).map(([k,label]) => {
      const count = (alarm, event) => compare.filter(r => r.decision[k] === alarm && r.outcome.event === event).length;
      return [label, count(true,true), count(true,false), count(false,true), count(false,false)];
    })), meta("Sammenlignet på " + compare.length + " fælles døgn ud af de seneste " + rows.length + " udstedelser."));
  else result.append(meta("Afventer første fælles døgn med officielle priser og begge beslutninger."));
  const archive = el("details");
  archive.append(el("summary", "Tidligere varsler og valgte timer (" + rows.length + ")"),
    table(["Levering", "Oprindeligt", "Vind og restlast", "Faktisk prishop", "Timetop øre/kWh", "Afladevinduer"], rows.map(r => {
      const details = el("details");
      details.append(el("summary", "Vis timer"), windowsTable(r));
      return [day(r.day), flag(r.decision.original), flag(r.decision.wind_rest),
        r.outcome ? (r.outcome.event ? "Ja" : "Nej") : "Afventer", fmt(r.outcome?.peak_ore_kwh), details];
    })));
  result.append(archive);
  return result;
}
function p90Panel(report) {
  const title = "Øvre prisgrænser og afladetimer";
  if (!report) return panel(title, empty("Forbindelsen til P90-arkivet er utilgængelig."));
  if (!report.days.length) return panel(title, empty("Afventer første liveprognose."));
  const models = [["chronos-weather", "Chronos · Vejr"], ["chronos-de-restload", "Chronos · Tysk restlast"]];
  const bounds = [["raw", "Oprindelig"], ["recalibrated", "Genkalibreret"]];
  const timeRange = (start, width) => {
    const t = Date.parse(start);
    return axisHour.format(t) + "–" + axisHour.format(t + width * 3600000);
  };
  const alarm = v => fmt(v) + (v >= report.threshold_ore_kwh ? " · varsel" : "");
  const dates = selectControl("Leveringsdøgn", report.days.map(d => [d.day, day(d.day)]), report.days[0].day);
  const controls = el("div", null, "filters");
  controls.append(dates.wrap);
  const delivery = el("div");
  function drawDay() {
    const d = report.days.find(row => row.day === dates.select.value);
    const actual = v => d.scored ? fmt(v) : "Afventer";
    const rows = [], windows = [], all = [];
    for (const [id, label] of models) {
      const m = d.models[id];
      windows.push([label, m.discharge_start ? timeRange(m.discharge_start, 2) : "Ingen afladning",
        m.window_mean ? alarm(m.window_mean.raw) : "—", m.window_mean ? alarm(m.window_mean.recalibrated) : "—",
        m.discharge_start ? actual(m.actual_window) : "—"]);
      for (const h of m.hours) {
        const row = [label, timeRange(h.start, 1), alarm(h.raw), alarm(h.recalibrated), actual(h.actual)];
        all.push([...row, h.discharge ? "Ja" : "—"]);
        if (h.discharge) rows.push(row);
      }
      if (!m.discharge_start) rows.push([label, "Ingen afladning", "—", "—", "—"]);
    }
    const labels = ["Model", "Dansk tid", "Oprindelig P90", "Genkalibreret P90", "Officiel pris"];
    const selected = el("details");
    selected.append(el("summary", "Prisgrænser time for time under afladning"), table(labels, rows));
    const more = el("details");
    more.append(el("summary", "Vis alle timer og begge prisgrænser"), table([...labels, "Valgt til afladning"], all));
    delivery.replaceChildren(meta("Registreret " + when(d.issued_at) + " · Spotpris i øre/kWh · " +
      (d.scored ? "Evalueret med officielle priser" : "Afventer officielle priser")),
      table(["Model", "Valgt afladevindue", "Oprindelig P90, snit", "Genkalibreret P90, snit", "Officielt snit"], windows), selected, more);
  }
  dates.select.addEventListener("change", drawDay);
  drawDay();
  const result = panel(title, meta("Liveprognoser to døgn frem. Begge grænser vurderes på modellens samme batteriplan. " +
    "Varsel ved mindst " + fmt(report.threshold_ore_kwh) + " øre/kWh."), controls, delivery,
    el("h3", "Hvor ofte ramte varslerne?"),
    meta(report.scored + " evaluerede døgn · " + (report.issued - report.scored) + " afventer officielle priser."));
  if (!report.scored) {
    result.append(empty("Træffere og falske alarmer vises, når den første udstedelse har fået officielle priser."));
    return result;
  }
  const scope = selectControl("Sammenlign", [["discharge_hours", "Valgte afladetimer"], ["window", "Totimersvinduer (gennemsnit)"],
    ["hourly", "Alle timer"]], "discharge_hours");
  const filters = el("div", null, "filters");
  filters.append(scope.wrap);
  const scores = el("div");
  function drawScores() {
    const rows = [];
    for (const [id, label] of models) for (const [k, name] of bounds) {
      const c = report.totals[id][scope.select.value][k];
      const alarms = c.hits + c.false_alarms;
      rows.push([label, name, c.expensive ? c.hits + " af " + c.expensive : "Ingen dyre", c.misses, c.false_alarms,
        alarms ? pct(c.false_alarms / alarms) + " (" + c.false_alarms + " af " + alarms + ")" : "Ingen varsler"]);
    }
    scores.replaceChildren(table(["Model", "Prisgrænse", "Fanget af de dyre", "Overset", "Falske alarmer", "Falske blandt varsler"], rows));
  }
  scope.select.addEventListener("change", drawScores);
  drawScores();
  result.append(filters, scores, meta("En falsk alarm betyder, at grænsen varslede dyrt, og den officielle pris endte under tærsklen."));
  return result;
}

async function overview() {
  const [run, prices, status, spikeRows, p90] = await Promise.all([
    api("forecast", {}, true), api("prices/actual"), api("health"),
    api("spike-warnings", { limit: 90 }).catch(() => null),
    api("p90-comparison").catch(() => null),
  ]);
  const curves = run ? await api("forecast/series", { forecast_id: run.id }, true).catch(() => null) : null;
  const graph = chartPanel(run, { overviewModels: curves?.series.filter(row => row.model_id !== run.model_id) || [] });
  if (run && !curves) graph.append(meta("De øvrige modelkurver er midlertidigt utilgængelige."));
  const now = Date.now();
  const current = prices.rows.find(row => Date.parse(row.start) <= now && now < Date.parse(row.end) && row.eur_mwh != null);
  const cheap = run?.summary?.cheapest_day;
  const expensive = run?.summary?.most_expensive_day;
  const kpis = el("div", null, "kpis");
  kpis.append(kpi("Spotpris nu", current?.dkk_kwh, "DKK/kWh", current ? "Officiel · " + when(current.start) : "Mangler officiel pris", "good"),
    kpi("Billigste døgn", cheap?.average_eur_mwh, "EUR/MWh", day(cheap?.day), "good"),
    kpi("Dyreste døgn", expensive?.average_eur_mwh, "EUR/MWh", day(expensive?.day), "costly"));
  const windowGrid = el("div", null, "grid");
  windowGrid.append(windows("Billige opladningsvinduer", run?.summary?.charge_windows || []),
    windows("Dyre salgsvinduer", run?.summary?.sale_windows || []));
  const sources = status.jobs.filter(j => j.job === "bootstrap" || j.job.startsWith("energinet") || j.job === "open-meteo");
  const dataPanel = panel("Dataopdatering", sources.length ? table(["Kilde / job", "Status", "Seneste succes"], sources.map(j => [
    j.job, stateName(j.state), when(j.last_success),
  ])) : empty("Workerens første datajob er endnu ikke registreret."));
  return [heading(routeNames.oversigt, updateMeta(run), status.worker), kpis, graph, p90Panel(p90), spikePanel(spikeRows), windowGrid, dataPanel];
}
async function forecastView() {
  const [run, models] = await Promise.all([api("forecast", {}, true), api("models")]);
  const controls = el("div", null, "filters");
  const alternatives = [...new Set(models.rows.map(row => row.model_id))].filter(id => id !== run?.model_id);
  const compare = selectControl("Sammenlign med", [["", "Vælg model"], ...alternatives.map(id => [id, modelName(id)])]);
  const archiveLink = el("a", "Sammenlign tidligere prognoser");
  archiveLink.href = "#praecision";
  controls.append(compare.wrap, archiveLink);
  const graphWrap = el("div");
  graphWrap.append(chartPanel(run));
  compare.select.addEventListener("change", async () => {
    const choice = compare.select.value;
    try {
      const alternate = choice ? await api("forecast", { model: choice }, true) : null;
      if (compare.select.value === choice) {
        graphWrap.replaceChildren(chartPanel(run, { alternate }));
        if (choice) graphWrap.append(meta(alternate ? updateMeta(alternate) : "Denne model har endnu ingen arkiveret prognose."));
      }
    } catch (error) { graphWrap.append(el("p", error.message, "error")); }
  });
  const pairs = run?.summary?.day_comparisons ?? [];
  const probabilities = panel("Sandsynlighed for billigere døgn",
    pairs.length ? table(["Døgn A", "Døgn B", "P(A billigere)", "Grundlag"], pairs.map(pair => [
      day(pair.a), day(pair.b), pct(pair.p_a_cheaper),
      pair.method === "official_prices" ? "Officielle priser" : pair.n + " historiske fejlforløb",
    ])) : empty("For få sammenlignelige fejlforløb eller komplette døgn."));
  const detail = panel("Timepriser", run ? table(["Start", "Status", "EUR/MWh", "DKK/kWh", "P10", "P50", "P90", "Ugeniveau", "Sæsonniveau", "Manglende input"],
    run.points.map(row => [when(row.start), ({ official: "Officiel", predicted: "Prognose", missing: "Mangler" })[row.status],
      fmt(row.eur_mwh), fmt(row.dkk_kwh), fmt(row.p10), fmt(row.p50), fmt(row.p90), levelName(row.weekly_level),
      levelName(row.seasonal_level), row.quality.missing_features?.length || "—"])) : empty("Afventer prognose."));
  if (run?.points.some(row => row.quality.interval === "failed_holdout_coverage")) {
    detail.insertBefore(meta("Usikkerhedsbånd vises for de horisonter, der bestod testen af empirisk dækning."), detail.children[1]);
  }
  return [heading(routeNames.prognose, updateMeta(run)), controls, graphWrap, dailyPanel(run), probabilities, detail];
}

function batteryComparison(initial) {
  const section = panel("Batterisammenligning · DK1");
  const horizon = selectControl("Batteriplanens horisont", [["", "Sidste fælles prognose"],
    ...[1, 2, 3, 5, 7].map(n => [String(n), n + " døgn før levering"])]);
  const filters = el("div", null, "filters");
  filters.append(horizon.wrap);
  const results = el("div");
  results.append(batteryResult(initial));
  section.append(filters, results);
  let request = 0;
  horizon.select.addEventListener("change", async () => {
    const id = ++request;
    results.replaceChildren(meta("Henter batteriplaner…"));
    try {
      const report = await api("forecast/battery", { days: 7, lead_day: horizon.select.value });
      if (id === request) results.replaceChildren(batteryResult(report));
    } catch (error) {
      if (id === request) results.replaceChildren(el("p", error.message, "error"));
    }
  });
  return section;
}

function batteryResult(report) {
  const section = el("div");
  if (!report) {
    section.append(empty("Batterisammenligningen er endnu ikke tilgængelig."));
    return section;
  }
  const ore = value => value == null ? "—" : fmt(value * report.eur_dkk / 10);
  section.append(meta("To timers opladning efterfulgt af to timers afladning. Spotværdi før tariffer og batteritab."));
  if (report.lead_day) {
    section.append(meta("Nærmeste kørsel til " + report.lead_day * 24 + " timer før dansk midnat ved leveringsdøgnets start. " +
      "Vinduet er ±3 timer. Dækning og rangering omfatter leveringsdøgn til og med i dag siden arkivstart, inden for de seneste syv dage."));
    section.append(table(["Model", "Forventede døgn", "Med plan", "Mangler plan", "Evalueret"],
      report.coverage.map(row => [modelName(row.model_id), row.expected, row.delivered, row.expected - row.delivered, row.evaluated])));
  } else section.append(meta("Sidste fælles kørsel, hvor hele døgnet var prognose."));
  section.append(meta(report.scored_days + " evaluerede døgn med fælles prisgrundlag. Alle tal i øre/kWh."));
  if (report.ranking.length) {
    section.append(table(["Model", "Spotspænd", "Tab mod bedste valg", "Fejl over hele døgnet (MAE)", "Tab ved valg af pristop"],
      report.ranking.map(row => [modelName(row.model_id), ore(row.realized_spread), ore(row.missed_spread),
        ore(row.mae), ore(row.peak_miss)])));
  }
  if (!report.days.length) {
    section.append(empty(report.lead_day ? "Afventer første afsluttede udstedelsesvindue for denne horisont." :
      "Afventer et helt DK1-døgn med prognoser fra alle seks modeller."));
    return section;
  }
  const initial = report.days.find(row => row.status === "scored") || report.days[report.days.length - 1];
  const date = selectControl("Leveringsdøgn", report.days.map(row => [row.day, day(row.day)]), initial.day);
  const filters = el("div", null, "filters");
  filters.append(date.wrap);
  const detail = el("div");
  const localHour = new Intl.DateTimeFormat("da-DK", {
    hour: "2-digit", minute: "2-digit", timeZone: "Europe/Copenhagen", timeZoneName: "short",
  });
  const interval = window => window ?
    localHour.format(new Date(window.start)) + " – " + localHour.format(new Date(window.end)) : "Ingen";
  function showDay() {
    const row = report.days.find(item => item.day === date.select.value);
    const status = {
      pending: "Afventer et komplet sæt matchede spotpriser",
      scored: "Evalueret med officielle spotpriser",
      different_actuals: "Forskellige officielle prisrevisioner. Døgnet indgår ikke i rangeringen",
      missing_plans: "Mangler plan fra " + (row.missing_models || []).map(modelName).join(", "),
      missing_cycle: "Ingen prognosekørsel i udstedelsesvinduet",
    }[row.status];
    detail.replaceChildren(meta((row.issued_at ? "Kørsel " + when(row.issued_at) + " · " : "") + status));
    if (row.models.length) detail.append(
      table(["Model", "Opladning", "Afladning", "Forventet pristop", "Forventet spænd", "Målt spænd",
        "Bedst muligt", "Døgnets MAE"], row.models.map(pick => [
        modelName(pick.model_id), interval(pick.charge), interval(pick.discharge), interval(pick.peak),
        ore(pick.expected_spread), ore(pick.realized_spread), ore(pick.ideal_spread), ore(pick.mae),
      ])));
  }
  date.select.addEventListener("change", showDay);
  showDay();
  section.append(filters, detail);
  return section;
}

async function accuracyView() {
  const [registry, battery] = await Promise.all([
    api("models"),
    api("forecast/battery", { days: 7 }, true),
  ]);
  const controls = el("div", null, "filters");
  const model = selectControl("Model", [["", "Alle modeller"], ...[...new Set(registry.rows.map(row => row.model_id))].map(id => [id, modelName(id)])]);
  const lead = selectControl("Prognosehorisont", [["", "Alle horisonter"], ...[1, 2, 3, 5, 7].map(value => [String(value), value + " døgn før"] )]);
  const days = selectControl("Periode", [["30", "30 dage"], ["7", "7 dage"], ["90", "90 dage"]], "30");
  controls.append(model.wrap, lead.wrap, days.wrap);
  const results = el("div");
  let switchId = 0;
  async function load() {
    const id = ++switchId;
    try {
      const report = await api("forecast/accuracy", { days: days.select.value, model: model.select.value, lead_day: lead.select.value });
      if (id !== switchId) return;
      const rows = report.by_version;
      results.replaceChildren(panel("Fejl mod offentliggjorte priser", rows.length ?
        table(["Modelversion", "Antal", "MAE", "RMSE", "Store fejl", "P10–P90-dækning"], rows.map(row => [
          row.version, row.n, fmt(row.mae), fmt(row.rmse), row.large_errors, pct(row.p10_p90_coverage),
        ])) : empty("Der er endnu ingen matchede prognoser for valget.")));
      if (report.daily) {
        const d = report.daily;
        results.append(panel("Døgnrangering", table(["Billigste døgn", "Dyreste døgn", "Rangering", "Brier-score", "Komplette forløb"],
          [[pct(d.cheapest_hit_rate), pct(d.most_expensive_hit_rate), pct(d.rank_accuracy), fmt(d.pair_brier), d.complete_runs]])));
      }
      if (report.timeline.length) results.append(panel("Daglige prognosefejl", table(["Døgn", "Version", "Antal", "MAE", "RMSE"],
        [...report.timeline].reverse().map(row => [day(row.day), row.version, row.n, fmt(row.mae), fmt(row.rmse)]))));
    } catch (error) { results.replaceChildren(el("p", error.message, "error")); }
  }
  [model.select, lead.select, days.select].forEach(node => node.addEventListener("change", load));
  await load();
  const history = panel("Prognosehistorik for en time");
  const form = el("form", null, "filters");
  // Form submission is handled in JavaScript. CSP prevents native submissions.
  const label = el("label", "Leveringstid (ISO 8601 med UTC-offset)");
  const input = el("input");
  input.placeholder = "2026-11-22T20:00:00Z";
  input.required = true;
  label.append(input);
  const button = el("button", "Vis historik");
  const rows = el("div");
  form.append(label, button);
  form.addEventListener("submit", async event => {
    event.preventDefault();
    try {
      const report = await api("forecast/history", { target: input.value.trim(), model: model.select.value, limit: 500 });
      rows.replaceChildren(report.rows.length ? table(["Prognose lavet", "Version", "Timer før", "EUR/MWh", "Faktisk", "Fejl", "Status"],
        report.rows.map(row => [when(row.created_at), row.model_version, fmt(row.lead_hours), fmt(row.eur_mwh),
          fmt(row.actual_eur_mwh), fmt(row.error), row.status])) : empty("Ingen prognose dækker dette tidspunkt."));
      if (report.lead_comparisons.length) {
        rows.prepend(panel("1, 2, 3, 5 og 7 døgn før", table(["Døgn før", "Modelversion", "Timer før", "Prognose", "Faktisk", "Fejl"],
          report.lead_comparisons.map(row => [row.lead_day, row.model_version, fmt(row.lead_hours), fmt(row.eur_mwh),
            fmt(row.actual_eur_mwh), fmt(row.error)]))));
      }
    } catch (error) { rows.replaceChildren(el("p", error.message, "error")); }
  });
  history.append(form, rows);
  return [heading(routeNames.praecision, "Fejl i EUR/MWh. Store fejl er mindst 100 EUR/MWh."),
    batteryComparison(battery), archiveComparison(registry), controls, results, history];
}

function analysisBlock(row) {
  const section = el("div");
  const answer = row.result;
  section.append(meta(row.model + " · " + (row.context.known_tomorrow ? "Næste døgn offentliggjort" : "Næste døgn mangler fuld officiel dækning")));
  section.append(el("p", answer.outlook));
  const groups = [["Billige perioder", answer.cheap_periods], ["Dyre perioder", answer.expensive_periods], ["Markedsfaktorer", answer.drivers], ["Risici", answer.risks]];
  for (const [title, items] of groups) {
    if (items?.length) section.append(el("h3", title), list(items));
  }
  section.append(meta("Usikkerhed · " + answer.uncertainty), meta("Siden sidst · " + answer.changes));
  const linked = row.context.events?.filter(event => answer.referenced_event_ids?.includes(event.id)) || [];
  for (const source of linked) {
    const p = meta("");
    p.append(safeLink("Kilde til hændelse " + source.id, source.url));
    section.append(p);
  }
  return section;
}

async function marketView() {
  const [analyses, events, indicators, registry] = await Promise.all([
    api("market/intelligence"), api("market/events"), api("market/indicators"), api("models"),
  ]);
  const recent = analyses.rows[0];
  const outlook = panel("Seneste 7-døgns analyse", recent ? analysisBlock(recent) : empty(
    analyses.enabled ? "Afventer en gyldig analyse efter offentliggørelse." : "OpenAI er ikke konfigureret. Kildelisten opdateres fortsat."));
  const historical = panel("Analysearkiv");
  for (const row of analyses.rows.slice(1)) {
    const details = el("details");
    details.append(el("summary", when(row.created_at)), analysisBlock(row));
    historical.append(details);
  }
  const news = panel("Nyheder og hændelser");
  const used = new Set();
  for (const event of events.rows) {
    if (!event.result.relevant || used.has(event.url)) continue;
    used.add(event.url);
    const article = el("article");
    const title = el("h3");
    title.append(safeLink(event.title, event.url));
    article.append(title, meta(when(event.published_at) + " · Hændelse " + event.id),
      el("p", event.result.source_claim), meta(event.result.evidence_quote ? "Kildeuddrag · " + event.result.evidence_quote : "Intet valideret citat i feedet"),
      el("p", "Modelvurdering · " + event.result.interpretation));
    news.append(article);
  }
  for (const item of events.news) {
    if (used.has(item.url)) continue;
    used.add(item.url);
    const article = el("article");
    article.append(safeLink(item.title, item.url), meta(item.published_at ? when(item.published_at) : "Publiceringstid mangler"));
    news.append(article);
  }
  if (!used.size) news.append(empty("Ingen relevante poster i de konfigurerede feeds."));
  const marketData = panel("Markedsindikatorer", indicators.rows.length ? table(["Indikator", "Område", "Værdi", "Periode", "Kilde"],
    indicators.rows.map(r => [r.name, r.area, r.unit === "fraction" ? pct(r.value) : fmt(r.value) + " " + r.unit, when(r.start), r.source])) :
    empty("Ingen tilgængelige markedsindikatorer."));
  const paired = registry.rows.find(row => row.evaluation.news_ablation)?.evaluation.news_ablation;
  const ablation = panel("Prognoser med og uden nyhedssignaler",
    paired?.without_mae != null ? table(["Status", "MAE uden nyheder", "MAE med nyheder"],
      [[paired.state === "improved" ? "Forbedring" : "Ingen forbedring", fmt(paired.without_mae), fmt(paired.with_mae)]]) :
      empty("For få tidsstemplede fortolkninger til et parret resultat."));
  return [heading(routeNames.marked, recent ? when(recent.created_at) : null), outlook, marketData, ablation, news,
    ...(analyses.rows.length > 1 ? [historical] : [])];
}
async function systemView() {
  const [status, versions] = await Promise.all([api("health"), api("models")]);
  return [
    heading(routeNames.system, "Seneste heartbeat " + when(status.heartbeat?.now), status.worker),
    panel("Scheduler og datakilder", status.jobs.length ?
      table(["Job", "Status", "Seneste kørsel", "Seneste succes", "Detaljer"], status.jobs.map(row => [
        row.job, stateName(row.state), when(row.started_at), when(row.last_success), describeJob(row),
      ])) : empty("Ingen registrerede kørsler.")),
    panel("Modelversioner", versions.rows.length ? table(["Model", "Version", "Tidspunkt", "MAE, backtest", "Status"], versions.rows.map(row => [
      modelName(row.model_id), row.version, when(row.created_at), fmt(row.evaluation.mae),
      row.version === versions.champion ? "Valgt" : "Arkiveret",
    ])) : empty("Ingen modelversioner endnu.")),
  ];
}
const screens = { oversigt: overview, prognose: forecastView, praecision: accuracyView, marked: marketView, system: systemView };
async function navigate() {
  const active = ++viewId;
  const name = location.hash.slice(1);
  const route = Object.hasOwn(screens, name) ? name : "oversigt";
  if (resizeChart) resizeChart.disconnect();
  content.setAttribute("aria-busy", "true");
  content.replaceChildren(heading(routeNames[route]), empty("Henter data…"));
  document.querySelectorAll(".navigation a").forEach(link => {
    if (link.hash === "#" + route) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  try {
    const children = await screens[route]();
    if (active === viewId) content.replaceChildren(...children);
  } catch (error) {
    if (active === viewId) content.replaceChildren(heading(routeNames[route]), el("p", error.message, "empty error"));
  } finally {
    if (active === viewId) content.setAttribute("aria-busy", "false");
  }
}
window.addEventListener("hashchange", navigate);
navigate();
