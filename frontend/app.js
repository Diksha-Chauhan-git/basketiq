"use strict";
/* BasketIQ frontend: plain JS + Plotly, talks to the FastAPI backend under /api. */
const API = (window.BASKETIQ_API || "").replace(/\/$/, "") + "/api";
const COLORS = { rules: "#2a6f97", cf: "#e9a03b", segment: "#5a9e6f", popularity: "#9aa5b1" };
const LABELS = { rules: "Association rules", cf: "Item-based CF", segment: "Segment", popularity: "Popularity" };
const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const title = (s) => String(s).toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const num = (x, d = 0) => Number(x).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const CFG = { displayModeBar: false, responsive: true };
const LAY = (o = {}) => ({ margin: { l: 50, r: 15, t: 36, b: 40 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
  font: { family: "system-ui, sans-serif", size: 12, color: getComputedStyle(document.body).color }, ...o });
const plot = (id, data, layout) => Plotly.newPlot(id, data, LAY(layout), CFG);

async function api(path, opts) {
  const r = await fetch(API + path, opts);
  if (!r.ok) {
    let d = r.statusText;
    try { d = (await r.json()).detail || d; } catch (_) { /* ignore */ }
    throw new Error(typeof d === "string" ? d : JSON.stringify(d));
  }
  return r.json();
}
function showError(e) { const el = $("#error"); el.textContent = "Something went wrong: " + e.message; el.hidden = false; }
const guard = (fn) => async (...a) => { try { $("#error").hidden = true; await fn(...a); } catch (e) { console.error(e); showError(e); } };

/** cols: [{h, n?, f(row) -> html}] ; every value passed through f must already be escaped */
function table(cols, rows) {
  const head = cols.map((c) => `<th class="${c.n ? "n" : ""}">${esc(c.h)}</th>`).join("");
  const body = rows.map((r) => "<tr>" + cols.map((c) => `<td class="${c.n ? "n" : ""}">${c.f(r)}</td>`).join("") + "</tr>").join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}
const tiles = (arr) => arr.map(([v, l]) => `<div class="tile"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join("");

/* ---------------------------------------------------------------- state & tabs */
let META = null;
const state = { cart: [], loaded: {} };
const loaders = {};

document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + b.dataset.tab));
  const t = b.dataset.tab;
  if (!state.loaded[t] && loaders[t]) { state.loaded[t] = true; guard(loaders[t])(); }
  else window.dispatchEvent(new Event("resize"));     // let Plotly re-measure after the tab becomes visible
}));

/* ---------------------------------------------------------------- cart */
function renderChips() {
  $("#chips").innerHTML = state.cart.map((p) =>
    `<span class="chip">${esc(title(p.description))}<button aria-label="Remove" data-code="${esc(p.code)}">×</button></span>`).join("");
  $("#chips").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => {
    state.cart = state.cart.filter((p) => p.code !== b.dataset.code); renderChips(); recommend();
  }));
}
function weights() { const w = {}; for (const c of META.components) w[c] = parseFloat($("#w-" + c).value); return w; }

const recommend = guard(async () => {
  const body = { cart: state.cart.map((p) => p.code), segment: $("#segment").value || null,
                 method: $("#method").value, k: parseInt($("#k").value, 10), weights: weights() };
  const res = await api("/recommend", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const recs = res.recommendations;
  $("#rec-note").textContent = state.cart.length ? "" : "Add products (or load the example) to personalise. Showing overall best-sellers.";
  if (!recs.length) { $("#rec-table").innerHTML = "<p>No recommendations found for this cart.</p>"; Plotly.purge("rec-chart"); return; }
  const max = Math.max(...recs.map((r) => r.score)) || 1;
  $("#rec-table").innerHTML = table([
    { h: "#", f: (r) => r.rank },
    { h: "Recommended product", f: (r) => `<b>${esc(title(r.description))}</b>` },
    { h: "Score", f: (r) => `<span class="bar" style="width:${Math.round((r.score / max) * 70)}px"></span>${r.score.toFixed(2)}` },
    { h: "Why", f: (r) => `<span class="why">${esc(r.why)}</span>` },
  ], recs);
  if (res.method === "hybrid") {
    const tot = Object.values(res.weights).reduce((a, b) => a + b, 0) || 1;
    const names = recs.map((r) => title(r.description));
    plot("rec-chart", META.components.map((c) => ({ type: "bar", orientation: "h", name: LABELS[c], y: names,
      x: recs.map((r) => (r[c + "_signal"] * res.weights[c]) / tot), marker: { color: COLORS[c] } })),
      { barmode: "stack", height: 70 + 32 * recs.length, title: { text: "What drives each recommendation", font: { size: 14 } },
        yaxis: { autorange: "reversed" }, margin: { l: 190, r: 10, t: 40, b: 30 }, legend: { orientation: "h", y: 1.18 } });
  } else Plotly.purge("rec-chart");
});

function addToCart(p) {
  if (!state.cart.some((x) => x.code === p.code)) state.cart.push({ code: p.code, description: p.description });
  renderChips(); recommend();
}
const search = debounce(guard(async () => {
  const q = $("#q").value.trim();
  const list = await api("/products?limit=10&q=" + encodeURIComponent(q));
  const ul = $("#sugg");
  ul.innerHTML = list.map((p) => `<li data-code="${esc(p.code)}" data-desc="${esc(p.description)}"><span>${esc(title(p.description))}</span><small>${esc(p.code)}</small></li>`).join("");
  ul.hidden = !list.length;
}), 200);

async function initCart() {
  META = await api("/meta");
  const b = $("#banner");
  if (META.meta.data_source === "synthetic") {
    b.hidden = false;
    b.innerHTML = "<b>Demo data is SYNTHETIC.</b> These artifacts were generated for development and testing, not from real shoppers. Run the pipeline on the UCI Online Retail II file and redeploy to show real results.";
  }
  META.segments.forEach((s) => $("#segment").insertAdjacentHTML("beforeend", `<option value="${esc(s)}">${esc(s)}</option>`));
  $("#weights").innerHTML = META.components.map((c) =>
    `<label for="w-${c}">${LABELS[c]}: <b id="wv-${c}">${(META.tuned_weights[c] ?? 0).toFixed(2)}</b></label>
     <input id="w-${c}" type="range" min="0" max="1" step="0.05" value="${META.tuned_weights[c] ?? 0}">`).join("");
  META.components.forEach((c) => $("#w-" + c).addEventListener("input", () => { $("#wv-" + c).textContent = (+$("#w-" + c).value).toFixed(2); recommend(); }));
  $("#q").addEventListener("input", search);
  $("#q").addEventListener("focus", search);
  $("#sugg").addEventListener("click", (e) => {
    const li = e.target.closest("li"); if (!li) return;
    addToCart({ code: li.dataset.code, description: li.dataset.desc });
    $("#q").value = ""; $("#sugg").hidden = true;
  });
  document.addEventListener("click", (e) => { if (!e.target.closest(".search")) $("#sugg").hidden = true; });
  $("#example").addEventListener("click", guard(async () => { state.cart = await api("/example-cart"); renderChips(); recommend(); }));
  ["#segment", "#method"].forEach((s) => $(s).addEventListener("change", recommend));
  $("#k").addEventListener("input", () => { $("#kval").textContent = $("#k").value; recommend(); });
  recommend();
}

/* ---------------------------------------------------------------- rules */
loaders.rules = async function () {
  const run = guard(async () => {
    const qs = new URLSearchParams({ min_support: $("#r-sup").value / 100, min_confidence: $("#r-conf").value / 100,
      min_lift: $("#r-lift").value, significant: $("#r-sig").checked, limit: 300 });
    const d = await api("/rules?" + qs);
    $("#r-count").innerHTML = `<b>${num(d.total)}</b> of ${num(d.total_all)} rules match (showing the top ${num(d.rules.length)})`;
    const lab = (r) => r.antecedents.map((a) => title(a.description)).join(" + ") + " → " + title(r.consequent.description);
    plot("r-scatter", [{ type: "scatter", mode: "markers", x: d.rules.map((r) => r.support), y: d.rules.map((r) => r.confidence),
      text: d.rules.map(lab), hovertemplate: "%{text}<br>support %{x:.3f}, confidence %{y:.2f}<extra></extra>",
      marker: { color: d.rules.map((r) => r.lift), colorscale: "Viridis", size: 8, colorbar: { title: "Lift" } } }],
      { title: { text: "Support vs confidence (colour = lift)", font: { size: 14 } }, xaxis: { title: "Support" }, yaxis: { title: "Confidence" } });
    const pos = Object.fromEntries(d.network.nodes.map((n) => [n.code, n])); const ex = [], ey = [];
    d.network.edges.forEach((e) => { ex.push(pos[e.source].x, pos[e.target].x, null); ey.push(pos[e.source].y, pos[e.target].y, null); });
    plot("r-network", [
      { type: "scatter", mode: "lines", x: ex, y: ey, line: { width: 1, color: "#b8c2cc" }, hoverinfo: "none" },
      { type: "scatter", mode: "markers", x: d.network.nodes.map((n) => n.x), y: d.network.nodes.map((n) => n.y),
        text: d.network.nodes.map((n) => title(n.description)), hoverinfo: "text",
        marker: { size: d.network.nodes.map((n) => 10 + 3 * n.degree), color: "#2a6f97", line: { width: 1, color: "#fff" } } }],
      { title: { text: "Product network (top 40 rules by lift)", font: { size: 14 } }, showlegend: false,
        xaxis: { visible: false }, yaxis: { visible: false } });
    $("#r-table").innerHTML = table([
      { h: "If a customer buys", f: (r) => esc(r.antecedents.map((a) => title(a.description)).join(" + ")) },
      { h: "Recommend", f: (r) => `<b>${esc(title(r.consequent.description))}</b>` },
      { h: "Support %", n: 1, f: (r) => (r.support * 100).toFixed(2) }, { h: "Confidence %", n: 1, f: (r) => (r.confidence * 100).toFixed(1) },
      { h: "Lift", n: 1, f: (r) => r.lift.toFixed(2) }, { h: "Leverage", n: 1, f: (r) => r.leverage.toFixed(4) },
      { h: "q-value", n: 1, f: (r) => r.q_value.toExponential(1) }], d.rules.slice(0, 100));
  });
  ["#r-sup", "#r-conf", "#r-lift", "#r-sig"].forEach((s) => $(s).addEventListener("change", run));
  await run();
};

/* ---------------------------------------------------------------- segments */
loaders.segments = async function () {
  const d = await api("/segments");
  const kw = d.info.kruskal;
  $("#s-tiles").innerHTML = tiles([[d.info.k, "Segments (k)"], [d.info.silhouette.toFixed(2), "Silhouette score"],
    ...(kw ? [[kw.p < 0.001 ? "< 0.001" : kw.p.toFixed(3), "Kruskal-Wallis p (spend differs)"]] : [])]);
  const segs = [...new Set(d.points.map((p) => p.segment))];
  plot("s-scatter", segs.map((s) => { const pts = d.points.filter((p) => p.segment === s);
    return { type: "scatter", mode: "markers", name: s, x: pts.map((p) => p.pc1), y: pts.map((p) => p.pc2), opacity: 0.6, marker: { size: 6 },
      text: pts.map((p) => `Recency ${p.recency}d · ${p.frequency} orders · ${num(p.monetary)} spent`), hovertemplate: "%{text}<extra>" + s + "</extra>" }; }),
    { title: { text: "Customers in PCA space", font: { size: 14 } }, xaxis: { title: `PC1 (${pct(d.info.pca_explained[0], 0)} var)` }, yaxis: { title: `PC2 (${pct(d.info.pca_explained[1], 0)} var)` } });
  $("#s-profile").innerHTML = table([
    { h: "Segment", f: (r) => `<b>${esc(r.segment)}</b>` }, { h: "Customers", n: 1, f: (r) => num(r.customers) },
    { h: "Avg recency (days)", n: 1, f: (r) => num(r.avg_recency_days) }, { h: "Avg orders", n: 1, f: (r) => num(r.avg_orders, 1) },
    { h: "Avg revenue", n: 1, f: (r) => num(r.avg_revenue) }, { h: "% customers", n: 1, f: (r) => (r.customer_share * 100).toFixed(1) },
    { h: "% revenue", n: 1, f: (r) => (r.revenue_share * 100).toFixed(1) }], d.profile);
  const sel = $("#s-select");
  sel.innerHTML = d.profile.map((r) => `<option>${esc(r.segment)}</option>`).join("");
  const top = guard(async () => {
    const t = await api(`/segments/${encodeURIComponent(sel.value)}/top-products`);
    $("#s-top").innerHTML = table([{ h: "Product", f: (r) => `<b>${esc(title(r.description))}</b>` },
      { h: "% of segment buying", n: 1, f: (r) => (r.segment_share * 100).toFixed(1) }, { h: "% of all customers", n: 1, f: (r) => (r.overall_share * 100).toFixed(1) },
      { h: "Over-index (×)", n: 1, f: (r) => r.over_index.toFixed(1) }], t);
  });
  sel.addEventListener("change", top); await top();
};

/* ---------------------------------------------------------------- evaluation */
loaders.eval = async function () {
  const [ev, seg] = await Promise.all([api("/evaluation"), api("/segments")]);
  $("#e-protocol").textContent = `Time-based split (train ≤ ${ev.split.train_end}, valid ≤ ${ev.split.valid_end}, test after). For each of ${num(ev.n_test_cases)} held-out test baskets one product is hidden; a method scores a hit if it ranks the hidden product in its top-K. Ties count against the method.`;
  const names = Object.keys(ev.methods), M = ev.methods;
  $("#e-table").innerHTML = table([{ h: "Method", f: (n) => `<b>${esc(n)}</b>` },
    { h: "HitRate@5", n: 1, f: (n) => M[n]["@5"].hit_rate.toFixed(3) }, { h: "HitRate@10", n: 1, f: (n) => M[n]["@10"].hit_rate.toFixed(3) },
    { h: "95% CI @10", n: 1, f: (n) => `${M[n]["@10"].ci_lo.toFixed(3)} – ${M[n]["@10"].ci_hi.toFixed(3)}` },
    { h: "Precision@10", n: 1, f: (n) => M[n]["@10"].precision.toFixed(3) }, { h: "NDCG@10", n: 1, f: (n) => M[n]["@10"].ndcg.toFixed(3) },
    { h: "Coverage@10", n: 1, f: (n) => M[n]["coverage@10"].toFixed(2) }], names);
  plot("e-chart", [
    { type: "bar", name: "HitRate@5", x: names, y: names.map((n) => M[n]["@5"].hit_rate), marker: { color: "#9aa5b1" } },
    { type: "bar", name: "HitRate@10", x: names, y: names.map((n) => M[n]["@10"].hit_rate), marker: { color: "#2a6f97" },
      error_y: { type: "data", symmetric: false, array: names.map((n) => M[n]["@10"].ci_hi - M[n]["@10"].hit_rate), arrayminus: names.map((n) => M[n]["@10"].hit_rate - M[n]["@10"].ci_lo) } }],
    { barmode: "group", yaxis: { title: "Hit rate" }, legend: { orientation: "h", y: 1.12 } });
  const mc = ev.mcnemar_hybrid_vs_popularity, w = ev.best_weights;
  $("#e-text").innerHTML = `<b>Paired significance (exact McNemar, K=10):</b> tuned hybrid vs popularity. Hybrid alone hit in <b>${num(mc.hybrid_only)}</b> baskets, baseline alone in <b>${num(mc.baseline_only)}</b>; p = ${mc.p_value < 0.001 ? "< 0.001" : mc.p_value.toFixed(3)}.<br>Rules produced a candidate for <b>${pct(ev.rule_coverage)}</b> of test carts. Tuned weights: ${Object.keys(w).map((c) => `${LABELS[c]} ${w[c].toFixed(1)}`).join(", ")}.`;
  const dg = seg.diagnostics;
  plot("e-diag", [{ type: "scatter", mode: "lines+markers", name: "Inertia", x: dg.map((r) => r.k), y: dg.map((r) => r.inertia) },
    { type: "scatter", mode: "lines+markers", name: "Silhouette", x: dg.map((r) => r.k), y: dg.map((r) => r.silhouette), yaxis: "y2" }],
    { title: { text: "Choosing k: elbow & silhouette", font: { size: 14 } }, xaxis: { title: "k" }, yaxis: { title: "Inertia" },
      yaxis2: { title: "Silhouette", overlaying: "y", side: "right" }, legend: { orientation: "h", y: 1.2 } });
};

/* ---------------------------------------------------------------- impact */
loaders.impact = async function () {
  const run = guard(async () => {
    $("#i-acc-v").textContent = $("#i-acc").value + "%"; $("#i-conf-v").textContent = $("#i-conf").value + "%"; $("#i-top-v").textContent = $("#i-top").value;
    const d = await api(`/impact?accept=${$("#i-acc").value / 100}&min_confidence=${$("#i-conf").value / 100}&top=${$("#i-top").value}`);
    $("#i-tiles").innerHTML = tiles([[num(d.total_uplift), "Estimated monthly uplift (these bundles)"], [pct(d.share_of_revenue), "Share of average monthly revenue"]]);
    if (!d.bundles.length) { $("#i-table").innerHTML = "<p>No bundles pass these filters.</p>"; Plotly.purge("i-chart"); return; }
    const lab = (b) => title(b.antecedent.description) + " → " + title(b.consequent.description);
    const rows = [...d.bundles].reverse();
    plot("i-chart", [{ type: "bar", orientation: "h", x: rows.map((b) => b.uplift), y: rows.map(lab), marker: { color: "#2a6f97" } }],
      { height: 80 + 30 * rows.length, margin: { l: 330, r: 15, t: 20, b: 40 }, xaxis: { title: "Estimated monthly uplift" } });
    $("#i-table").innerHTML = table([{ h: "Bundle", f: (b) => `<b>${esc(lab(b))}</b>` }, { h: "Confidence %", n: 1, f: (b) => (b.confidence * 100).toFixed(1) },
      { h: "Lift", n: 1, f: (b) => b.lift.toFixed(1) }, { h: "Baskets with A / month", n: 1, f: (b) => num(b.baskets_per_month, 1) },
      { h: "…without B", n: 1, f: (b) => num(b.without_b, 1) }, { h: "Est. uplift / month", n: 1, f: (b) => num(b.uplift, 1) }], d.bundles);
  });
  ["#i-acc", "#i-conf", "#i-top"].forEach((s) => $(s).addEventListener("input", debounce(run, 150)));
  await run();
};

/* ---------------------------------------------------------------- data & eda */
loaders.data = async function () {
  const d = await api("/eda"), S = d.summary;
  $("#d-tiles").innerHTML = tiles([[num(S.invoices), "Baskets"], [num(S.customers), "Customers"], [num(S.products), "Products"],
    [S.basket_size_mean.toFixed(1), `Avg basket size (median ${S.basket_size_median})`], [num(S.total_revenue), "Total revenue"]]);
  $("#d-log").innerHTML = table([{ h: "Step", f: (r) => esc(r.step) }, { h: "Rows before", n: 1, f: (r) => num(r.rows_before) },
    { h: "Rows after", n: 1, f: (r) => num(r.rows_after) }, { h: "Removed", n: 1, f: (r) => num(r.removed) }, { h: "Note", f: (r) => esc(r.note) }], d.cleaning_log);
  plot("d-monthly", [{ type: "scatter", mode: "lines+markers", x: d.monthly.map((m) => m.month), y: d.monthly.map((m) => m.revenue), line: { color: "#2a6f97" } }],
    { title: { text: "Monthly revenue", font: { size: 14 } } });
  const sizes = Object.keys(d.basket_size_hist).map(Number).sort((a, b) => a - b);
  plot("d-basket", [{ type: "bar", x: sizes, y: sizes.map((s) => d.basket_size_hist[s]), marker: { color: "#2a6f97" } }],
    { title: { text: "Basket-size distribution", font: { size: 14 } }, xaxis: { title: "Distinct products (40 = 40+)" } });
  const tp = [...d.top_products].reverse();
  plot("d-top", [{ type: "bar", orientation: "h", x: tp.map((p) => p.baskets), y: tp.map((p) => title(p.description)), marker: { color: "#2a6f97" } }],
    { title: { text: "Top 15 products by baskets", font: { size: 14 } }, margin: { l: 220, r: 15, t: 40, b: 40 } });
  const ct = Object.entries(d.top_countries).reverse();
  plot("d-country", [{ type: "bar", orientation: "h", x: ct.map((c) => c[1]), y: ct.map((c) => c[0]), marker: { color: "#2a6f97" } }],
    { title: { text: "Revenue by country (top 8)", font: { size: 14 } }, margin: { l: 130, r: 15, t: 40, b: 40 } });
  $("#d-note").textContent = `Long tail: ${num(S.products_for_80pct_of_baskets)} of ${num(S.products)} products account for 80% of product appearances in baskets. Basket-product matrix density: ${(S.matrix_density * 100).toFixed(2)}%.`;
};

guard(initCart)();
