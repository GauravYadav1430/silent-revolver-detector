const state = {
  overview: null,
  strategy: "gradient_boosting",
  budget: 100,
  charts: {},
};

const fmtNum = (n) => (n === null || n === undefined ? "—" : Number(n).toLocaleString("en-US", { maximumFractionDigits: 0 }));
const fmtMoney = (n) => (n === null || n === undefined ? "—" : "NT$ " + Number(n).toLocaleString("en-US", { maximumFractionDigits: 0 }));
const fmtPct = (n) => (n === null || n === undefined ? "N/A" : (Number(n) * 100).toFixed(1) + "%");

async function getJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || res.statusText);
  return res.json();
}

async function init() {
  setupTabs();
  setupControls();
  setupCalculator();

  try {
    const h = await getJSON("/api/health");
    document.getElementById("api-dot").className = "h-2 w-2 rounded-full bg-emerald-400";
    document.getElementById("api-text").textContent = `API Live (${h.models_loaded.length} Models)`;

    state.overview = await getJSON("/api/overview");
    renderFlawBanner();
    renderCharts();
    renderLeaderboard();
    await loadAlerts();
    await loadClient(state.overview.split_summary.featured_silent_revolver_id);
    await runCalculator();
  } catch (err) {
    document.getElementById("api-dot").className = "h-2 w-2 rounded-full bg-rose-500";
    document.getElementById("api-text").textContent = "API Offline";
    console.error(err);
  }
}

function setupTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const t = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ["alerts", "client", "calculator"].forEach((id) => {
        document.getElementById(`tab-${id}`).classList.toggle("hidden", id !== t);
      });
    });
  });
}

function setupControls() {
  document.getElementById("strategy-select").addEventListener("change", (e) => {
    state.strategy = e.target.value;
    loadAlerts();
  });

  document.querySelectorAll(".budget-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.budget = Number(btn.dataset.budget);
      document.querySelectorAll(".budget-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadAlerts();
    });
  });

  document.getElementById("client-load-btn").addEventListener("click", () => {
    loadClient(Number(document.getElementById("client-id-input").value));
  });

  document.getElementById("client-silent-btn").addEventListener("click", () => {
    const fid = state.overview.split_summary.featured_silent_revolver_id;
    document.getElementById("client-id-input").value = fid;
    loadClient(fid);
  });
}

function renderFlawBanner() {
  const f = state.overview.flaw_proof;
  document.getElementById("flaw-mult").textContent = `${f.risk_multiplier}x`;
  document.getElementById("flaw-safe-rate").textContent = fmtPct(f.high_util_safe_default_rate);
  document.getElementById("flaw-safe-n").textContent = `${fmtNum(f.high_util_safe_count)} accounts`;
  document.getElementById("flaw-silent-rate").textContent = fmtPct(f.silent_revolver_default_rate);
  document.getElementById("flaw-silent-n").textContent = `${fmtNum(f.silent_revolver_count)} accounts`;
}

async function loadAlerts() {
  const data = await getJSON(`/api/alerts?strategy=${state.strategy}&budget=${state.budget}&limit_rows=30`);
  const m = data.ml_summary;
  const b = data.baseline_summary;

  document.getElementById("kpi-ml-caught").textContent = `${m.defaulters_caught} / ${m.alerts_issued}`;
  document.getElementById("kpi-ml-sub").textContent = `Precision: ${fmtPct(m.precision)} | Lift: ${m.lift}x`;
  document.getElementById("kpi-base-caught").textContent = `${b.defaulters_caught} / ${b.alerts_issued}`;
  document.getElementById("kpi-base-sub").textContent = `Precision: ${fmtPct(b.precision)} | Lift: ${b.lift}x`;
  document.getElementById("kpi-silent").textContent = m.silent_revolvers_caught;
  document.getElementById("kpi-exposure").textContent = fmtMoney(m.exposure_protected);
  document.getElementById("kpi-base-exposure").textContent = `Baseline protects: ${fmtMoney(b.exposure_protected)}`;

  const renderRows = (rows, rankKey) =>
    rows
      .map((c) => {
        const isSilent = c.raw_utilization < 0.4 && c.delayed_months_6m >= 2;
        const outcome =
          c.actual_default === 1
            ? `<span class="badge-default rounded-full px-2 py-0.5 text-[11px] font-semibold">Defaulted</span>`
            : `<span class="badge-safe rounded-full px-2 py-0.5 text-[11px] font-semibold">No Default</span>`;
        const silentTag = isSilent ? `<span class="badge-silent ml-1 rounded px-1.5 py-0.5 text-[10px] font-bold">SILENT</span>` : "";
        return `
        <tr class="row-click" onclick="openClient(${c.id})">
          <td class="mono px-3 py-2 text-slate-400">#${c.ranks[rankKey]}</td>
          <td class="mono px-3 py-2 font-bold text-emerald-300">${c.id}${silentTag}</td>
          <td class="mono px-3 py-2 text-right">${fmtNum(c.bill_amt1)}</td>
          <td class="mono px-3 py-2 text-right ${c.raw_utilization < 0.4 ? "text-amber-300" : "text-slate-300"}">${fmtPct(c.raw_utilization)}</td>
          <td class="mono px-3 py-2 text-center">${c.delayed_months_6m}/6</td>
          <td class="mono px-3 py-2 text-right font-bold text-white">${fmtPct(c.scores.gradient_boosting)}</td>
          <td class="px-3 py-2">${outcome}</td>
        </tr>`;
      })
      .join("");

  document.getElementById("ml-tbody").innerHTML = renderRows(data.ml_top_rows, state.strategy);
  document.getElementById("base-tbody").innerHTML = renderRows(data.baseline_top_rows, "baseline");
}

window.openClient = async function (id) {
  document.getElementById("client-id-input").value = id;
  document.querySelector('.tab-btn[data-tab="client"]').click();
  await loadClient(id);
};

async function loadClient(clientId) {
  try {
    const c = await getJSON(`/api/client/${clientId}`);
    document.getElementById("client-badges").innerHTML = `
      <span class="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5">Age: <strong class="text-white">${c.age}</strong> (${c.sex})</span>
      <span class="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5">${c.education} &bull; ${c.marriage}</span>
      <span class="badge-silent rounded-lg px-3 py-1.5 font-bold">${c.behavior_group}</span>
    `;

    const kpis = [
      ["Credit Limit", fmtMoney(c.limit_bal), "text-white"],
      ["Current Bill", fmtMoney(c.bill_amt1), "text-sky-300"],
      ["Utilization", fmtPct(c.raw_utilization), "text-amber-300"],
      ["Delayed Months", `${c.delayed_months_6m} of 6 (Max ${c.max_delay_6m}m)`, "text-rose-300"],
      ["ML Rank vs Baseline", `#${c.ranks.gradient_boosting} vs #${c.ranks.baseline}`, "text-emerald-400"],
      ["Next-Month Actual", c.actual_default === 1 ? "DEFAULTED" : "NO DEFAULT", c.actual_default === 1 ? "text-emerald-400" : "text-rose-400"],
    ];
    document.getElementById("client-kpis").innerHTML = kpis
      .map(
        ([l, v, cls]) => `
      <div class="card rounded-xl p-3.5">
        <div class="text-[11px] text-slate-400">${l}</div>
        <div class="mono mt-1 text-sm font-bold ${cls}">${v}</div>
      </div>`
      )
      .join("");

    const delayText = (d) => (d <= 0 ? `On-time (${d})` : `${d} mo late`);
    document.getElementById("client-ledger-tbody").innerHTML = c.timeline_6m
      .map(
        (m) => `
      <tr>
        <td class="px-4 py-2.5 font-semibold text-white">${m.month}</td>
        <td class="mono px-4 py-2.5 text-right text-sky-300">${fmtMoney(m.bill)}</td>
        <td class="mono px-4 py-2.5 text-right text-emerald-300">${fmtMoney(m.payment)}</td>
        <td class="mono px-4 py-2.5 text-center ${m.delay_status >= 1 ? "font-bold text-rose-400" : "text-slate-400"}">${delayText(m.delay_status)}</td>
      </tr>`
      )
      .join("");

    if (state.charts.timeline) state.charts.timeline.destroy();
    state.charts.timeline = new Chart(document.getElementById("clientTimelineChart").getContext("2d"), {
      type: "bar",
      data: {
        labels: c.timeline_6m.map((m) => m.month),
        datasets: [
          { label: "Monthly Bill", data: c.timeline_6m.map((m) => m.bill), backgroundColor: "#38bdf8", borderRadius: 5 },
          { label: "Payment Made", data: c.timeline_6m.map((m) => m.payment), backgroundColor: "#34d399", borderRadius: 5 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: "#cbd5e1" } } },
        scales: {
          x: { ticks: { color: "#94a3b8" }, grid: { display: false } },
          y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.08)" } },
        },
      },
    });
  } catch (err) {
    alert(err.message);
  }
}

function renderCharts() {
  const dc = state.overview.delay_chart;
  state.charts.delay = new Chart(document.getElementById("delayChart").getContext("2d"), {
    type: "bar",
    data: {
      labels: dc.map((d) => d.bucket),
      datasets: [
        {
          label: "Default Rate (%)",
          data: dc.map((d) => Number((d.default_rate * 100).toFixed(1))),
          backgroundColor: dc.map((_, i) => (i >= 3 ? "#f59e0b" : "#38bdf8")),
          borderRadius: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { display: false } },
        y: { min: 0, max: 100, ticks: { color: "#94a3b8", callback: (v) => v + "%" }, grid: { color: "rgba(148,163,184,0.08)" } },
      },
    },
  });

  const sc = state.overview.strategy_comparison;
  const palette = ["#10b981", "#38bdf8", "#818cf8", "#64748b"];
  state.charts.strategy = new Chart(document.getElementById("strategyChart").getContext("2d"), {
    type: "bar",
    data: {
      labels: ["Top 100 Calls", "Top 250 Calls", "Top 500 Calls"],
      datasets: sc.map((s, idx) => ({
        label: s.name.split(" (")[0],
        data: ["100", "250", "500"].map((b) => Number((s.budgets[b].precision * 100).toFixed(1))),
        backgroundColor: palette[idx],
        borderRadius: 5,
      })),
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { display: false } },
        y: { min: 0, max: 100, ticks: { color: "#94a3b8", callback: (v) => v + "%" }, grid: { color: "rgba(148,163,184,0.08)" } },
      },
    },
  });
}

function renderLeaderboard() {
  const fmtCell = (b) =>
    `<span class="mono"><strong class="text-emerald-400">${b.defaulters_caught}/${b.alerts_issued}</strong> (${fmtPct(b.precision)}) &bull; <span class="text-sky-300">${fmtMoney(b.exposure_protected)}</span></span>`;
  document.getElementById("leaderboard-tbody").innerHTML = state.overview.strategy_comparison
    .map(
      (s) => `
    <tr class="${s.key === "baseline" ? "bg-slate-900/50" : ""}">
      <td class="px-4 py-3 font-bold ${s.key === "baseline" ? "text-slate-300" : "text-emerald-300"}">${s.name}</td>
      <td class="mono px-3 py-3 text-right font-bold text-white">${s.roc_auc.toFixed(4)}</td>
      <td class="px-3 py-3 text-center">${fmtCell(s.budgets["100"])}</td>
      <td class="px-3 py-3 text-center">${fmtCell(s.budgets["250"])}</td>
      <td class="px-3 py-3 text-center">${fmtCell(s.budgets["500"])}</td>
    </tr>`
    )
    .join("");
}

function setupCalculator() {
  const presets = {
    silent: { limit: 100000, bill1: 23000, bill6: 10000, pay: 500, d0: 2, dmos: 4, maxd: 2 },
    transactor: { limit: 100000, bill1: 90000, bill6: 85000, pay: 85000, d0: -1, dmos: 0, maxd: 0 },
    severe: { limit: 200000, bill1: 180000, bill6: 120000, pay: 1500, d0: 3, dmos: 5, maxd: 3 },
  };
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = presets[btn.dataset.preset];
      document.getElementById("c-limit").value = p.limit;
      document.getElementById("c-bill1").value = p.bill1;
      document.getElementById("c-bill6").value = p.bill6;
      document.getElementById("c-pay").value = p.pay;
      document.getElementById("c-delay0").value = p.d0;
      document.getElementById("c-dmos").value = p.dmos;
      document.getElementById("c-maxd").value = p.maxd;
      runCalculator();
    });
  });

  document.getElementById("calc-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runCalculator();
  });
}

async function runCalculator() {
  const payload = {
    limit_bal: Number(document.getElementById("c-limit").value),
    bill_amt1: Number(document.getElementById("c-bill1").value),
    bill_amt6: Number(document.getElementById("c-bill6").value),
    avg_monthly_payment: Number(document.getElementById("c-pay").value),
    latest_delay: Number(document.getElementById("c-delay0").value),
    delayed_months_6m: Number(document.getElementById("c-dmos").value),
    max_delay_6m: Number(document.getElementById("c-maxd").value),
  };

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();

  document.getElementById("out-prob").textContent = fmtPct(data.prob_gradient_boosting);
  document.getElementById("out-lr").textContent = fmtPct(data.prob_logistic_regression);
  document.getElementById("out-loss").textContent = fmtMoney(data.expected_loss);
  document.getElementById("out-persona").textContent = `Persona: ${data.persona_tag} (${data.utilization_pct}% Utilization)`;
  document.getElementById("out-action").textContent = data.recommended_action;

  const badge = document.getElementById("out-tier");
  const styles = {
    CRITICAL: "bg-rose-500/20 text-rose-300 border border-rose-500/40",
    HIGH: "bg-amber-500/20 text-amber-300 border border-amber-500/40",
    MODERATE: "bg-sky-500/20 text-sky-300 border border-sky-500/40",
    LOW: "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40",
  };
  badge.className = `rounded-full px-3 py-1 text-xs font-bold ${styles[data.risk_tier]}`;
  badge.textContent = `${data.risk_tier} RISK`;

  const maxAbs = Math.max(...data.feature_impacts.map((f) => Math.abs(f.log_odds_impact)), 0.3);
  document.getElementById("out-impacts").innerHTML = data.feature_impacts
    .slice(0, 5)
    .map((f) => {
      const w = Math.min(100, (Math.abs(f.log_odds_impact) / maxAbs) * 100);
      const pos = f.log_odds_impact >= 0;
      return `
      <div>
        <div class="mb-0.5 flex justify-between text-xs">
          <span class="text-slate-300">${f.label}</span>
          <span class="mono font-bold ${pos ? "text-rose-400" : "text-emerald-400"}">${pos ? "+" : ""}${f.log_odds_impact.toFixed(3)}</span>
        </div>
        <div class="h-1.5 w-full rounded-full bg-slate-800">
          <div class="h-full rounded-full ${pos ? "bg-rose-500" : "bg-emerald-500"}" style="width:${w}%"></div>
        </div>
      </div>`;
    })
    .join("");

  document.getElementById("out-json").textContent = JSON.stringify(data, null, 2);
}

document.addEventListener("DOMContentLoaded", init);