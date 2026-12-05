import data from './data.json';
import './style.css';

const app = document.getElementById('app');
const pct = (x) => `${(x * 100).toFixed(1)}%`;
const num = (x, d = 3) => Number(x).toFixed(d);
const usd = (x, d = 4) => `$${Number(x).toFixed(d)}`;
const signed = (x, d = 3) => `${x >= 0 ? '+' : ''}${num(x, d)}`;
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');

/* ---------------- header ---------------- */
const env = data.benchmarks.environment;
app.innerHTML = `
<header>
  <h1>Tune &amp; Serve</h1>
  <p class="sub">A measured open-weights loop: SFT dataset → QLoRA fine-tune of Qwen3-8B →
  frozen-eval base-vs-tuned → vLLM serving benchmarks → cost analysis.</p>
  <div class="banner"><strong>Read this first:</strong> this page is a <strong>static snapshot</strong>
  of runs executed on <strong>${data.run_date}</strong> on one rented Modal L4 GPU. The vLLM endpoint
  is <strong>not live</strong> — it existed only inside those recorded runs, and every number here is
  rendered from the frozen result JSON committed in the repo. This is <strong>project-level,
  hands-on evidence — not production serving experience</strong> and not an employment claim.</div>
</header>`;

/* ---------------- 1. frozen eval ---------------- */
const ev = data.eval;
const overallRows = [
  ['correctness', 'Correctness'],
  ['source_support', 'Source support'],
  ['abstention_f1', 'Abstention F1'],
  ['abstention_precision', 'Abstention precision'],
  ['abstention_recall', 'Abstention recall'],
];
const bars = overallRows.map(([key, label]) => {
  const b = ev.overall.base[key], t = ev.overall.tuned[key], d = ev.overall.delta[key];
  return `<div class="bar-row">
    <div class="name">${label}</div>
    <div class="bar-track">
      <div class="bar-fill b" style="left:0;width:${b * 100}%"></div>
      <div class="bar-fill t" style="left:0;width:${t * 100}%"></div>
    </div>
    <div class="vals">${num(b)} → ${num(t)} <span class="${d >= 0 ? 'pos' : 'neg'}">(${signed(d)})</span></div>
  </div>`;
}).join('');

const classOrder = ['factual', 'multi_doc', 'stale_conflict', 'unanswerable', 'permission_denied', 'tool_call'];
const classRows = classOrder.map((name) => {
  const c = ev.per_class[name];
  const reg = c.regressions.length ? ` <span class="flag">⚠ regression</span>` : '';
  return `<tr><td>${name} (n=${c.n})</td><td>${c.primary_metric.replace(/_/g, ' ')}</td>
    <td class="base">${num(c.base)}</td><td class="tuned">${num(c.tuned)}</td>
    <td class="${c.delta >= 0 ? 'pos' : 'neg'}">${signed(c.delta)}${reg}</td></tr>`;
}).join('');

app.innerHTML += `
<section>
  <h2>1 · Frozen eval — base vs tuned (240 questions)</h2>
  <p class="lede">Identical frozen contract and deterministic scorer for both systems; the adapter
  was selected on the dev split only, never on this eval. Permission leaks: <strong>0 → 0</strong>.</p>
  <div class="legend"><span class="sw" style="background:var(--base)"></span>base Qwen3-8B
  <span class="sw" style="background:var(--tuned)"></span>tuned (QLoRA adapter, served via vLLM LoRA)</div>
  <div class="bars">${bars}</div>
  <h3>Per class (primary metric)</h3>
  <table><thead><tr><th>Class</th><th>Metric</th><th>Base</th><th>Tuned</th><th>Δ</th></tr></thead>
  <tbody>${classRows}</tbody></table>
  <ul class="findings">
    <li><strong>Headline win — stale_conflict 0.250 → 0.875:</strong> the base model abstained on
    questions whose current value was in context; SFT taught it to answer from the current edition and cite it.</li>
    <li><strong>Regression, not hidden — multi_doc:</strong> correctness 0.771 → 0.729 and source
    support 0.865 → 0.854. The tuned model is slightly worse at multi-document synthesis on the
    contract's phrasing despite perfect dev scores; the frozen eval is the arbiter.</li>
    <li><strong>tool_call verdicts 0.000 → 0.000, by construction:</strong> the SFT dataset contains
    no tool_call examples, so nothing taught the model to emit ALLOW / HOLD / BLOCK. A dataset
    coverage gap recorded in Phase 0 — no verdict claim is made anywhere in this project.</li>
  </ul>
</section>`;

/* ---------------- 2. benchmarks ---------------- */
function lineChart(cells, profile, metric, { logY = false, yLabel = '' } = {}) {
  const W = 480, H = 240, PL = 46, PR = 10, PT = 12, PB = 28;
  const concs = [1, 4, 8, 16, 32];
  const series = ['base', 'tuned'].map((m) => ({
    model: m,
    pts: concs.map((c) => {
      const cell = cells.find((x) => x.profile === profile && x.model === m && x.concurrency === c);
      return { c, v: cell[metric] };
    }),
  }));
  const all = series.flatMap((s) => s.pts.map((p) => p.v));
  const tf = logY ? (v) => Math.log10(Math.max(v, 1)) : (v) => v;
  let lo = Math.min(...all.map(tf)), hi = Math.max(...all.map(tf));
  if (logY) { lo = Math.floor(lo); hi = Math.ceil(hi); } else { lo = 0; hi *= 1.1; }
  const x = (i) => PL + (i * (W - PL - PR)) / (concs.length - 1);
  const y = (v) => PT + (1 - (tf(v) - lo) / (hi - lo)) * (H - PT - PB);
  const gridVals = logY
    ? Array.from({ length: hi - lo + 1 }, (_, i) => 10 ** (lo + i))
    : [0, hi / 2, hi];
  const grid = gridVals.map((v) => `
    <line class="grid" x1="${PL}" x2="${W - PR}" y1="${y(v)}" y2="${y(v)}"/>
    <text x="${PL - 5}" y="${y(v) + 3}" text-anchor="end">${v >= 1000 ? `${v / 1000}k` : Math.round(v)}</text>`).join('');
  const lines = series.map((s) => {
    const d = s.pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${x(i)},${y(p.v)}`).join(' ');
    const dots = s.pts.map((p, i) => `<circle class="dot-${s.model}" cx="${x(i)}" cy="${y(p.v)}" r="3"/>`).join('');
    return `<path class="line-${s.model}" d="${d}"/>${dots}`;
  }).join('');
  const xlabels = concs.map((c, i) => `<text x="${x(i)}" y="${H - 8}" text-anchor="middle">${c}</text>`).join('');
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="${yLabel}">
    ${grid}<line class="axis" x1="${PL}" x2="${PL}" y1="${PT}" y2="${H - PB}"/>${lines}${xlabels}
    <text x="${PL}" y="${H - 8}" text-anchor="end" dx="-34"></text></svg>`;
}

const cells = data.benchmarks.cells;
const benchRows = cells.map((c) => `<tr>
  <td>${c.profile}</td><td>${c.model}</td><td>${c.concurrency}</td>
  <td>${c.ttft_p50_ms.toLocaleString()}</td><td>${c.latency_p50_ms.toLocaleString()}</td>
  <td>${c.latency_p95_ms.toLocaleString()}</td><td>${num(c.tpot_ms, 1)}</td>
  <td>${num(c.requests_per_sec, 2)}</td><td>${num(c.output_tokens_per_sec, 1)}</td>
  <td>${num(c.mean_output_tokens, 1)}</td><td>${usd(c.cost_per_1000_requests_usd, 3)}</td></tr>`).join('');

app.innerHTML += `
<section>
  <h2>2 · Serving benchmark matrix — vLLM 0.34.0, one L4</h2>
  <p class="lede">${esc(env.gpu)} · base + adapter <span class="mono">${esc(env.adapter)}</span> served
  side by side in one server (<span class="mono">--enable-lora</span>, weights not merged) ·
  ${env.total_requests.toLocaleString()} requests, ${env.total_errors} errors.
  Short prompts ≈ 324 tokens; long prompts ≈ 4,556 tokens. Generation settings identical in every cell.</p>
  <div class="grid2">
    <div><h3>Requests/s vs concurrency — short</h3>${lineChart(cells, 'short', 'requests_per_sec')}</div>
    <div><h3>Requests/s vs concurrency — long</h3>${lineChart(cells, 'long', 'requests_per_sec')}</div>
    <div><h3>Latency p50 (ms, log) vs concurrency — short</h3>${lineChart(cells, 'short', 'latency_p50_ms', { logY: true })}</div>
    <div><h3>Latency p50 (ms, log) vs concurrency — long</h3>${lineChart(cells, 'long', 'latency_p50_ms', { logY: true })}</div>
  </div>
  <ul class="findings">
    <li><strong>LoRA serving is not free:</strong> per-token time (TPOT) for the tuned model is
    ~+5% at concurrency 1 and +12–20% under load — the extra low-rank matmuls are measurable.</li>
    <li><strong>But the tuned model wins end-to-end latency in all 20 cells</strong> because it was
    trained to answer concisely: 26.3 vs 39.0 output tokens/request (short), 24.8 vs 33.7 (long).
    A comparison ignoring output length would misreport both directions.</li>
    <li><strong>Long-context concurrency is KV-cache-bound on the 24 GB L4:</strong> a 4.5K-token
    prompt needs ~0.66 GB of KV cache, so ~5 such sequences fit; from concurrency 4 the long-profile
    TTFT numbers are mostly queue wait, not prefill speed (prefill-only TTFT ≈ 1.5–1.6 s at concurrency 1).</li>
  </ul>
  <h3>Full matrix (20 cells)</h3>
  <table><thead><tr><th>Profile</th><th>Model</th><th>Conc</th><th>TTFT p50 ms</th><th>Lat p50 ms</th>
  <th>Lat p95 ms</th><th>TPOT ms</th><th>Req/s</th><th>Out tok/s</th><th>Out tok/req</th><th>$/1k req</th></tr></thead>
  <tbody>${benchRows}</tbody></table>
</section>`;

/* ---------------- 3. cost ---------------- */
const cost = data.cost;
const cmpRows = cost.hosted_comparison.map((h) => `<tr>
  <td>${h.model}</td><td>${h.profile}</td>
  <td>${usd(h.self_host_peak_cell.cost_per_1m_blended_tokens_usd)}</td>
  <td>${usd(h.hosted_api.cost_per_1m_blended_tokens_usd)}</td>
  <td>${usd(h.self_host_peak_cell.cost_per_1000_requests_usd, 3)}</td>
  <td>${usd(h.hosted_api.cost_per_1000_requests_usd, 3)}</td>
  <td><strong>${pct(h.breakeven_utilization)}</strong></td></tr>`).join('');
const phaseRows = cost.project_total.phases.map((p) => `<tr>
  <td>Phase ${p.phase}</td><td>${p.gpu_s ? `${Math.round(p.gpu_s).toLocaleString()} s` : '—'}</td>
  <td>${usd(p.estimate_usd, 2)}</td><td style="text-align:left">${esc(p.note)}</td></tr>`).join('');
const sel = cost.training.selected_adapter;
const cheapest = data.benchmarks.cells.reduce((a, b) =>
  (a.cost_per_1000_requests_usd <= b.cost_per_1000_requests_usd ? a : b));

app.innerHTML += `
<section>
  <h2>3 · Cost analysis</h2>
  <p class="lede">All self-host figures are derived from the measured Phase 3 cells at Modal's published
  L4 rate — <strong>${usd(cost.rate.usd_per_gpu_s, 6)}/GPU-s (${usd(cost.rate.usd_per_gpu_hour, 2)}/GPU-hour)</strong> —
  the same rate every phase ledger used. Estimates from measured GPU-seconds, not billing exports.</p>
  <div class="kpis">
    <div class="kpi"><div class="v">${usd(cost.project_total.total_estimate_usd, 2)}</div>
    <div class="k">total project cost, Phases 0–4 (≈ ${Math.round(cost.project_total.total_gpu_s).toLocaleString()} GPU-s) — under 6% of the $30 budget</div></div>
    <div class="kpi"><div class="v">${usd(sel.train_estimate_usd, 2)}</div>
    <div class="k">the full-v1 training run alone (3,134 GPU-s); ${usd(sel.train_plus_dev_eval_estimate_usd, 2)} incl. dev-split selection eval</div></div>
    <div class="kpi"><div class="v">${usd(cheapest.cost_per_1000_requests_usd, 3)} / 1k req</div>
    <div class="k">cheapest measured serving cell — ${cheapest.model}, ${cheapest.profile} prompts, concurrency ${cheapest.concurrency}</div></div>
  </div>
  <h3>Self-host vs hosted API (external price reference)</h3>
  <p class="lede">Reference only — <strong>not a measurement</strong>: OpenRouter's list price for the
  <em>same base model</em> hosted (<span class="mono">${esc(cost.hosted_reference.model)}</span>),
  ${usd(cost.hosted_reference.input_usd_per_1m_tokens, 3)} / 1M input tokens and
  ${usd(cost.hosted_reference.output_usd_per_1m_tokens, 3)} / 1M output tokens —
  source: <a href="${esc(cost.hosted_reference.source)}">Inference360 tracking OpenRouter</a>,
  updated ${cost.hosted_reference.source_updated}, retrieved ${cost.hosted_reference.retrieved}.
  API costs below apply those prices to this project's <em>measured</em> token mix per profile.
  “Break-even utilisation” = the fraction of the peak measured throughput at which the rented L4's
  blended $/1M equals the API's; below it the API is cheaper, above it the L4 is — GPU cost only.</p>
  <table><thead><tr><th>Model</th><th>Profile</th><th>Self-host $/1M blended (peak cell)</th>
  <th>API $/1M blended (same mix)</th><th>Self-host $/1k req</th><th>API $/1k req</th><th>Break-even utilisation</th></tr></thead>
  <tbody>${cmpRows}</tbody></table>
  <ul class="findings">
    <li><strong>Short workload:</strong> at saturation the single L4 undercuts the API list price
    ($0.081–0.101 vs $0.142–0.153 per 1M blended tokens) — but only if kept ≥57–66% busy at peak
    throughput. A mostly-idle endpoint costs $0.7416/hour regardless and loses.</li>
    <li><strong>Long workload:</strong> break-even is 89–94% — the KV-bound L4 barely wins even at
    saturation. On this hardware, long-context traffic is a wash against the API before counting
    any operational cost.</li>
    <li><strong>The tuned model is cheaper per request mostly because it writes less</strong>
    (an output-length effect of the fine-tune), not because it is faster per token — per token it
    is 5–20% slower (see §2).</li>
  </ul>
  <h3>What the whole project cost to produce</h3>
  <table><thead><tr><th>Phase</th><th>GPU time</th><th>Estimate</th><th>Note</th></tr></thead>
  <tbody>${phaseRows}
  <tr><td><strong>Total</strong></td><td><strong>${Math.round(cost.project_total.total_gpu_s).toLocaleString()} s</strong></td>
  <td><strong>${usd(cost.project_total.total_estimate_usd, 2)}</strong></td>
  <td style="text-align:left">${esc(cost.project_total.upper_bound_note)}</td></tr></tbody></table>
  <ul class="limits">${cost.caveats.map((c) => `<li>${esc(c)}</li>`).join('')}</ul>
</section>`;

/* ---------------- 4. methodology & limitations ---------------- */
app.innerHTML += `
<section>
  <h2>4 · Methodology &amp; honest limitations</h2>
  <ul class="limits">
    <li><strong>Frozen contract:</strong> corpus, 240-question eval and scorer inherited byte-for-byte
    (hash-verified) from the predecessor project; the scorer reproduces its published scorecard
    bit-for-bit. Checkpoint selection used the dev split only — the frozen eval was never used for selection.</li>
    <li><strong>Self-authored, synthetic eval:</strong> the corpus is synthetic and the contract is the
    author's own — a real measurement, disclosed as such. Dev-split perfection is fit to a synthetic
    task distribution, not a capability claim; the frozen-eval table in §1 is the claim, exactly as measured.</li>
    <li><strong>One model, one GPU, one day:</strong> Qwen3-8B on a single rented L4, 2026-12-05.
    Nothing here generalises to other GPUs, model sizes, or multi-replica deployments.</li>
    <li><strong>NOT RUN — no claim:</strong> FP8/AWQ quantization, prefix caching, merged-weights
    serving, structured-outputs overhead. Those matrix cells were descoped in Phase 3 and remain unmeasured.</li>
    <li><strong>Known gaps:</strong> tool_call verdicts untaught (no training data — §1); multi_doc
    regression stands as measured; the adapter is published as a GitHub release, <em>not</em> yet on
    Hugging Face Hub (no HF token exists in the build environment; none was created).</li>
    <li><strong>Not production:</strong> no real users, no SLA, no on-call. Industry method at
    portfolio scale.</li>
  </ul>
  <h3>Reproduce the serving run</h3>
  <p class="lede">The endpoint is not hosted. The exact serve configuration used for every number above:</p>
  <pre>${esc(env.serve_command.replace(' --', '\n  --'))}</pre>
  <p class="lede">Full reproduction path (dataset build, training, eval, benchmark, cost) is in the
  repo README and PHASE0–4 reports; every published number recomputes from the raw logs and ledgers
  committed under <span class="mono">results/</span> and <span class="mono">bench/raw/</span>.</p>
</section>
<footer>Generated from the frozen result JSON in
<a href="https://github.com/Mandy8639/tune-and-serve">github.com/Mandy8639/tune-and-serve</a>
(<span class="mono">results/</span>, via <span class="mono">bench/build_dashboard_data.py</span>).
Data snapshot generated ${data.run_date}; no runtime requests are made by this page.</footer>`;
