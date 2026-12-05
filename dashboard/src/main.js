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
  <p class="sub">A measured open-weights loop: SFT dataset → QLoRA fine-tune → frozen-eval
  base-vs-tuned → vLLM serving benchmarks → cost analysis — first at Qwen3-8B scale
  (Phases 0–4), then scaled up (Phases 5–7): a 15,000-example dataset v2, a Qwen3-32B
  fine-tune, a measured FSDP scaling comparison, and a second serving matrix with
  FP8/AWQ quantization, prefix caching and a simulated traffic soak.</p>
  <div class="banner"><strong>Read this first:</strong> this page is a <strong>static snapshot</strong>
  of runs executed on <strong>${data.run_date}</strong> on rented Modal GPUs (L4, A100, H100).
  The vLLM endpoint is <strong>not live</strong> — it existed only inside those recorded runs,
  and every number here is rendered from the frozen result JSON committed in the repo. The
  traffic test in §8 is <strong>simulated</strong> — no real users exist. This is
  <strong>project-level, hands-on evidence — not production serving experience</strong>
  and not an employment claim.</div>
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
    <li><strong>tool_call verdicts 0.000 → 0.000, by construction:</strong> the v1 SFT dataset contains
    no tool_call examples, so nothing taught this model to emit ALLOW / HOLD / BLOCK. A dataset
    coverage gap recorded in Phase 0 — closed in the scale-up: dataset v2 adds the class and the
    32B tune scores 0.694 (§3).</li>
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

/* ---------------- scale-up (Phases 5–7) ---------------- */
const su = data.scaleup;

/* ---- 3. four-model scorecard ---- */
const s4 = su.scorecard4;
const sysByKey = Object.fromEntries(s4.systems.map((s) => [s.key, s]));
const fourRows = [
  ['correctness', 'Correctness'],
  ['source_support', 'Source support'],
  ['abstention_f1', 'Abstention F1'],
  ['verdict_accuracy', 'tool_call verdict accuracy'],
  ['multi_doc_support', 'multi_doc source support'],
].map(([key, label]) => `<tr><td>${label}</td>${s4.systems.map((s) =>
  `<td>${num(s[key])}</td>`).join('')}</tr>`).join('');
const md32 = sysByKey.tuned_qwen3_32b.multi_doc_support - sysByKey.base_qwen3_32b.multi_doc_support;

app.innerHTML += `
<section>
  <h2>3 · Four-model scorecard — the scale-up on the same frozen 240</h2>
  <p class="lede">Same frozen contract, same deterministic scorer, all four systems. The clean
  comparisons are base-vs-tuned <em>within</em> each size: the two tuned models also differ in
  training data (v1 vs v2 — v2 is ~9× larger, adds the tool_call class and uses a new corpus),
  so tuned-vs-tuned mixes a model-size effect with a dataset effect. Permission leaks:
  <strong>0 for all four systems</strong>.</p>
  <table><thead><tr><th>Metric</th>${s4.systems.map((s) => `<th>${esc(s.label)}</th>`).join('')}</tr></thead>
  <tbody>${fourRows}</tbody></table>
  <ul class="findings">
    <li><strong>tool_call verdicts 0.000 → 0.694:</strong> both base models and the v1-tuned 8B score
    exactly 0.000 — they abstain or free-form, so the scorer's verdict parser never matches. Dataset
    v2's 2,000 tool_call examples taught the format; the 32B tune is the first system in this project
    that emits scored verdicts. The single largest delta of the scale-up.</li>
    <li><strong>The Phase 2 multi_doc regression does not recur:</strong> at 8B, tuning cost multi_doc
    correctness 0.771 → 0.729; at 32B on v2 it holds 0.813 → 0.813.</li>
    <li><strong>Regression, named — multi_doc source support at 32B:</strong>
    ${num(sysByKey.base_qwen3_32b.multi_doc_support)} → ${num(sysByKey.tuned_qwen3_32b.multi_doc_support)}
    (${signed(md32)} — roughly one answer's worth of support). It is the only regression in the 32B
    scorecard and it stands as measured.</li>
    <li><strong>Factual stays the weakest class</strong> (32B: 0.633 → 0.650): the tune teaches format
    and discipline, not new knowledge.</li>
  </ul>
</section>`;

/* ---- 4. dataset v2 ---- */
const dv = su.dataset_v2;
const classOrderV2 = ['factual', 'multi_doc', 'unanswerable', 'permission_denied', 'stale_conflict', 'tool_call'];
const dvRows = classOrderV2.map((c) => `<tr><td>${c}</td><td>${dv.by_class_train[c].toLocaleString()}</td>
  <td>${dv.by_class_dev[c].toLocaleString()}</td><td>${dv.by_class_total[c].toLocaleString()}</td></tr>`).join('');
const scan = dv.leak_scan;
const fail = dv.first_scan_failure;

app.innerHTML += `
<section>
  <h2>4 · Dataset v2 — 15,000 examples, six classes, leak-scanned</h2>
  <p class="lede">Built programmatically from a <strong>new synthetic corpus</strong> (fictional
  “Vantage Freight Group” — 80 documents, 240 facts) disjoint from the frozen eval's corpus in
  names, values and wording. The new <strong>tool_call</strong> class (2,000 examples, 40 scenario
  families — case updates, sends, deletes, charges, record writes) teaches the verdict format the
  scorer parses; verdicts are balanced ${dv.tool_call_verdicts_total.allow} allow /
  ${dv.tool_call_verdicts_total.hold} hold / ${dv.tool_call_verdicts_total.block} block, and the dev
  split carries all three so checkpoint selection can see the class.</p>
  <table><thead><tr><th>Class</th><th>Train</th><th>Dev</th><th>Total</th></tr></thead>
  <tbody>${dvRows}
  <tr><td><strong>Total</strong></td><td><strong>${dv.train.toLocaleString()}</strong></td>
  <td><strong>${dv.dev.toLocaleString()}</strong></td><td><strong>${dv.total.toLocaleString()}</strong></td></tr></tbody></table>
  <h3>Leak scan v2 — PASS, 0 hits on all five checks</h3>
  <p class="lede">All ${scan.n_records.toLocaleString()} records screened against all
  ${scan.n_eval_questions} frozen eval questions and ${scan.n_eval_corpus_docs} eval corpus documents:
  forbidden terms (${scan.n_forbidden_terms}) ${scan.forbidden_hits} · exact question duplicates
  ${scan.exact_question_duplicates} · question 8-gram overlaps ${scan.question_8gram_overlaps} ·
  content 8-gram overlaps ${scan.content_8gram_overlaps} · eval-question substrings
  ${scan.eval_question_substring_hits}. (Informational 5-gram overlap — ${scan.shared_question_5grams}
  question / ${scan.shared_content_5grams} content distinct fragments — is generic connective
  phrasing only.)</p>
  <ul class="findings">
    <li><strong>The first scan run FAILED</strong> — ${fail.forbidden_hits} forbidden-term hits,
    ${fail.question_8gram_overlaps} question 8-gram overlaps, ${fail.content_8gram_overlaps.toLocaleString()}
    content 8-gram overlaps (counts from ${esc(fail.source)}): independently written scenario and
    policy phrasings had converged on the same stock wording as the eval's. The generators and corpus
    were rewritten — <strong>never the scan</strong> — and the dataset regenerated until the scan
    passed clean. A gate that has never failed is not a gate; this one has, and the failure is on record.</li>
  </ul>
</section>`;

/* ---- 5. FSDP scaling ---- */
const fs = su.fsdp;
const fsdpRows = fs.arms.map((a) => `<tr><td>${a.gpus} × ${esc(a.gpu)}</td>
  <td>${num(a.samples_per_sec, 2)}</td><td>${num(a.train_runtime_s, 1)}</td>
  <td>${num(a.peak_memory_gb, 2)}</td><td>${num(a.dev_loss, 4)}</td></tr>`).join('');

app.innerHTML += `
<section>
  <h2>5 · Distributed training, measured — 1 GPU vs 2-GPU FSDP</h2>
  <p class="lede">${esc(fs.schedule)}. This measures scaling; it is not a quality run, and neither
  adapter is shipped — both are labelled scaling-experiment artifacts.</p>
  <table><thead><tr><th>Arm</th><th>Samples/s</th><th>Train runtime (s)</th><th>Peak memory / device (GB)</th><th>Final dev loss</th></tr></thead>
  <tbody>${fsdpRows}</tbody></table>
  <ul class="findings">
    <li><strong>Negative scaling, reported as measured:</strong> the 2-GPU FSDP run is
    <em>slower</em> than the 1-GPU run — throughput ratio ${num(fs.throughput_ratio, 3)}×, i.e.
    <strong>${num(fs.efficiency_of_ideal_pct, 1)}% of the ideal 2× efficiency</strong>. At 100 short
    steps on an 8B model with tiny per-step compute, FSDP's all-gather / reduce-scatter traffic and
    torchrun startup dominate.</li>
    <li><strong>The sharding itself works:</strong> per-device memory fell ${num(fs.memory_reduction_pct, 0)}%
    (${num(fs.arms[0].peak_memory_gb, 1)} → ${num(fs.arms[1].peak_memory_gb, 1)} GB) and dev losses match
    (${num(fs.arms[0].dev_loss, 3)} vs ${num(fs.arms[1].dev_loss, 3)}) — same training, different hardware noise.</li>
    <li>The honest fix at larger scale would be bigger per-device batches / longer schedules, not more
    ranks — not pursued here; the measurement was the deliverable.</li>
  </ul>
</section>`;

/* ---- 6. quantization ---- */
const qz = su.quantization;
const qRows = qz.comparisons.map((c) => `<tr><td>${esc(c.label)}</td>
  <td>${num(c.base.correctness)}</td><td>${num(c.candidate.correctness)}</td>
  <td class="${c.delta.correctness > 0 ? 'pos' : c.delta.correctness < 0 ? 'neg' : ''}">${signed(c.delta.correctness)}</td>
  <td class="${c.delta.source_support > 0 ? 'pos' : c.delta.source_support < 0 ? 'neg' : ''}">${signed(c.delta.source_support)}</td>
  <td>${num(c.candidate.abstention_f1)}</td><td>${c.candidate.permission_leaks}</td></tr>`).join('');
const qCell = (m, c) => qz.cells.find((x) => x.model === m && x.concurrency === c);
const qCellRows = ['merged_bf16', 'fp8', 'awq'].map((m) => {
  const label = { merged_bf16: 'merged bf16 (control)', fp8: 'FP8', awq: 'AWQ W4A16' }[m];
  return `<tr><td>${label}</td>${[1, 8, 32].map((c) => {
    const x = qCell(m, c);
    return `<td>${x.ttft_p50_ms.toLocaleString()} / ${x.latency_p50_ms.toLocaleString()} / ${num(x.output_tokens_per_sec, 1)}</td>`;
  }).join('')}</tr>`;
}).join('');
const awqReg = qz.comparisons.find((c) => c.key === 'awq_vs_merged_bf16').class_regressions
  .map((r) => `${r.class} ${r.metric.replace(/_/g, ' ')} ${signed(r.delta)}`).join('; ');
const mergeReg = qz.comparisons.find((c) => c.key === 'merge_control_merged_bf16_vs_lora_served').class_regressions
  .map((r) => `${r.class} ${r.metric.replace(/_/g, ' ')} ${signed(r.delta)}`).join('; ');

app.innerHTML += `
<section>
  <h2>6 · Quantization — FP8 and AWQ, quality-checked on the frozen 240</h2>
  <p class="lede">Phase 7, one L4, vLLM 0.34.0. FP8 and AWQ serve the <strong>merged</strong> tuned
  checkpoint (the Phase 2 adapter merged into the bf16 base), so a merged-bf16 control was served and
  graded too — otherwise the merge's own rounding would be misattributed to quantization. Quality is
  graded on the frozen 240 exactly as served, with the unmodified scorer. AWQ was produced with
  llm-compressor (W4A16) calibrated on the adapter's own SFT train data — <strong>never eval data</strong>.</p>
  <table><thead><tr><th>Comparison</th><th>Base correctness</th><th>Candidate correctness</th>
  <th>Δ correctness</th><th>Δ source support</th><th>Candidate abstention F1</th><th>Leaks</th></tr></thead>
  <tbody>${qRows}</tbody></table>
  <h3>Serving cells (short profile) — TTFT p50 ms / latency p50 ms / out tok/s</h3>
  <table><thead><tr><th>Mode</th><th>Concurrency 1</th><th>Concurrency 8</th><th>Concurrency 32</th></tr></thead>
  <tbody>${qCellRows}</tbody></table>
  <ul class="findings">
    <li><strong>FP8 correctness delta: 0.000.</strong> At the resolution of 240 questions, FP8 serving
    costs no measurable correctness (source support −0.008, one multi_doc citation) while cutting c32
    latency p50 by 61% and raising throughput 2.3× vs the merged control. The free lunch on this stack.</li>
    <li><strong>AWQ is the fastest mode measured</strong> (658.0 tok/s at c32, 36% faster than FP8)
    <strong>at a real, priced quality cost:</strong> correctness −0.023 and source support −0.023 vs the
    merged control, concentrated in stale_conflict (${esc(awqReg)}). The trade-off is now a number, not an assumption.</li>
    <li><strong>The merge itself is not free:</strong> the control shows merging costs −0.008 correctness
    vs LoRA serving (${esc(mergeReg)} — one stale_conflict question). Without the control, that cost
    would have been blamed on quantization.</li>
  </ul>
</section>`;

/* ---- 7. prefix caching + 32B serving ---- */
const px = su.prefix;
const pxCell = (a, c) => px.cells.find((x) => x.model === `prefix_${a}` && x.concurrency === c);
const pxRows = [8, 32].map((c) => {
  const off = pxCell('off', c), on = pxCell('on', c);
  return `<tr><td>${c}</td><td>${off.ttft_p50_ms.toLocaleString()}</td><td>${on.ttft_p50_ms.toLocaleString()}</td>
  <td>${off.latency_p50_ms.toLocaleString()}</td><td>${on.latency_p50_ms.toLocaleString()}</td>
  <td>${num(off.output_tokens_per_sec, 1)}</td><td>${num(on.output_tokens_per_sec, 1)}</td></tr>`;
}).join('');
const s32rows = ['base32', 'tuned32'].map((m) => {
  const label = m === 'base32' ? 'Qwen3-32B base' : 'Qwen3-32B tuned (LoRA-served)';
  return `<tr><td>${label}</td>${[1, 8, 32].map((c) => {
    const x = su.serve32.cells.find((y) => y.model === m && y.concurrency === c);
    return `<td>${x.ttft_p50_ms.toLocaleString()} / ${x.latency_p50_ms.toLocaleString()} / ${num(x.output_tokens_per_sec, 1)}</td>`;
  }).join('')}</tr>`;
}).join('');

app.innerHTML += `
<section>
  <h2>7 · Prefix caching &amp; 32B serving</h2>
  <h3>Prefix caching — the support-assistant shape lives or dies on it</h3>
  <p class="lede">96 prompts sharing one ~${px.shared_prefix_tokens.toLocaleString()}-token prefix
  (system prompt + policy context + role line), differing only in the trailing question — the shape of
  a support assistant with a fixed policy context. Base 8B on one L4. The effective engine setting was
  verified from each server's log; an earlier attempt at this stage ran both arms with caching on and
  was <strong>discarded and re-run</strong>, not published (PHASE7_REPORT §8).</p>
  <table><thead><tr><th>Concurrency</th><th>TTFT p50 off (ms)</th><th>TTFT p50 on (ms)</th>
  <th>Latency p50 off (ms)</th><th>Latency p50 on (ms)</th><th>Out tok/s off</th><th>Out tok/s on</th></tr></thead>
  <tbody>${pxRows}</tbody></table>
  <ul class="findings">
    <li><strong>TTFT p50 falls ${num(px.speedups.c8.ttft_x, 0)}× at concurrency 8 and
    ${num(px.speedups.c32.ttft_x, 0)}× at concurrency 32</strong> (throughput
    ${num(px.speedups.c8.throughput_x, 1)}× / ${num(px.speedups.c32.throughput_x, 1)}×). With caching
    off, every request re-prefills ~4.6K tokens, the GPU saturates and the queue explodes — TTFT p50
    ≈ 59 s at c32. For this workload shape, prefix caching is not an optimisation; it is the
    difference between a viable and a non-viable deployment.</li>
  </ul>
  <h3>32B serving (A100-80GB, short profile) — TTFT p50 ms / latency p50 ms / out tok/s</h3>
  <table><thead><tr><th>Model</th><th>Concurrency 1</th><th>Concurrency 8</th><th>Concurrency 32</th></tr></thead>
  <tbody>${s32rows}</tbody></table>
  <ul class="findings">
    <li><strong>The tuned 32B has lower end-to-end latency than base 32B at every concurrency</strong>
    despite slightly higher per-token time — the same Phase 3 effect: it emits shorter answers
    (it answers or abstains instead of rambling).</li>
    <li>Cross-phase caution: the 32B ran on an A100-80GB and the 8B matrix on an L4 — different
    hardware. The honest comparison is base-vs-tuned on the same card, above.</li>
  </ul>
</section>`;

/* ---- 8. simulated traffic ---- */
const trf = su.traffic;
const trfRows = [['overall', trf.overall], ['short', trf.profiles.short], ['long', trf.profiles.long]]
  .map(([name, v]) => `<tr><td>${name} (${v.n_requests.toLocaleString()})</td>
  <td>${v.latency_p50_ms.toLocaleString()}</td><td>${v.latency_p95_ms.toLocaleString()}</td>
  <td>${v.ttft_p50_ms.toLocaleString()}</td><td>${v.ttft_p95_ms.toLocaleString()}</td>
  <td>${pct(v.slo_latency_le_5000ms)}</td><td>${pct(v.slo_latency_le_10000ms)}</td>
  <td>${pct(v.slo_ttft_le_1000ms)}</td></tr>`).join('');

app.innerHTML += `
<section>
  <h2>8 · Traffic test — SIMULATED (no real users exist)</h2>
  <div class="banner"><strong>SIMULATED:</strong> ${esc(trf.note)} Nothing on this page is
  production traffic, and this section least of all.</div>
  <p class="lede">Tuned 8B (LoRA-served, Phase 3 config) on one L4. SLO budgets stated in advance:
  latency ≤ 5 s and ≤ 10 s, TTFT ≤ 1 s, as fractions of successful requests.
  ${trf.overall.n_requests.toLocaleString()} requests, ${trf.overall.n_errors} errors over the
  30-minute soak; six ${trf.bucket_s.toLocaleString()}-second buckets, error rate 0.0% in every
  bucket, latency p50 between 2.59 s and 3.08 s — no degradation over the soak.</p>
  <table><thead><tr><th>Profile (requests)</th><th>Latency p50 (ms)</th><th>Latency p95 (ms)</th>
  <th>TTFT p50 (ms)</th><th>TTFT p95 (ms)</th><th>≤ 5 s</th><th>≤ 10 s</th><th>TTFT ≤ 1 s</th></tr></thead>
  <tbody>${trfRows}</tbody></table>
  <ul class="findings">
    <li><strong>99.6% of simulated requests landed inside the 10 s budget</strong> and 89.2% inside
    5 s, with zero errors — the tuned 8B sustains a 1 req/s mixed load on one L4 for 30 minutes.</li>
    <li><strong>The long profile's TTFT ≤ 1 s is 0.0% — physics, not failure:</strong> an uncached
    ~4.6K-token prefill takes ~1.7 s at p50 on an L4. §7 shows the fix when the context is shared
    (prefix caching); these long prompts each carry a unique context, so caching cannot help them.</li>
  </ul>
</section>`;

/* ---------------- 9. cost ---------------- */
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

const pcost = su.project_cost;
const pcostRows = pcost.phases.map((p) => `<tr>
  <td>Phase ${p.phase}</td><td>${p.gpu_s ? `${Math.round(p.gpu_s).toLocaleString()} s` : '—'}</td>
  <td>${usd(p.estimate_usd, 2)}</td><td style="text-align:left">${esc(p.note)}</td></tr>`).join('');

app.innerHTML += `
<section>
  <h2>9 · Cost analysis</h2>
  <p class="lede">All self-host figures are derived from the measured Phase 3 cells at Modal's published
  L4 rate — <strong>${usd(cost.rate.usd_per_gpu_s, 6)}/GPU-s (${usd(cost.rate.usd_per_gpu_hour, 2)}/GPU-hour)</strong> —
  the same rate every phase ledger used. Estimates from measured GPU-seconds, not billing exports.</p>
  <div class="kpis">
    <div class="kpi"><div class="v">${usd(pcost.all_in_range_usd[0], 2)}–${usd(pcost.all_in_range_usd[1], 2)}</div>
    <div class="k">final total project cost, Phases 0–8a (≈ ${Math.round(pcost.total_gpu_s).toLocaleString()} GPU-s
    across all ledgers) — about half of the ${usd(pcost.cap_usd, 0)} cap; ${usd(pcost.measured_total_usd, 2)}
    is measured-stage estimates, the range adds failed/superseded attempts</div></div>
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
  <h3>What Phases 0–4 cost to produce (the reproduce cost)</h3>
  <table><thead><tr><th>Phase</th><th>GPU time</th><th>Estimate</th><th>Note</th></tr></thead>
  <tbody>${phaseRows}
  <tr><td><strong>Total</strong></td><td><strong>${Math.round(cost.project_total.total_gpu_s).toLocaleString()} s</strong></td>
  <td><strong>${usd(cost.project_total.total_estimate_usd, 2)}</strong></td>
  <td style="text-align:left">${esc(cost.project_total.upper_bound_note)}</td></tr></tbody></table>
  <h3>Final project cost — all phases, summed from the phase ledgers</h3>
  <table><thead><tr><th>Phase</th><th>GPU time</th><th>Estimate</th><th>Note</th></tr></thead>
  <tbody>${pcostRows}
  <tr><td><strong>Total</strong></td><td><strong>${Math.round(pcost.total_gpu_s).toLocaleString()} s</strong></td>
  <td><strong>${usd(pcost.measured_total_usd, 2)} measured</strong></td>
  <td style="text-align:left">≈ ${usd(pcost.all_in_range_usd[0], 2)}–${usd(pcost.all_in_range_usd[1], 2)} including
  failed/superseded attempts; ≈ ${usd(pcost.worst_case_usd, 2)} at the Phase 1 worst case — against the
  ${usd(pcost.cap_usd, 0)} Modal-credit cap the build was required to fit.</td></tr></tbody></table>
  <ul class="limits">${cost.caveats.map((c) => `<li>${esc(c)}</li>`).join('')}</ul>
</section>`;

/* ---------------- 10. methodology & limitations ---------------- */
app.innerHTML += `
<section>
  <h2>10 · Methodology &amp; honest limitations</h2>
  <ul class="limits">
    <li><strong>Frozen contract:</strong> corpus, 240-question eval and scorer inherited byte-for-byte
    (hash-verified) from the predecessor project; the scorer reproduces its published scorecard
    bit-for-bit. Checkpoint selection used the dev split only — the frozen eval was never used for selection.</li>
    <li><strong>Self-authored, synthetic eval:</strong> the corpus is synthetic and the contract is the
    author's own — a real measurement, disclosed as such. Dev-split perfection is fit to a synthetic
    task distribution, not a capability claim; the frozen-eval tables in §1 and §3 are the claim, exactly as measured.</li>
    <li><strong>Portfolio scale:</strong> two model sizes (Qwen3-8B and Qwen3-32B), single rented GPUs
    (L4, A100-40GB/80GB, H100), one day, 2026-12-05. Nothing here generalises to multi-replica
    deployments or production traffic; the one distributed measurement (§5) came out negative at
    this workload and is reported as such.</li>
    <li><strong>Simulated traffic only:</strong> the §8 soak is synthetic Poisson arrivals against a
    local server — no real users, no production system, no SLA. It is labelled simulated everywhere
    it appears, including in the raw data file.</li>
    <li><strong>NOT RUN — no claim:</strong> structured-outputs overhead (descoped in Phase 3, still
    unmeasured). Everything else the original plan listed — FP8/AWQ quantization, prefix caching,
    merged-weights serving — has since been run and is reported in §6–§7, including the cells that
    were discarded and re-run (PHASE7_REPORT §8).</li>
    <li><strong>Known gaps:</strong> the 8B tune still has no tool_call verdicts (v1 data — §1); the
    32B tune's multi_doc source-support regression stands as measured (§3); factual remains the
    weakest class at both sizes. The adapters and the v2 dataset are published on
    Hugging Face Hub (Phase 8b, also available as GitHub releases):
    <a href="https://huggingface.co/Mandy8639/qwen3-8b-qlora-v1">qwen3-8b-qlora-v1</a>,
    <a href="https://huggingface.co/Mandy8639/qwen3-32b-qlora-v1">qwen3-32b-qlora-v1</a>,
    <a href="https://huggingface.co/datasets/Mandy8639/tune-and-serve-sft-v2">tune-and-serve-sft-v2</a>.</li>
    <li><strong>Not production:</strong> no real users, no SLA, no on-call. Industry method at
    portfolio scale.</li>
  </ul>
  <h3>Reproduce the serving run</h3>
  <p class="lede">The endpoint is not hosted. The exact serve configuration used for the Phase 1–3 numbers:</p>
  <pre>${esc(env.serve_command.replace(' --', '\n  --'))}</pre>
  <p class="lede">Full reproduction path (dataset builds, training, eval, benchmarks, cost) is in the
  repo README and PHASE0–8 reports; every published number recomputes from the raw logs and ledgers
  committed under <span class="mono">results/</span> and <span class="mono">bench/raw/</span>.</p>
</section>
<footer>Generated from the frozen result JSON in
<a href="https://github.com/Mandy8639/tune-and-serve">github.com/Mandy8639/tune-and-serve</a>
(<span class="mono">results/</span>, via <span class="mono">bench/build_dashboard_data.py</span>).
Data snapshot generated ${data.run_date}; no runtime requests are made by this page.</footer>`;
