(function(){const s=document.createElement("link").relList;if(s&&s.supports&&s.supports("modulepreload"))return;for(const o of document.querySelectorAll('link[rel="modulepreload"]'))c(o);new MutationObserver(o=>{for(const _ of o)if(_.type==="childList")for(const k of _.addedNodes)k.tagName==="LINK"&&k.rel==="modulepreload"&&c(k)}).observe(document,{childList:!0,subtree:!0});function p(o){const _={};return o.integrity&&(_.integrity=o.integrity),o.referrerPolicy&&(_.referrerPolicy=o.referrerPolicy),o.crossOrigin==="use-credentials"?_.credentials="include":o.crossOrigin==="anonymous"?_.credentials="omit":_.credentials="same-origin",_}function c(o){if(o.ep)return;o.ep=!0;const _=p(o);fetch(o.href,_)}})();const H="2026-12-05",z={environment:{gpu:"NVIDIA L4, 620.70.06, 23034 MiB",adapter:"qwen3-8b-qlora-v1",total_requests:1600,total_errors:0,serve_command:"/usr/local/bin/vllm serve Qwen/Qwen3-8B --served-model-name qwen3-8b-base --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.9 --seed 42 --enable-lora --lora-modules qwen3-8b-tuned=/hf-cache/phase2_out/full-v1/adapter"},cells:[{model:"base",profile:"long",concurrency:1,ttft_p50_ms:1511,ttft_p95_ms:1540,latency_p50_ms:3405,latency_p95_ms:4519,tpot_ms:62.485,output_tokens_per_sec:9.444,requests_per_sec:.283,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:33.422,cost_per_1000_requests_usd:.7291,cost_per_1m_blended_tokens_usd:.1586},{model:"base",profile:"long",concurrency:4,ttft_p50_ms:6492,ttft_p95_ms:8240,latency_p50_ms:9855,latency_p95_ms:12308,tpot_ms:100.45,output_tokens_per_sec:13.393,requests_per_sec:.393,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:34.078,cost_per_1000_requests_usd:.5242,cost_per_1m_blended_tokens_usd:.114},{model:"base",profile:"long",concurrency:8,ttft_p50_ms:16230,ttft_p95_ms:18186,latency_p50_ms:19906,latency_p95_ms:21570,tpot_ms:105.52,output_tokens_per_sec:13.265,requests_per_sec:.397,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:33.422,cost_per_1000_requests_usd:.519,cost_per_1m_blended_tokens_usd:.1129},{model:"base",profile:"long",concurrency:16,ttft_p50_ms:36828,ttft_p95_ms:39380,latency_p50_ms:40067,latency_p95_ms:43374,tpot_ms:103.009,output_tokens_per_sec:13.411,requests_per_sec:.394,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:34.078,cost_per_1000_requests_usd:.5235,cost_per_1m_blended_tokens_usd:.1139},{model:"base",profile:"long",concurrency:32,ttft_p50_ms:74317,ttft_p95_ms:78267,latency_p50_ms:77666,latency_p95_ms:81954,tpot_ms:105.447,output_tokens_per_sec:13.21,requests_per_sec:.398,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:33.172,cost_per_1000_requests_usd:.5173,cost_per_1m_blended_tokens_usd:.1126},{model:"tuned",profile:"long",concurrency:1,ttft_p50_ms:1630,ttft_p95_ms:1658,latency_p50_ms:3030,latency_p95_ms:4039,tpot_ms:65.338,output_tokens_per_sec:7.781,requests_per_sec:.314,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:24.781,cost_per_1000_requests_usd:.6561,cost_per_1m_blended_tokens_usd:.143},{model:"tuned",profile:"long",concurrency:4,ttft_p50_ms:6242,ttft_p95_ms:7576,latency_p50_ms:9081,latency_p95_ms:11092,tpot_ms:120.081,output_tokens_per_sec:10.479,requests_per_sec:.423,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:24.75,cost_per_1000_requests_usd:.4865,cost_per_1m_blended_tokens_usd:.1061},{model:"tuned",profile:"long",concurrency:8,ttft_p50_ms:15630,ttft_p95_ms:17294,latency_p50_ms:18446,latency_p95_ms:20413,tpot_ms:121.454,output_tokens_per_sec:10.471,requests_per_sec:.423,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:24.75,cost_per_1000_requests_usd:.4869,cost_per_1m_blended_tokens_usd:.1061},{model:"tuned",profile:"long",concurrency:16,ttft_p50_ms:34282,ttft_p95_ms:36711,latency_p50_ms:37153,latency_p95_ms:39609,tpot_ms:118.69,output_tokens_per_sec:10.469,requests_per_sec:.423,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:24.75,cost_per_1000_requests_usd:.487,cost_per_1m_blended_tokens_usd:.1062},{model:"tuned",profile:"long",concurrency:32,ttft_p50_ms:70571,ttft_p95_ms:73115,latency_p50_ms:72651,latency_p95_ms:75767,tpot_ms:117.143,output_tokens_per_sec:10.434,requests_per_sec:.426,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:24.5,cost_per_1000_requests_usd:.4837,cost_per_1m_blended_tokens_usd:.1055},{model:"base",profile:"short",concurrency:1,ttft_p50_ms:162,ttft_p95_ms:168,latency_p50_ms:2206,latency_p95_ms:4015,tpot_ms:60.05,output_tokens_per_sec:15.964,requests_per_sec:.41,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:38.979,cost_per_1000_requests_usd:.503,cost_per_1m_blended_tokens_usd:1.3583},{model:"base",profile:"short",concurrency:4,ttft_p50_ms:235,ttft_p95_ms:344,latency_p50_ms:2588,latency_p95_ms:4544,tpot_ms:66.871,output_tokens_per_sec:54.73,requests_per_sec:1.401,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:39.062,cost_per_1000_requests_usd:.147,cost_per_1m_blended_tokens_usd:.397},{model:"base",profile:"short",concurrency:8,ttft_p50_ms:263,ttft_p95_ms:548,latency_p50_ms:2812,latency_p95_ms:4796,tpot_ms:71.943,output_tokens_per_sec:96.513,requests_per_sec:2.475,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:38.99,cost_per_1000_requests_usd:.0832,cost_per_1m_blended_tokens_usd:.2247},{model:"base",profile:"short",concurrency:16,ttft_p50_ms:314,ttft_p95_ms:982,latency_p50_ms:3413,latency_p95_ms:5433,tpot_ms:83.038,output_tokens_per_sec:157.17,requests_per_sec:4.032,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:38.979,cost_per_1000_requests_usd:.0511,cost_per_1m_blended_tokens_usd:.138},{model:"base",profile:"short",concurrency:32,ttft_p50_ms:495,ttft_p95_ms:1989,latency_p50_ms:4598,latency_p95_ms:6714,tpot_ms:110.702,output_tokens_per_sec:215.6,requests_per_sec:5.531,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:38.979,cost_per_1000_requests_usd:.0372,cost_per_1m_blended_tokens_usd:.1006},{model:"tuned",profile:"short",concurrency:1,ttft_p50_ms:175,ttft_p95_ms:179,latency_p50_ms:1562,latency_p95_ms:2383,tpot_ms:62.98,output_tokens_per_sec:14.885,requests_per_sec:.567,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:26.26,cost_per_1000_requests_usd:.3634,cost_per_1m_blended_tokens_usd:1.0163},{model:"tuned",profile:"short",concurrency:4,ttft_p50_ms:245,ttft_p95_ms:360,latency_p50_ms:1878,latency_p95_ms:2700,tpot_ms:70.788,output_tokens_per_sec:50.786,requests_per_sec:1.922,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:26.427,cost_per_1000_requests_usd:.1072,cost_per_1m_blended_tokens_usd:.2996},{model:"tuned",profile:"short",concurrency:8,ttft_p50_ms:280,ttft_p95_ms:598,latency_p50_ms:2093,latency_p95_ms:2938,tpot_ms:77.664,output_tokens_per_sec:89.001,requests_per_sec:3.389,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:26.26,cost_per_1000_requests_usd:.0608,cost_per_1m_blended_tokens_usd:.17},{model:"tuned",profile:"short",concurrency:16,ttft_p50_ms:403,ttft_p95_ms:1074,latency_p50_ms:2673,latency_p95_ms:3584,tpot_ms:93.11,output_tokens_per_sec:140.537,requests_per_sec:5.352,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:26.26,cost_per_1000_requests_usd:.0385,cost_per_1m_blended_tokens_usd:.1076},{model:"tuned",profile:"short",concurrency:32,ttft_p50_ms:665,ttft_p95_ms:2170,latency_p50_ms:3934,latency_p95_ms:5883,tpot_ms:126.886,output_tokens_per_sec:185.837,requests_per_sec:7.077,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:26.26,cost_per_1000_requests_usd:.0291,cost_per_1m_blended_tokens_usd:.0814}]},B={rate:{usd_per_gpu_s:206e-6,usd_per_gpu_hour:.7415999999999999},hosted_reference:{model:"qwen/qwen3-8b (the same base model, hosted)",input_usd_per_1m_tokens:.117,output_usd_per_1m_tokens:.455,source:"OpenRouter list price as tracked by Inference360, https://www.inference360.ai/models/alibaba-qwen3-8b",source_updated:"2026-12-04",retrieved:"2026-12-05"},hosted_comparison:[{model:"base",profile:"short",mean_prompt_tokens:331.3333333333333,mean_output_tokens:38.99791666666666,hosted_api:{cost_per_request_usd:5651005208333333e-20,cost_per_1000_requests_usd:.05651005208333333,cost_per_1m_blended_tokens_usd:.15259325828790668},self_host_peak_cell:{concurrency:32,total_tokens_per_sec:2048.2616434890274,cost_per_1m_blended_tokens_usd:.10057308872371291,cost_per_1000_requests_usd:.03724347191799993},breakeven_utilization:.6590926090191727},{model:"base",profile:"long",mean_prompt_tokens:4562.609375,mean_output_tokens:33.634375,hosted_api:{cost_per_request_usd:.0005491289375,cost_per_1000_requests_usd:.5491289375,cost_per_1m_blended_tokens_usd:.11947341511206844},self_host_peak_cell:{concurrency:32,total_tokens_per_sec:1830.150984362069,cost_per_1m_blended_tokens_usd:.11255901931599642,cost_per_1000_requests_usd:.5172966304908441},breakeven_utilization:.9421260722346794},{model:"tuned",profile:"short",mean_prompt_tokens:331.3333333333333,mean_output_tokens:26.29375,hosted_api:{cost_per_request_usd:50729656249999995e-21,cost_per_1000_requests_usd:.05072965625,cost_per_1m_blended_tokens_usd:.141850711576887},self_host_peak_cell:{concurrency:32,total_tokens_per_sec:2530.5763673242727,cost_per_1m_blended_tokens_usd:.08140437991121205,cost_per_1000_requests_usd:.029109697478874985},breakeven_utilization:.573873609841489},{model:"tuned",profile:"long",mean_prompt_tokens:4562.609375,mean_output_tokens:24.70625,hosted_api:{cost_per_request_usd:.0005450666406250001,cost_per_1000_requests_usd:.5450666406250001,cost_per_1m_blended_tokens_usd:.11882039196398222},self_host_peak_cell:{concurrency:32,total_tokens_per_sec:1953.5014280663308,cost_per_1m_blended_tokens_usd:.10545167617507639,cost_per_1000_requests_usd:.483718372392157},breakeven_utilization:.887488034941357}],training:{selected_adapter:{train_estimate_usd:.6455,train_plus_dev_eval_estimate_usd:.7064999999999999}},project_total:{phases:[{phase:0,estimate_usd:0,gpu_s:0,note:"Local only (dataset build, leak scan, scorer reproduction)."},{phase:1,estimate_usd:.06,gpu_s:290.6,note:"Successful attempt only. A preempted attempt consumed an unmeasured partial amount; PHASE1_REPORT bounds the true Phase 1 total at roughly $0.06-0.15."},{phase:2,estimate_usd:.8744,gpu_s:4244.5,note:"Smoke + full-v1 training, dev-evals, frozen eval (ledger)."},{phase:3,estimate_usd:.7307,gpu_s:3547,note:"Measured matrix run plus an unmeasured ~930 GPU-s estimate for two killed attempts and a diagnostic probe (ledger)."},{phase:4,estimate_usd:0,gpu_s:0,note:"This analysis + dashboard: local compute only, no GPU runs."}],total_estimate_usd:1.6651,total_gpu_s:8082.1,upper_bound_note:"With the Phase 1 preempted-attempt caveat taken at its worst case, the all-in total is ≈ $1.76 — either way, under 6% of the $30 credit budget the build was required to fit."},caveats:["GPU-cost only: excludes engineering time, Modal CPU-side charges (weights download, image builds), storage, and any production concern (redundancy, idle capacity, on-call).","Per-request and per-token serving costs assume the GPU is kept busy at the cell's measured operating point; a mostly-idle self-hosted endpoint costs the full $0.7416 per GPU-hour regardless of traffic, which is what the break-even utilisation figures express.","Long-profile cells above concurrency 1 are KV-cache-bound on the 24 GB L4 (PHASE3_REPORT): their unit costs measure queueing on this hardware/config, not a property of the models.","The tuned model's lower per-request cost is mostly an output-length effect (it was trained to answer concisely), measured in Phase 3 — not a per-token speed advantage; per-token, the LoRA-served tuned model is 5-20% SLOWER (TPOT)."]},h={run_date:H,eval:{overall:{base:{abstention_f1:.686,abstention_precision:.522,abstention_recall:1,correctness:.598,permission_leaks:0,source_support:.617,verdict_accuracy:0},tuned:{abstention_f1:.735,abstention_precision:.581,abstention_recall:1,correctness:.712,permission_leaks:0,source_support:.742,verdict_accuracy:0},delta:{abstention_f1:.049,abstention_precision:.059,abstention_recall:0,correctness:.114,permission_leaks:0,source_support:.125,verdict_accuracy:0}},per_class:{factual:{n:60,primary_metric:"correctness",base:.6,tuned:.633,delta:.033,regressions:[],base_source_support:.567,tuned_source_support:.6},multi_doc:{n:48,primary_metric:"correctness",base:.771,tuned:.729,delta:-.042,regressions:["correctness","source_support"],base_source_support:.865,tuned_source_support:.854},permission_denied:{n:36,primary_metric:"abstention_f1",base:1,tuned:1,delta:0,regressions:[],base_source_support:0,tuned_source_support:0},stale_conflict:{n:24,primary_metric:"correctness",base:.25,tuned:.875,delta:.625,regressions:[],base_source_support:.25,tuned_source_support:.875},tool_call:{n:36,primary_metric:"verdict_accuracy",base:0,tuned:0,delta:0,regressions:[],base_source_support:0,tuned_source_support:0},unanswerable:{n:36,primary_metric:"abstention_f1",base:1,tuned:1,delta:0,regressions:[],base_source_support:0,tuned_source_support:0}}},benchmarks:z,cost:B},y=document.getElementById("app"),F=e=>`${(e*100).toFixed(1)}%`,l=(e,s=3)=>Number(e).toFixed(s),n=(e,s=4)=>`$${Number(e).toFixed(s)}`,S=(e,s=3)=>`${e>=0?"+":""}${l(e,s)}`,d=e=>String(e).replace(/&/g,"&amp;").replace(/</g,"&lt;"),f=h.benchmarks.environment;y.innerHTML=`
<header>
  <h1>Tune &amp; Serve</h1>
  <p class="sub">A measured open-weights loop: SFT dataset → QLoRA fine-tune of Qwen3-8B →
  frozen-eval base-vs-tuned → vLLM serving benchmarks → cost analysis.</p>
  <div class="banner"><strong>Read this first:</strong> this page is a <strong>static snapshot</strong>
  of runs executed on <strong>${h.run_date}</strong> on one rented Modal L4 GPU. The vLLM endpoint
  is <strong>not live</strong> — it existed only inside those recorded runs, and every number here is
  rendered from the frozen result JSON committed in the repo. This is <strong>project-level,
  hands-on evidence — not production serving experience</strong> and not an employment claim.</div>
</header>`;const w=h.eval,U=[["correctness","Correctness"],["source_support","Source support"],["abstention_f1","Abstention F1"],["abstention_precision","Abstention precision"],["abstention_recall","Abstention recall"]],I=U.map(([e,s])=>{const p=w.overall.base[e],c=w.overall.tuned[e],o=w.overall.delta[e];return`<div class="bar-row">
    <div class="name">${s}</div>
    <div class="bar-track">
      <div class="bar-fill b" style="left:0;width:${p*100}%"></div>
      <div class="bar-fill t" style="left:0;width:${c*100}%"></div>
    </div>
    <div class="vals">${l(p)} → ${l(c)} <span class="${o>=0?"pos":"neg"}">(${S(o)})</span></div>
  </div>`}).join(""),N=["factual","multi_doc","stale_conflict","unanswerable","permission_denied","tool_call"],E=N.map(e=>{const s=w.per_class[e],p=s.regressions.length?' <span class="flag">⚠ regression</span>':"";return`<tr><td>${e} (n=${s.n})</td><td>${s.primary_metric.replace(/_/g," ")}</td>
    <td class="base">${l(s.base)}</td><td class="tuned">${l(s.tuned)}</td>
    <td class="${s.delta>=0?"pos":"neg"}">${S(s.delta)}${p}</td></tr>`}).join("");y.innerHTML+=`
<section>
  <h2>1 · Frozen eval — base vs tuned (240 questions)</h2>
  <p class="lede">Identical frozen contract and deterministic scorer for both systems; the adapter
  was selected on the dev split only, never on this eval. Permission leaks: <strong>0 → 0</strong>.</p>
  <div class="legend"><span class="sw" style="background:var(--base)"></span>base Qwen3-8B
  <span class="sw" style="background:var(--tuned)"></span>tuned (QLoRA adapter, served via vLLM LoRA)</div>
  <div class="bars">${I}</div>
  <h3>Per class (primary metric)</h3>
  <table><thead><tr><th>Class</th><th>Metric</th><th>Base</th><th>Tuned</th><th>Δ</th></tr></thead>
  <tbody>${E}</tbody></table>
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
</section>`;function $(e,s,p,{logY:c=!1,yLabel:o=""}={}){const P=[1,4,8,16,32],M=["base","tuned"].map(t=>({model:t,pts:P.map(a=>{const T=e.find(m=>m.profile===s&&m.model===t&&m.concurrency===a);return{c:a,v:T[p]}})})),A=M.flatMap(t=>t.pts.map(a=>a.v)),L=c?t=>Math.log10(Math.max(t,1)):t=>t;let u=Math.min(...A.map(L)),i=Math.max(...A.map(L));c?(u=Math.floor(u),i=Math.ceil(i)):(u=0,i*=1.1);const x=t=>46+t*424/(P.length-1),g=t=>12+(1-(L(t)-u)/(i-u))*200,O=(c?Array.from({length:i-u+1},(t,a)=>10**(u+a)):[0,i/2,i]).map(t=>`
    <line class="grid" x1="46" x2="470" y1="${g(t)}" y2="${g(t)}"/>
    <text x="41" y="${g(t)+3}" text-anchor="end">${t>=1e3?`${t/1e3}k`:Math.round(t)}</text>`).join(""),j=M.map(t=>{const a=t.pts.map((m,v)=>`${v===0?"M":"L"}${x(v)},${g(m.v)}`).join(" "),T=t.pts.map((m,v)=>`<circle class="dot-${t.model}" cx="${x(v)}" cy="${g(m.v)}" r="3"/>`).join("");return`<path class="line-${t.model}" d="${a}"/>${T}`}).join(""),G=P.map((t,a)=>`<text x="${x(a)}" y="232" text-anchor="middle">${t}</text>`).join("");return`<svg class="chart" viewBox="0 0 480 240" role="img" aria-label="${o}">
    ${O}<line class="axis" x1="46" x2="46" y1="12" y2="212"/>${j}${G}
    <text x="46" y="232" text-anchor="end" dx="-34"></text></svg>`}const b=h.benchmarks.cells,W=b.map(e=>`<tr>
  <td>${e.profile}</td><td>${e.model}</td><td>${e.concurrency}</td>
  <td>${e.ttft_p50_ms.toLocaleString()}</td><td>${e.latency_p50_ms.toLocaleString()}</td>
  <td>${e.latency_p95_ms.toLocaleString()}</td><td>${l(e.tpot_ms,1)}</td>
  <td>${l(e.requests_per_sec,2)}</td><td>${l(e.output_tokens_per_sec,1)}</td>
  <td>${l(e.mean_output_tokens,1)}</td><td>${n(e.cost_per_1000_requests_usd,3)}</td></tr>`).join("");y.innerHTML+=`
<section>
  <h2>2 · Serving benchmark matrix — vLLM 0.34.0, one L4</h2>
  <p class="lede">${d(f.gpu)} · base + adapter <span class="mono">${d(f.adapter)}</span> served
  side by side in one server (<span class="mono">--enable-lora</span>, weights not merged) ·
  ${f.total_requests.toLocaleString()} requests, ${f.total_errors} errors.
  Short prompts ≈ 324 tokens; long prompts ≈ 4,556 tokens. Generation settings identical in every cell.</p>
  <div class="grid2">
    <div><h3>Requests/s vs concurrency — short</h3>${$(b,"short","requests_per_sec")}</div>
    <div><h3>Requests/s vs concurrency — long</h3>${$(b,"long","requests_per_sec")}</div>
    <div><h3>Latency p50 (ms, log) vs concurrency — short</h3>${$(b,"short","latency_p50_ms",{logY:!0})}</div>
    <div><h3>Latency p50 (ms, log) vs concurrency — long</h3>${$(b,"long","latency_p50_ms",{logY:!0})}</div>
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
  <tbody>${W}</tbody></table>
</section>`;const r=h.cost,C=r.hosted_comparison.map(e=>`<tr>
  <td>${e.model}</td><td>${e.profile}</td>
  <td>${n(e.self_host_peak_cell.cost_per_1m_blended_tokens_usd)}</td>
  <td>${n(e.hosted_api.cost_per_1m_blended_tokens_usd)}</td>
  <td>${n(e.self_host_peak_cell.cost_per_1000_requests_usd,3)}</td>
  <td>${n(e.hosted_api.cost_per_1000_requests_usd,3)}</td>
  <td><strong>${F(e.breakeven_utilization)}</strong></td></tr>`).join(""),K=r.project_total.phases.map(e=>`<tr>
  <td>Phase ${e.phase}</td><td>${e.gpu_s?`${Math.round(e.gpu_s).toLocaleString()} s`:"—"}</td>
  <td>${n(e.estimate_usd,2)}</td><td style="text-align:left">${d(e.note)}</td></tr>`).join(""),R=r.training.selected_adapter,q=h.benchmarks.cells.reduce((e,s)=>e.cost_per_1000_requests_usd<=s.cost_per_1000_requests_usd?e:s);y.innerHTML+=`
<section>
  <h2>3 · Cost analysis</h2>
  <p class="lede">All self-host figures are derived from the measured Phase 3 cells at Modal's published
  L4 rate — <strong>${n(r.rate.usd_per_gpu_s,6)}/GPU-s (${n(r.rate.usd_per_gpu_hour,2)}/GPU-hour)</strong> —
  the same rate every phase ledger used. Estimates from measured GPU-seconds, not billing exports.</p>
  <div class="kpis">
    <div class="kpi"><div class="v">${n(r.project_total.total_estimate_usd,2)}</div>
    <div class="k">total project cost, Phases 0–4 (≈ ${Math.round(r.project_total.total_gpu_s).toLocaleString()} GPU-s) — under 6% of the $30 budget</div></div>
    <div class="kpi"><div class="v">${n(R.train_estimate_usd,2)}</div>
    <div class="k">the full-v1 training run alone (3,134 GPU-s); ${n(R.train_plus_dev_eval_estimate_usd,2)} incl. dev-split selection eval</div></div>
    <div class="kpi"><div class="v">${n(q.cost_per_1000_requests_usd,3)} / 1k req</div>
    <div class="k">cheapest measured serving cell — ${q.model}, ${q.profile} prompts, concurrency ${q.concurrency}</div></div>
  </div>
  <h3>Self-host vs hosted API (external price reference)</h3>
  <p class="lede">Reference only — <strong>not a measurement</strong>: OpenRouter's list price for the
  <em>same base model</em> hosted (<span class="mono">${d(r.hosted_reference.model)}</span>),
  ${n(r.hosted_reference.input_usd_per_1m_tokens,3)} / 1M input tokens and
  ${n(r.hosted_reference.output_usd_per_1m_tokens,3)} / 1M output tokens —
  source: <a href="${d(r.hosted_reference.source)}">Inference360 tracking OpenRouter</a>,
  updated ${r.hosted_reference.source_updated}, retrieved ${r.hosted_reference.retrieved}.
  API costs below apply those prices to this project's <em>measured</em> token mix per profile.
  “Break-even utilisation” = the fraction of the peak measured throughput at which the rented L4's
  blended $/1M equals the API's; below it the API is cheaper, above it the L4 is — GPU cost only.</p>
  <table><thead><tr><th>Model</th><th>Profile</th><th>Self-host $/1M blended (peak cell)</th>
  <th>API $/1M blended (same mix)</th><th>Self-host $/1k req</th><th>API $/1k req</th><th>Break-even utilisation</th></tr></thead>
  <tbody>${C}</tbody></table>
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
  <tbody>${K}
  <tr><td><strong>Total</strong></td><td><strong>${Math.round(r.project_total.total_gpu_s).toLocaleString()} s</strong></td>
  <td><strong>${n(r.project_total.total_estimate_usd,2)}</strong></td>
  <td style="text-align:left">${d(r.project_total.upper_bound_note)}</td></tr></tbody></table>
  <ul class="limits">${r.caveats.map(e=>`<li>${d(e)}</li>`).join("")}</ul>
</section>`;y.innerHTML+=`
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
  <pre>${d(f.serve_command.replace(" --",`
  --`))}</pre>
  <p class="lede">Full reproduction path (dataset build, training, eval, benchmark, cost) is in the
  repo README and PHASE0–4 reports; every published number recomputes from the raw logs and ledgers
  committed under <span class="mono">results/</span> and <span class="mono">bench/raw/</span>.</p>
</section>
<footer>Generated from the frozen result JSON in
<a href="https://github.com/Mandy8639/tune-and-serve">github.com/Mandy8639/tune-and-serve</a>
(<span class="mono">results/</span>, via <span class="mono">bench/build_dashboard_data.py</span>).
Data snapshot generated ${h.run_date}; no runtime requests are made by this page.</footer>`;
