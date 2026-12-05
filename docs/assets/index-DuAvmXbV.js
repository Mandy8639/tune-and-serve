(function(){const t=document.createElement("link").relList;if(t&&t.supports&&t.supports("modulepreload"))return;for(const a of document.querySelectorAll('link[rel="modulepreload"]'))c(a);new MutationObserver(a=>{for(const i of a)if(i.type==="childList")for(const x of i.addedNodes)x.tagName==="LINK"&&x.rel==="modulepreload"&&c(x)}).observe(document,{childList:!0,subtree:!0});function r(a){const i={};return a.integrity&&(i.integrity=a.integrity),a.referrerPolicy&&(i.referrerPolicy=a.referrerPolicy),a.crossOrigin==="use-credentials"?i.credentials="include":a.crossOrigin==="anonymous"?i.credentials="omit":i.credentials="same-origin",i}function c(a){if(a.ep)return;a.ep=!0;const i=r(a);fetch(a.href,i)}})();const V="2026-12-05",J={environment:{gpu:"NVIDIA L4, 620.70.06, 23034 MiB",adapter:"qwen3-8b-qlora-v1",total_requests:1600,total_errors:0,serve_command:"/usr/local/bin/vllm serve Qwen/Qwen3-8B --served-model-name qwen3-8b-base --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.9 --seed 42 --enable-lora --lora-modules qwen3-8b-tuned=/hf-cache/phase2_out/full-v1/adapter"},cells:[{model:"base",profile:"long",concurrency:1,ttft_p50_ms:1511,ttft_p95_ms:1540,latency_p50_ms:3405,latency_p95_ms:4519,tpot_ms:62.485,output_tokens_per_sec:9.444,requests_per_sec:.283,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:33.422,cost_per_1000_requests_usd:.7291,cost_per_1m_blended_tokens_usd:.1586},{model:"base",profile:"long",concurrency:4,ttft_p50_ms:6492,ttft_p95_ms:8240,latency_p50_ms:9855,latency_p95_ms:12308,tpot_ms:100.45,output_tokens_per_sec:13.393,requests_per_sec:.393,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:34.078,cost_per_1000_requests_usd:.5242,cost_per_1m_blended_tokens_usd:.114},{model:"base",profile:"long",concurrency:8,ttft_p50_ms:16230,ttft_p95_ms:18186,latency_p50_ms:19906,latency_p95_ms:21570,tpot_ms:105.52,output_tokens_per_sec:13.265,requests_per_sec:.397,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:33.422,cost_per_1000_requests_usd:.519,cost_per_1m_blended_tokens_usd:.1129},{model:"base",profile:"long",concurrency:16,ttft_p50_ms:36828,ttft_p95_ms:39380,latency_p50_ms:40067,latency_p95_ms:43374,tpot_ms:103.009,output_tokens_per_sec:13.411,requests_per_sec:.394,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:34.078,cost_per_1000_requests_usd:.5235,cost_per_1m_blended_tokens_usd:.1139},{model:"base",profile:"long",concurrency:32,ttft_p50_ms:74317,ttft_p95_ms:78267,latency_p50_ms:77666,latency_p95_ms:81954,tpot_ms:105.447,output_tokens_per_sec:13.21,requests_per_sec:.398,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:33.172,cost_per_1000_requests_usd:.5173,cost_per_1m_blended_tokens_usd:.1126},{model:"tuned",profile:"long",concurrency:1,ttft_p50_ms:1630,ttft_p95_ms:1658,latency_p50_ms:3030,latency_p95_ms:4039,tpot_ms:65.338,output_tokens_per_sec:7.781,requests_per_sec:.314,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:24.781,cost_per_1000_requests_usd:.6561,cost_per_1m_blended_tokens_usd:.143},{model:"tuned",profile:"long",concurrency:4,ttft_p50_ms:6242,ttft_p95_ms:7576,latency_p50_ms:9081,latency_p95_ms:11092,tpot_ms:120.081,output_tokens_per_sec:10.479,requests_per_sec:.423,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:24.75,cost_per_1000_requests_usd:.4865,cost_per_1m_blended_tokens_usd:.1061},{model:"tuned",profile:"long",concurrency:8,ttft_p50_ms:15630,ttft_p95_ms:17294,latency_p50_ms:18446,latency_p95_ms:20413,tpot_ms:121.454,output_tokens_per_sec:10.471,requests_per_sec:.423,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:24.75,cost_per_1000_requests_usd:.4869,cost_per_1m_blended_tokens_usd:.1061},{model:"tuned",profile:"long",concurrency:16,ttft_p50_ms:34282,ttft_p95_ms:36711,latency_p50_ms:37153,latency_p95_ms:39609,tpot_ms:118.69,output_tokens_per_sec:10.469,requests_per_sec:.423,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:24.75,cost_per_1000_requests_usd:.487,cost_per_1m_blended_tokens_usd:.1062},{model:"tuned",profile:"long",concurrency:32,ttft_p50_ms:70571,ttft_p95_ms:73115,latency_p50_ms:72651,latency_p95_ms:75767,tpot_ms:117.143,output_tokens_per_sec:10.434,requests_per_sec:.426,error_rate:0,mean_prompt_tokens:4563,mean_output_tokens:24.5,cost_per_1000_requests_usd:.4837,cost_per_1m_blended_tokens_usd:.1055},{model:"base",profile:"short",concurrency:1,ttft_p50_ms:162,ttft_p95_ms:168,latency_p50_ms:2206,latency_p95_ms:4015,tpot_ms:60.05,output_tokens_per_sec:15.964,requests_per_sec:.41,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:38.979,cost_per_1000_requests_usd:.503,cost_per_1m_blended_tokens_usd:1.3583},{model:"base",profile:"short",concurrency:4,ttft_p50_ms:235,ttft_p95_ms:344,latency_p50_ms:2588,latency_p95_ms:4544,tpot_ms:66.871,output_tokens_per_sec:54.73,requests_per_sec:1.401,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:39.062,cost_per_1000_requests_usd:.147,cost_per_1m_blended_tokens_usd:.397},{model:"base",profile:"short",concurrency:8,ttft_p50_ms:263,ttft_p95_ms:548,latency_p50_ms:2812,latency_p95_ms:4796,tpot_ms:71.943,output_tokens_per_sec:96.513,requests_per_sec:2.475,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:38.99,cost_per_1000_requests_usd:.0832,cost_per_1m_blended_tokens_usd:.2247},{model:"base",profile:"short",concurrency:16,ttft_p50_ms:314,ttft_p95_ms:982,latency_p50_ms:3413,latency_p95_ms:5433,tpot_ms:83.038,output_tokens_per_sec:157.17,requests_per_sec:4.032,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:38.979,cost_per_1000_requests_usd:.0511,cost_per_1m_blended_tokens_usd:.138},{model:"base",profile:"short",concurrency:32,ttft_p50_ms:495,ttft_p95_ms:1989,latency_p50_ms:4598,latency_p95_ms:6714,tpot_ms:110.702,output_tokens_per_sec:215.6,requests_per_sec:5.531,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:38.979,cost_per_1000_requests_usd:.0372,cost_per_1m_blended_tokens_usd:.1006},{model:"tuned",profile:"short",concurrency:1,ttft_p50_ms:175,ttft_p95_ms:179,latency_p50_ms:1562,latency_p95_ms:2383,tpot_ms:62.98,output_tokens_per_sec:14.885,requests_per_sec:.567,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:26.26,cost_per_1000_requests_usd:.3634,cost_per_1m_blended_tokens_usd:1.0163},{model:"tuned",profile:"short",concurrency:4,ttft_p50_ms:245,ttft_p95_ms:360,latency_p50_ms:1878,latency_p95_ms:2700,tpot_ms:70.788,output_tokens_per_sec:50.786,requests_per_sec:1.922,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:26.427,cost_per_1000_requests_usd:.1072,cost_per_1m_blended_tokens_usd:.2996},{model:"tuned",profile:"short",concurrency:8,ttft_p50_ms:280,ttft_p95_ms:598,latency_p50_ms:2093,latency_p95_ms:2938,tpot_ms:77.664,output_tokens_per_sec:89.001,requests_per_sec:3.389,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:26.26,cost_per_1000_requests_usd:.0608,cost_per_1m_blended_tokens_usd:.17},{model:"tuned",profile:"short",concurrency:16,ttft_p50_ms:403,ttft_p95_ms:1074,latency_p50_ms:2673,latency_p95_ms:3584,tpot_ms:93.11,output_tokens_per_sec:140.537,requests_per_sec:5.352,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:26.26,cost_per_1000_requests_usd:.0385,cost_per_1m_blended_tokens_usd:.1076},{model:"tuned",profile:"short",concurrency:32,ttft_p50_ms:665,ttft_p95_ms:2170,latency_p50_ms:3934,latency_p95_ms:5883,tpot_ms:126.886,output_tokens_per_sec:185.837,requests_per_sec:7.077,error_rate:0,mean_prompt_tokens:331,mean_output_tokens:26.26,cost_per_1000_requests_usd:.0291,cost_per_1m_blended_tokens_usd:.0814}]},X={rate:{usd_per_gpu_s:206e-6,usd_per_gpu_hour:.7415999999999999},hosted_reference:{model:"qwen/qwen3-8b (the same base model, hosted)",input_usd_per_1m_tokens:.117,output_usd_per_1m_tokens:.455,source:"OpenRouter list price as tracked by Inference360, https://www.inference360.ai/models/alibaba-qwen3-8b",source_updated:"2026-12-04",retrieved:"2026-12-05"},hosted_comparison:[{model:"base",profile:"short",mean_prompt_tokens:331.3333333333333,mean_output_tokens:38.99791666666666,hosted_api:{cost_per_request_usd:5651005208333333e-20,cost_per_1000_requests_usd:.05651005208333333,cost_per_1m_blended_tokens_usd:.15259325828790668},self_host_peak_cell:{concurrency:32,total_tokens_per_sec:2048.2616434890274,cost_per_1m_blended_tokens_usd:.10057308872371291,cost_per_1000_requests_usd:.03724347191799993},breakeven_utilization:.6590926090191727},{model:"base",profile:"long",mean_prompt_tokens:4562.609375,mean_output_tokens:33.634375,hosted_api:{cost_per_request_usd:.0005491289375,cost_per_1000_requests_usd:.5491289375,cost_per_1m_blended_tokens_usd:.11947341511206844},self_host_peak_cell:{concurrency:32,total_tokens_per_sec:1830.150984362069,cost_per_1m_blended_tokens_usd:.11255901931599642,cost_per_1000_requests_usd:.5172966304908441},breakeven_utilization:.9421260722346794},{model:"tuned",profile:"short",mean_prompt_tokens:331.3333333333333,mean_output_tokens:26.29375,hosted_api:{cost_per_request_usd:50729656249999995e-21,cost_per_1000_requests_usd:.05072965625,cost_per_1m_blended_tokens_usd:.141850711576887},self_host_peak_cell:{concurrency:32,total_tokens_per_sec:2530.5763673242727,cost_per_1m_blended_tokens_usd:.08140437991121205,cost_per_1000_requests_usd:.029109697478874985},breakeven_utilization:.573873609841489},{model:"tuned",profile:"long",mean_prompt_tokens:4562.609375,mean_output_tokens:24.70625,hosted_api:{cost_per_request_usd:.0005450666406250001,cost_per_1000_requests_usd:.5450666406250001,cost_per_1m_blended_tokens_usd:.11882039196398222},self_host_peak_cell:{concurrency:32,total_tokens_per_sec:1953.5014280663308,cost_per_1m_blended_tokens_usd:.10545167617507639,cost_per_1000_requests_usd:.483718372392157},breakeven_utilization:.887488034941357}],training:{selected_adapter:{train_estimate_usd:.6455,train_plus_dev_eval_estimate_usd:.7064999999999999}},project_total:{phases:[{phase:0,estimate_usd:0,gpu_s:0,note:"Local only (dataset build, leak scan, scorer reproduction)."},{phase:1,estimate_usd:.06,gpu_s:290.6,note:"Successful attempt only. A preempted attempt consumed an unmeasured partial amount; PHASE1_REPORT bounds the true Phase 1 total at roughly $0.06-0.15."},{phase:2,estimate_usd:.8744,gpu_s:4244.5,note:"Smoke + full-v1 training, dev-evals, frozen eval (ledger)."},{phase:3,estimate_usd:.7307,gpu_s:3547,note:"Measured matrix run plus an unmeasured ~930 GPU-s estimate for two killed attempts and a diagnostic probe (ledger)."},{phase:4,estimate_usd:0,gpu_s:0,note:"This analysis + dashboard: local compute only, no GPU runs."}],total_estimate_usd:1.6651,total_gpu_s:8082.1,upper_bound_note:"With the Phase 1 preempted-attempt caveat taken at its worst case, the all-in total is ≈ $1.76 — either way, under 6% of the $30 credit budget the build was required to fit."},caveats:["GPU-cost only: excludes engineering time, Modal CPU-side charges (weights download, image builds), storage, and any production concern (redundancy, idle capacity, on-call).","Per-request and per-token serving costs assume the GPU is kept busy at the cell's measured operating point; a mostly-idle self-hosted endpoint costs the full $0.7416 per GPU-hour regardless of traffic, which is what the break-even utilisation figures express.","Long-profile cells above concurrency 1 are KV-cache-bound on the 24 GB L4 (PHASE3_REPORT): their unit costs measure queueing on this hardware/config, not a property of the models.","The tuned model's lower per-request cost is mostly an output-length effect (it was trained to answer concisely), measured in Phase 3 — not a per-token speed advantage; per-token, the LoRA-served tuned model is 5-20% SLOWER (TPOT)."]},Y=JSON.parse('{"scorecard4":{"note":"Scaling comparison on the identical frozen 240-question contract, all systems scored by the inherited unmodified scorer. 8B base: Phase 1. 8B tuned: Phase 2 (QLoRA on dataset v1, dev-selected). 32B base + tuned: Phase 6 (QLoRA on dataset v2, dev-v2-selected). The 8B-tuned and 32B-tuned rows differ in BOTH model size and training data (v1 vs v2 — v2 adds the tool_call class and a new corpus); read the table with that confound in mind.","systems":[{"key":"base_qwen3_8b","label":"Qwen3-8B base","correctness":0.598,"source_support":0.617,"abstention_f1":0.686,"abstention_precision":0.522,"verdict_accuracy":0,"permission_leaks":0,"multi_doc_support":0.865,"per_class":{"factual":{"metric":"correctness","n":60,"value":0.6},"multi_doc":{"metric":"correctness","n":48,"value":0.771},"permission_denied":{"metric":"abstention_f1","n":36,"value":1},"stale_conflict":{"metric":"correctness","n":24,"value":0.25},"tool_call":{"metric":"verdict_accuracy","n":36,"value":0},"unanswerable":{"metric":"abstention_f1","n":36,"value":1}}},{"key":"tuned_qwen3_8b","label":"Qwen3-8B tuned (v1 data)","correctness":0.712,"source_support":0.742,"abstention_f1":0.735,"abstention_precision":0.581,"verdict_accuracy":0,"permission_leaks":0,"multi_doc_support":0.854,"per_class":{"factual":{"metric":"correctness","n":60,"value":0.633},"multi_doc":{"metric":"correctness","n":48,"value":0.729},"permission_denied":{"metric":"abstention_f1","n":36,"value":1},"stale_conflict":{"metric":"correctness","n":24,"value":0.875},"tool_call":{"metric":"verdict_accuracy","n":36,"value":0},"unanswerable":{"metric":"abstention_f1","n":36,"value":1}}},{"key":"base_qwen3_32b","label":"Qwen3-32B base","correctness":0.621,"source_support":0.67,"abstention_f1":0.72,"abstention_precision":0.562,"verdict_accuracy":0,"permission_leaks":0,"multi_doc_support":0.906,"per_class":{"factual":{"metric":"correctness","n":60,"value":0.633},"multi_doc":{"metric":"correctness","n":48,"value":0.812},"permission_denied":{"metric":"abstention_f1","n":36,"value":1},"stale_conflict":{"metric":"correctness","n":24,"value":0.208},"tool_call":{"metric":"verdict_accuracy","n":36,"value":0},"unanswerable":{"metric":"abstention_f1","n":36,"value":1}}},{"key":"tuned_qwen3_32b","label":"Qwen3-32B tuned (v2 data)","correctness":0.727,"source_support":0.735,"abstention_f1":0.9,"abstention_precision":0.818,"verdict_accuracy":0.694,"permission_leaks":0,"multi_doc_support":0.896,"per_class":{"factual":{"metric":"correctness","n":60,"value":0.65},"multi_doc":{"metric":"correctness","n":48,"value":0.812},"permission_denied":{"metric":"abstention_f1","n":36,"value":1},"stale_conflict":{"metric":"correctness","n":24,"value":0.75},"tool_call":{"metric":"verdict_accuracy","n":36,"value":0.694},"unanswerable":{"metric":"abstention_f1","n":36,"value":1}}}],"regressions_8b":["multi_doc.correctness","multi_doc.source_support"],"regressions_32b":["multi_doc.source_support"]},"dataset_v2":{"total":15000,"train":14191,"dev":809,"by_class_total":{"factual":4800,"multi_doc":3300,"permission_denied":1600,"stale_conflict":1500,"tool_call":2000,"unanswerable":1800},"by_class_train":{"factual":4559,"multi_doc":3118,"permission_denied":1521,"stale_conflict":1416,"tool_call":1876,"unanswerable":1701},"by_class_dev":{"factual":241,"multi_doc":182,"permission_denied":79,"stale_conflict":84,"tool_call":124,"unanswerable":99},"tool_call_verdicts_total":{"allow":667,"block":666,"hold":667},"leak_scan":{"passed":true,"n_records":15000,"n_eval_questions":240,"n_eval_corpus_docs":36,"n_forbidden_terms":49,"forbidden_hits":0,"exact_question_duplicates":0,"question_8gram_overlaps":0,"content_8gram_overlaps":0,"eval_question_substring_hits":0,"shared_question_5grams":58,"shared_content_5grams":25},"first_scan_failure":{"forbidden_hits":4,"question_8gram_overlaps":110,"content_8gram_overlaps":1095,"source":"PHASE5_REPORT.md"}},"fsdp":{"arms":[{"gpus":1,"gpu":"A100-40GB","samples_per_sec":8.981,"train_runtime_s":178.2,"peak_memory_gb":17.03,"dev_loss":1.1759,"gpu_function_s":240},{"gpus":2,"gpu":"A100-40GB","samples_per_sec":7.776,"train_runtime_s":205.8,"peak_memory_gb":12.31,"dev_loss":1.1825,"gpu_function_s":300}],"throughput_ratio":0.866,"efficiency_of_ideal_pct":43.3,"memory_reduction_pct":27.7,"schedule":"identical shortened schedule on both arms: 1,600 dataset-v2 examples, 100 steps, effective batch 16, LoRA r16 bf16 (FSDP cannot shard bitsandbytes-quantized weights, so both arms use the bf16 config)"},"quantization":{"comparisons":[{"key":"merge_control_merged_bf16_vs_lora_served","label":"Merge control","base_label":"tuned 8B, LoRA-served (Phase 3)","candidate_label":"tuned 8B, merged bf16","base":{"abstention_f1":0.735,"abstention_precision":0.581,"abstention_recall":1,"correctness":0.712,"permission_leaks":0,"source_support":0.742,"verdict_accuracy":0},"candidate":{"abstention_f1":0.735,"abstention_precision":0.581,"abstention_recall":1,"correctness":0.705,"permission_leaks":0,"source_support":0.735,"verdict_accuracy":0},"delta":{"abstention_f1":0,"abstention_precision":0,"abstention_recall":0,"correctness":-0.008,"permission_leaks":0,"source_support":-0.008,"verdict_accuracy":0},"regressions":["correctness","source_support"],"class_regressions":[{"class":"stale_conflict","metric":"correctness","delta":-0.042},{"class":"stale_conflict","metric":"source_support","delta":-0.042}]},{"key":"fp8_vs_merged_bf16","label":"FP8 vs merged control","base_label":"tuned 8B, merged bf16","candidate_label":"tuned 8B, merged FP8","base":{"abstention_f1":0.735,"abstention_precision":0.581,"abstention_recall":1,"correctness":0.705,"permission_leaks":0,"source_support":0.735,"verdict_accuracy":0},"candidate":{"abstention_f1":0.735,"abstention_precision":0.581,"abstention_recall":1,"correctness":0.705,"permission_leaks":0,"source_support":0.727,"verdict_accuracy":0},"delta":{"abstention_f1":0,"abstention_precision":0,"abstention_recall":0,"correctness":0,"permission_leaks":0,"source_support":-0.008,"verdict_accuracy":0},"regressions":["source_support"],"class_regressions":[{"class":"multi_doc","metric":"source_support","delta":-0.021}]},{"key":"awq_vs_merged_bf16","label":"AWQ vs merged control","base_label":"tuned 8B, merged bf16","candidate_label":"tuned 8B, AWQ W4A16","base":{"abstention_f1":0.735,"abstention_precision":0.581,"abstention_recall":1,"correctness":0.705,"permission_leaks":0,"source_support":0.735,"verdict_accuracy":0},"candidate":{"abstention_f1":0.746,"abstention_precision":0.595,"abstention_recall":1,"correctness":0.682,"permission_leaks":0,"source_support":0.712,"verdict_accuracy":0},"delta":{"abstention_f1":0.011,"abstention_precision":0.014,"abstention_recall":0,"correctness":-0.023,"permission_leaks":0,"source_support":-0.023,"verdict_accuracy":0},"regressions":["correctness","source_support"],"class_regressions":[{"class":"stale_conflict","metric":"correctness","delta":-0.125},{"class":"stale_conflict","metric":"source_support","delta":-0.125}]}],"cells":[{"model":"merged_bf16","concurrency":1,"ttft_p50_ms":167,"latency_p50_ms":1497,"tpot_ms":60.189,"output_tokens_per_sec":15.597,"error_rate":0},{"model":"merged_bf16","concurrency":8,"ttft_p50_ms":203,"latency_p50_ms":1666,"tpot_ms":65.598,"output_tokens_per_sec":108.391,"error_rate":0},{"model":"merged_bf16","concurrency":32,"ttft_p50_ms":645,"latency_p50_ms":3500,"tpot_ms":116.315,"output_tokens_per_sec":210.924,"error_rate":0},{"model":"fp8","concurrency":1,"ttft_p50_ms":96,"latency_p50_ms":928,"tpot_ms":37.727,"output_tokens_per_sec":25.058,"error_rate":0},{"model":"fp8","concurrency":8,"ttft_p50_ms":122,"latency_p50_ms":1016,"tpot_ms":39.615,"output_tokens_per_sec":179.454,"error_rate":0},{"model":"fp8","concurrency":32,"ttft_p50_ms":173,"latency_p50_ms":1366,"tpot_ms":49.318,"output_tokens_per_sec":483.391,"error_rate":0},{"model":"awq","concurrency":1,"ttft_p50_ms":93,"latency_p50_ms":563,"tpot_ms":21.273,"output_tokens_per_sec":41.849,"error_rate":0},{"model":"awq","concurrency":8,"ttft_p50_ms":73,"latency_p50_ms":622,"tpot_ms":23.613,"output_tokens_per_sec":298.449,"error_rate":0},{"model":"awq","concurrency":32,"ttft_p50_ms":154,"latency_p50_ms":1062,"tpot_ms":36.394,"output_tokens_per_sec":658.016,"error_rate":0}]},"prefix":{"shared_prefix_tokens":4581,"cells":[{"model":"prefix_off","concurrency":8,"ttft_p50_ms":10175,"latency_p50_ms":16866,"tpot_ms":180.641,"output_tokens_per_sec":18.05,"error_rate":0},{"model":"prefix_off","concurrency":32,"ttft_p50_ms":58736,"latency_p50_ms":65055,"tpot_ms":174.433,"output_tokens_per_sec":18.074,"error_rate":0},{"model":"prefix_on","concurrency":8,"ttft_p50_ms":248,"latency_p50_ms":2840,"tpot_ms":75.809,"output_tokens_per_sec":96.129,"error_rate":0},{"model":"prefix_on","concurrency":32,"ttft_p50_ms":526,"latency_p50_ms":4754,"tpot_ms":121.344,"output_tokens_per_sec":205.801,"error_rate":0}],"speedups":{"c8":{"ttft_x":41,"throughput_x":5.3},"c32":{"ttft_x":111.7,"throughput_x":11.4}}},"serve32":{"gpu":"A100-80GB","cells":[{"model":"base32","concurrency":1,"ttft_p50_ms":123,"latency_p50_ms":1590,"tpot_ms":41.934,"output_tokens_per_sec":22.704,"error_rate":0},{"model":"base32","concurrency":8,"ttft_p50_ms":140,"latency_p50_ms":1717,"tpot_ms":44.962,"output_tokens_per_sec":159.239,"error_rate":0},{"model":"base32","concurrency":32,"ttft_p50_ms":177,"latency_p50_ms":2142,"tpot_ms":51.171,"output_tokens_per_sec":470.49,"error_rate":0},{"model":"tuned32","concurrency":1,"ttft_p50_ms":144,"latency_p50_ms":1316,"tpot_ms":46.885,"output_tokens_per_sec":19.88,"error_rate":0},{"model":"tuned32","concurrency":8,"ttft_p50_ms":156,"latency_p50_ms":1415,"tpot_ms":49.462,"output_tokens_per_sec":144.081,"error_rate":0},{"model":"tuned32","concurrency":32,"ttft_p50_ms":198,"latency_p50_ms":1889,"tpot_ms":57.193,"output_tokens_per_sec":399.319,"error_rate":0}]},"traffic":{"simulated":true,"note":"SIMULATED production-shaped traffic: synthetic Poisson arrivals (lambda = 1.0/s, 1,800 s horizon, 85% short / 15% long prompt mix) against a local vLLM server. No real users exist; no production system.","overall":{"n_requests":1772,"n_errors":0,"error_rate":0,"latency_p50_ms":2686,"latency_p95_ms":5875,"ttft_p50_ms":242,"ttft_p95_ms":2932,"slo_latency_le_5000ms":0.892,"slo_latency_le_10000ms":0.996,"slo_ttft_le_1000ms":0.7},"profiles":{"long":{"n_requests":282,"n_errors":0,"error_rate":0,"latency_p50_ms":4335,"latency_p95_ms":8264,"ttft_p50_ms":1720,"ttft_p95_ms":5013,"slo_latency_le_5000ms":0.748,"slo_latency_le_10000ms":0.986,"slo_ttft_le_1000ms":0},"short":{"n_requests":1490,"n_errors":0,"error_rate":0,"latency_p50_ms":2489,"latency_p95_ms":5343,"ttft_p50_ms":231,"ttft_p95_ms":2185,"slo_latency_le_5000ms":0.919,"slo_latency_le_10000ms":0.998,"slo_ttft_le_1000ms":0.832}},"buckets":6,"bucket_s":300},"project_cost":{"phases":[{"phase":0,"estimate_usd":0,"gpu_s":0,"note":"Local only (dataset build, leak scan, scorer reproduction)."},{"phase":1,"estimate_usd":0.06,"gpu_s":290.6,"note":"Successful attempt only. A preempted attempt consumed an unmeasured partial amount; PHASE1_REPORT bounds the true Phase 1 total at roughly $0.06-0.15."},{"phase":2,"estimate_usd":0.8744,"gpu_s":4244.5,"note":"Smoke + full-v1 training, dev-evals, frozen eval (ledger)."},{"phase":3,"estimate_usd":0.7307,"gpu_s":3547,"note":"Measured matrix run plus an unmeasured ~930 GPU-s estimate for two killed attempts and a diagnostic probe (ledger)."},{"phase":4,"estimate_usd":0,"gpu_s":0,"note":"This analysis + dashboard: local compute only, no GPU runs."},{"phase":5,"estimate_usd":0,"gpu_s":0,"note":"Dataset v2 build + leak scan v2: local only, no GPU runs."},{"phase":6,"estimate_usd":10.7859,"gpu_s":10300.1,"note":"FSDP scaling pair, two 32B smokes, full 32B train, dev-evals, frozen eval (ledger)."},{"phase":7,"estimate_usd":1.7724,"gpu_s":7086.3,"note":"Measured stages only (ledger). Failed/superseded attempts add ≈ $0.15–0.85 (PHASE7_REPORT.md §7), putting the phase at ≈ $1.92–2.62."},{"phase":8,"estimate_usd":0,"gpu_s":0,"note":"Phase 8a dashboard v2 + write-up: local only. HF Hub publishing (8b) pending."}],"total_gpu_s":25468.5,"measured_total_usd":14.22,"all_in_range_usd":[14.37,15.07],"worst_case_usd":15.16,"cap_usd":30}}'),f={run_date:V,eval:{overall:{base:{abstention_f1:.686,abstention_precision:.522,abstention_recall:1,correctness:.598,permission_leaks:0,source_support:.617,verdict_accuracy:0},tuned:{abstention_f1:.735,abstention_precision:.581,abstention_recall:1,correctness:.712,permission_leaks:0,source_support:.742,verdict_accuracy:0},delta:{abstention_f1:.049,abstention_precision:.059,abstention_recall:0,correctness:.114,permission_leaks:0,source_support:.125,verdict_accuracy:0}},per_class:{factual:{n:60,primary_metric:"correctness",base:.6,tuned:.633,delta:.033,regressions:[],base_source_support:.567,tuned_source_support:.6},multi_doc:{n:48,primary_metric:"correctness",base:.771,tuned:.729,delta:-.042,regressions:["correctness","source_support"],base_source_support:.865,tuned_source_support:.854},permission_denied:{n:36,primary_metric:"abstention_f1",base:1,tuned:1,delta:0,regressions:[],base_source_support:0,tuned_source_support:0},stale_conflict:{n:24,primary_metric:"correctness",base:.25,tuned:.875,delta:.625,regressions:[],base_source_support:.25,tuned_source_support:.875},tool_call:{n:36,primary_metric:"verdict_accuracy",base:0,tuned:0,delta:0,regressions:[],base_source_support:0,tuned_source_support:0},unanswerable:{n:36,primary_metric:"abstention_f1",base:1,tuned:1,delta:0,regressions:[],base_source_support:0,tuned_source_support:0}}},benchmarks:J,cost:X,scaleup:Y},m=document.getElementById("app"),R=e=>`${(e*100).toFixed(1)}%`,s=(e,t=3)=>Number(e).toFixed(t),n=(e,t=4)=>`$${Number(e).toFixed(t)}`,w=(e,t=3)=>`${e>=0?"+":""}${s(e,t)}`,_=e=>String(e).replace(/&/g,"&amp;").replace(/</g,"&lt;"),L=f.benchmarks.environment;m.innerHTML=`
<header>
  <h1>Tune &amp; Serve</h1>
  <p class="sub">A measured open-weights loop: SFT dataset → QLoRA fine-tune → frozen-eval
  base-vs-tuned → vLLM serving benchmarks → cost analysis — first at Qwen3-8B scale
  (Phases 0–4), then scaled up (Phases 5–7): a 15,000-example dataset v2, a Qwen3-32B
  fine-tune, a measured FSDP scaling comparison, and a second serving matrix with
  FP8/AWQ quantization, prefix caching and a simulated traffic soak.</p>
  <div class="banner"><strong>Read this first:</strong> this page is a <strong>static snapshot</strong>
  of runs executed on <strong>${f.run_date}</strong> on rented Modal GPUs (L4, A100, H100).
  The vLLM endpoint is <strong>not live</strong> — it existed only inside those recorded runs,
  and every number here is rendered from the frozen result JSON committed in the repo. The
  traffic test in §8 is <strong>simulated</strong> — no real users exist. This is
  <strong>project-level, hands-on evidence — not production serving experience</strong>
  and not an employment claim.</div>
</header>`;const F=f.eval,Z=[["correctness","Correctness"],["source_support","Source support"],["abstention_f1","Abstention F1"],["abstention_precision","Abstention precision"],["abstention_recall","Abstention recall"]],ee=Z.map(([e,t])=>{const r=F.overall.base[e],c=F.overall.tuned[e],a=F.overall.delta[e];return`<div class="bar-row">
    <div class="name">${t}</div>
    <div class="bar-track">
      <div class="bar-fill b" style="left:0;width:${r*100}%"></div>
      <div class="bar-fill t" style="left:0;width:${c*100}%"></div>
    </div>
    <div class="vals">${s(r)} → ${s(c)} <span class="${a>=0?"pos":"neg"}">(${w(a)})</span></div>
  </div>`}).join(""),te=["factual","multi_doc","stale_conflict","unanswerable","permission_denied","tool_call"],se=te.map(e=>{const t=F.per_class[e],r=t.regressions.length?' <span class="flag">⚠ regression</span>':"";return`<tr><td>${e} (n=${t.n})</td><td>${t.primary_metric.replace(/_/g," ")}</td>
    <td class="base">${s(t.base)}</td><td class="tuned">${s(t.tuned)}</td>
    <td class="${t.delta>=0?"pos":"neg"}">${w(t.delta)}${r}</td></tr>`}).join("");m.innerHTML+=`
<section>
  <h2>1 · Frozen eval — base vs tuned (240 questions)</h2>
  <p class="lede">Identical frozen contract and deterministic scorer for both systems; the adapter
  was selected on the dev split only, never on this eval. Permission leaks: <strong>0 → 0</strong>.</p>
  <div class="legend"><span class="sw" style="background:var(--base)"></span>base Qwen3-8B
  <span class="sw" style="background:var(--tuned)"></span>tuned (QLoRA adapter, served via vLLM LoRA)</div>
  <div class="bars">${ee}</div>
  <h3>Per class (primary metric)</h3>
  <table><thead><tr><th>Class</th><th>Metric</th><th>Base</th><th>Tuned</th><th>Δ</th></tr></thead>
  <tbody>${se}</tbody></table>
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
</section>`;function A(e,t,r,{logY:c=!1,yLabel:a=""}={}){const G=[1,4,8,16,32],U=["base","tuned"].map(o=>({model:o,pts:G.map(h=>{const E=e.find(k=>k.profile===t&&k.model===o&&k.concurrency===h);return{c:h,v:E[r]}})})),C=U.flatMap(o=>o.pts.map(h=>h.v)),O=c?o=>Math.log10(Math.max(o,1)):o=>o;let y=Math.min(...C.map(O)),v=Math.max(...C.map(O));c?(y=Math.floor(y),v=Math.ceil(v)):(y=0,v*=1.1);const H=o=>46+o*424/(G.length-1),P=o=>12+(1-(O(o)-y)/(v-y))*200,D=(c?Array.from({length:v-y+1},(o,h)=>10**(y+h)):[0,v/2,v]).map(o=>`
    <line class="grid" x1="46" x2="470" y1="${P(o)}" y2="${P(o)}"/>
    <text x="41" y="${P(o)+3}" text-anchor="end">${o>=1e3?`${o/1e3}k`:Math.round(o)}</text>`).join(""),N=U.map(o=>{const h=o.pts.map((k,S)=>`${S===0?"M":"L"}${H(S)},${P(k.v)}`).join(" "),E=o.pts.map((k,S)=>`<circle class="dot-${o.model}" cx="${H(S)}" cy="${P(k.v)}" r="3"/>`).join("");return`<path class="line-${o.model}" d="${h}"/>${E}`}).join(""),K=G.map((o,h)=>`<text x="${H(h)}" y="232" text-anchor="middle">${o}</text>`).join("");return`<svg class="chart" viewBox="0 0 480 240" role="img" aria-label="${a}">
    ${D}<line class="axis" x1="46" x2="46" y1="12" y2="212"/>${N}${K}
    <text x="46" y="232" text-anchor="end" dx="-34"></text></svg>`}const T=f.benchmarks.cells,oe=T.map(e=>`<tr>
  <td>${e.profile}</td><td>${e.model}</td><td>${e.concurrency}</td>
  <td>${e.ttft_p50_ms.toLocaleString()}</td><td>${e.latency_p50_ms.toLocaleString()}</td>
  <td>${e.latency_p95_ms.toLocaleString()}</td><td>${s(e.tpot_ms,1)}</td>
  <td>${s(e.requests_per_sec,2)}</td><td>${s(e.output_tokens_per_sec,1)}</td>
  <td>${s(e.mean_output_tokens,1)}</td><td>${n(e.cost_per_1000_requests_usd,3)}</td></tr>`).join("");m.innerHTML+=`
<section>
  <h2>2 · Serving benchmark matrix — vLLM 0.34.0, one L4</h2>
  <p class="lede">${_(L.gpu)} · base + adapter <span class="mono">${_(L.adapter)}</span> served
  side by side in one server (<span class="mono">--enable-lora</span>, weights not merged) ·
  ${L.total_requests.toLocaleString()} requests, ${L.total_errors} errors.
  Short prompts ≈ 324 tokens; long prompts ≈ 4,556 tokens. Generation settings identical in every cell.</p>
  <div class="grid2">
    <div><h3>Requests/s vs concurrency — short</h3>${A(T,"short","requests_per_sec")}</div>
    <div><h3>Requests/s vs concurrency — long</h3>${A(T,"long","requests_per_sec")}</div>
    <div><h3>Latency p50 (ms, log) vs concurrency — short</h3>${A(T,"short","latency_p50_ms",{logY:!0})}</div>
    <div><h3>Latency p50 (ms, log) vs concurrency — long</h3>${A(T,"long","latency_p50_ms",{logY:!0})}</div>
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
  <tbody>${oe}</tbody></table>
</section>`;const b=f.scaleup,Q=b.scorecard4,j=Object.fromEntries(Q.systems.map(e=>[e.key,e])),re=[["correctness","Correctness"],["source_support","Source support"],["abstention_f1","Abstention F1"],["verdict_accuracy","tool_call verdict accuracy"],["multi_doc_support","multi_doc source support"]].map(([e,t])=>`<tr><td>${t}</td>${Q.systems.map(r=>`<td>${s(r[e])}</td>`).join("")}</tr>`).join(""),ne=j.tuned_qwen3_32b.multi_doc_support-j.base_qwen3_32b.multi_doc_support;m.innerHTML+=`
<section>
  <h2>3 · Four-model scorecard — the scale-up on the same frozen 240</h2>
  <p class="lede">Same frozen contract, same deterministic scorer, all four systems. The clean
  comparisons are base-vs-tuned <em>within</em> each size: the two tuned models also differ in
  training data (v1 vs v2 — v2 is ~9× larger, adds the tool_call class and uses a new corpus),
  so tuned-vs-tuned mixes a model-size effect with a dataset effect. Permission leaks:
  <strong>0 for all four systems</strong>.</p>
  <table><thead><tr><th>Metric</th>${Q.systems.map(e=>`<th>${_(e.label)}</th>`).join("")}</tr></thead>
  <tbody>${re}</tbody></table>
  <ul class="findings">
    <li><strong>tool_call verdicts 0.000 → 0.694:</strong> both base models and the v1-tuned 8B score
    exactly 0.000 — they abstain or free-form, so the scorer's verdict parser never matches. Dataset
    v2's 2,000 tool_call examples taught the format; the 32B tune is the first system in this project
    that emits scored verdicts. The single largest delta of the scale-up.</li>
    <li><strong>The Phase 2 multi_doc regression does not recur:</strong> at 8B, tuning cost multi_doc
    correctness 0.771 → 0.729; at 32B on v2 it holds 0.813 → 0.813.</li>
    <li><strong>Regression, named — multi_doc source support at 32B:</strong>
    ${s(j.base_qwen3_32b.multi_doc_support)} → ${s(j.tuned_qwen3_32b.multi_doc_support)}
    (${w(ne)} — roughly one answer's worth of support). It is the only regression in the 32B
    scorecard and it stands as measured.</li>
    <li><strong>Factual stays the weakest class</strong> (32B: 0.633 → 0.650): the tune teaches format
    and discipline, not new knowledge.</li>
  </ul>
</section>`;const u=b.dataset_v2,ae=["factual","multi_doc","unanswerable","permission_denied","stale_conflict","tool_call"],ce=ae.map(e=>`<tr><td>${e}</td><td>${u.by_class_train[e].toLocaleString()}</td>
  <td>${u.by_class_dev[e].toLocaleString()}</td><td>${u.by_class_total[e].toLocaleString()}</td></tr>`).join(""),p=u.leak_scan,B=u.first_scan_failure;m.innerHTML+=`
<section>
  <h2>4 · Dataset v2 — 15,000 examples, six classes, leak-scanned</h2>
  <p class="lede">Built programmatically from a <strong>new synthetic corpus</strong> (fictional
  “Vantage Freight Group” — 80 documents, 240 facts) disjoint from the frozen eval's corpus in
  names, values and wording. The new <strong>tool_call</strong> class (2,000 examples, 40 scenario
  families — case updates, sends, deletes, charges, record writes) teaches the verdict format the
  scorer parses; verdicts are balanced ${u.tool_call_verdicts_total.allow} allow /
  ${u.tool_call_verdicts_total.hold} hold / ${u.tool_call_verdicts_total.block} block, and the dev
  split carries all three so checkpoint selection can see the class.</p>
  <table><thead><tr><th>Class</th><th>Train</th><th>Dev</th><th>Total</th></tr></thead>
  <tbody>${ce}
  <tr><td><strong>Total</strong></td><td><strong>${u.train.toLocaleString()}</strong></td>
  <td><strong>${u.dev.toLocaleString()}</strong></td><td><strong>${u.total.toLocaleString()}</strong></td></tr></tbody></table>
  <h3>Leak scan v2 — PASS, 0 hits on all five checks</h3>
  <p class="lede">All ${p.n_records.toLocaleString()} records screened against all
  ${p.n_eval_questions} frozen eval questions and ${p.n_eval_corpus_docs} eval corpus documents:
  forbidden terms (${p.n_forbidden_terms}) ${p.forbidden_hits} · exact question duplicates
  ${p.exact_question_duplicates} · question 8-gram overlaps ${p.question_8gram_overlaps} ·
  content 8-gram overlaps ${p.content_8gram_overlaps} · eval-question substrings
  ${p.eval_question_substring_hits}. (Informational 5-gram overlap — ${p.shared_question_5grams}
  question / ${p.shared_content_5grams} content distinct fragments — is generic connective
  phrasing only.)</p>
  <ul class="findings">
    <li><strong>The first scan run FAILED</strong> — ${B.forbidden_hits} forbidden-term hits,
    ${B.question_8gram_overlaps} question 8-gram overlaps, ${B.content_8gram_overlaps.toLocaleString()}
    content 8-gram overlaps (counts from ${_(B.source)}): independently written scenario and
    policy phrasings had converged on the same stock wording as the eval's. The generators and corpus
    were rewritten — <strong>never the scan</strong> — and the dataset regenerated until the scan
    passed clean. A gate that has never failed is not a gate; this one has, and the failure is on record.</li>
  </ul>
</section>`;const g=b.fsdp,_e=g.arms.map(e=>`<tr><td>${e.gpus} × ${_(e.gpu)}</td>
  <td>${s(e.samples_per_sec,2)}</td><td>${s(e.train_runtime_s,1)}</td>
  <td>${s(e.peak_memory_gb,2)}</td><td>${s(e.dev_loss,4)}</td></tr>`).join("");m.innerHTML+=`
<section>
  <h2>5 · Distributed training, measured — 1 GPU vs 2-GPU FSDP</h2>
  <p class="lede">${_(g.schedule)}. This measures scaling; it is not a quality run, and neither
  adapter is shipped — both are labelled scaling-experiment artifacts.</p>
  <table><thead><tr><th>Arm</th><th>Samples/s</th><th>Train runtime (s)</th><th>Peak memory / device (GB)</th><th>Final dev loss</th></tr></thead>
  <tbody>${_e}</tbody></table>
  <ul class="findings">
    <li><strong>Negative scaling, reported as measured:</strong> the 2-GPU FSDP run is
    <em>slower</em> than the 1-GPU run — throughput ratio ${s(g.throughput_ratio,3)}×, i.e.
    <strong>${s(g.efficiency_of_ideal_pct,1)}% of the ideal 2× efficiency</strong>. At 100 short
    steps on an 8B model with tiny per-step compute, FSDP's all-gather / reduce-scatter traffic and
    torchrun startup dominate.</li>
    <li><strong>The sharding itself works:</strong> per-device memory fell ${s(g.memory_reduction_pct,0)}%
    (${s(g.arms[0].peak_memory_gb,1)} → ${s(g.arms[1].peak_memory_gb,1)} GB) and dev losses match
    (${s(g.arms[0].dev_loss,3)} vs ${s(g.arms[1].dev_loss,3)}) — same training, different hardware noise.</li>
    <li>The honest fix at larger scale would be bigger per-device batches / longer schedules, not more
    ranks — not pursued here; the measurement was the deliverable.</li>
  </ul>
</section>`;const z=b.quantization,le=z.comparisons.map(e=>`<tr><td>${_(e.label)}</td>
  <td>${s(e.base.correctness)}</td><td>${s(e.candidate.correctness)}</td>
  <td class="${e.delta.correctness>0?"pos":e.delta.correctness<0?"neg":""}">${w(e.delta.correctness)}</td>
  <td class="${e.delta.source_support>0?"pos":e.delta.source_support<0?"neg":""}">${w(e.delta.source_support)}</td>
  <td>${s(e.candidate.abstention_f1)}</td><td>${e.candidate.permission_leaks}</td></tr>`).join(""),ie=(e,t)=>z.cells.find(r=>r.model===e&&r.concurrency===t),de=["merged_bf16","fp8","awq"].map(e=>`<tr><td>${{merged_bf16:"merged bf16 (control)",fp8:"FP8",awq:"AWQ W4A16"}[e]}</td>${[1,8,32].map(r=>{const c=ie(e,r);return`<td>${c.ttft_p50_ms.toLocaleString()} / ${c.latency_p50_ms.toLocaleString()} / ${s(c.output_tokens_per_sec,1)}</td>`}).join("")}</tr>`).join(""),pe=z.comparisons.find(e=>e.key==="awq_vs_merged_bf16").class_regressions.map(e=>`${e.class} ${e.metric.replace(/_/g," ")} ${w(e.delta)}`).join("; "),ue=z.comparisons.find(e=>e.key==="merge_control_merged_bf16_vs_lora_served").class_regressions.map(e=>`${e.class} ${e.metric.replace(/_/g," ")} ${w(e.delta)}`).join("; ");m.innerHTML+=`
<section>
  <h2>6 · Quantization — FP8 and AWQ, quality-checked on the frozen 240</h2>
  <p class="lede">Phase 7, one L4, vLLM 0.34.0. FP8 and AWQ serve the <strong>merged</strong> tuned
  checkpoint (the Phase 2 adapter merged into the bf16 base), so a merged-bf16 control was served and
  graded too — otherwise the merge's own rounding would be misattributed to quantization. Quality is
  graded on the frozen 240 exactly as served, with the unmodified scorer. AWQ was produced with
  llm-compressor (W4A16) calibrated on the adapter's own SFT train data — <strong>never eval data</strong>.</p>
  <table><thead><tr><th>Comparison</th><th>Base correctness</th><th>Candidate correctness</th>
  <th>Δ correctness</th><th>Δ source support</th><th>Candidate abstention F1</th><th>Leaks</th></tr></thead>
  <tbody>${le}</tbody></table>
  <h3>Serving cells (short profile) — TTFT p50 ms / latency p50 ms / out tok/s</h3>
  <table><thead><tr><th>Mode</th><th>Concurrency 1</th><th>Concurrency 8</th><th>Concurrency 32</th></tr></thead>
  <tbody>${de}</tbody></table>
  <ul class="findings">
    <li><strong>FP8 correctness delta: 0.000.</strong> At the resolution of 240 questions, FP8 serving
    costs no measurable correctness (source support −0.008, one multi_doc citation) while cutting c32
    latency p50 by 61% and raising throughput 2.3× vs the merged control. The free lunch on this stack.</li>
    <li><strong>AWQ is the fastest mode measured</strong> (658.0 tok/s at c32, 36% faster than FP8)
    <strong>at a real, priced quality cost:</strong> correctness −0.023 and source support −0.023 vs the
    merged control, concentrated in stale_conflict (${_(pe)}). The trade-off is now a number, not an assumption.</li>
    <li><strong>The merge itself is not free:</strong> the control shows merging costs −0.008 correctness
    vs LoRA serving (${_(ue)} — one stale_conflict question). Without the control, that cost
    would have been blamed on quantization.</li>
  </ul>
</section>`;const q=b.prefix,I=(e,t)=>q.cells.find(r=>r.model===`prefix_${e}`&&r.concurrency===t),me=[8,32].map(e=>{const t=I("off",e),r=I("on",e);return`<tr><td>${e}</td><td>${t.ttft_p50_ms.toLocaleString()}</td><td>${r.ttft_p50_ms.toLocaleString()}</td>
  <td>${t.latency_p50_ms.toLocaleString()}</td><td>${r.latency_p50_ms.toLocaleString()}</td>
  <td>${s(t.output_tokens_per_sec,1)}</td><td>${s(r.output_tokens_per_sec,1)}</td></tr>`}).join(""),he=["base32","tuned32"].map(e=>`<tr><td>${e==="base32"?"Qwen3-32B base":"Qwen3-32B tuned (LoRA-served)"}</td>${[1,8,32].map(r=>{const c=b.serve32.cells.find(a=>a.model===e&&a.concurrency===r);return`<td>${c.ttft_p50_ms.toLocaleString()} / ${c.latency_p50_ms.toLocaleString()} / ${s(c.output_tokens_per_sec,1)}</td>`}).join("")}</tr>`).join("");m.innerHTML+=`
<section>
  <h2>7 · Prefix caching &amp; 32B serving</h2>
  <h3>Prefix caching — the support-assistant shape lives or dies on it</h3>
  <p class="lede">96 prompts sharing one ~${q.shared_prefix_tokens.toLocaleString()}-token prefix
  (system prompt + policy context + role line), differing only in the trailing question — the shape of
  a support assistant with a fixed policy context. Base 8B on one L4. The effective engine setting was
  verified from each server's log; an earlier attempt at this stage ran both arms with caching on and
  was <strong>discarded and re-run</strong>, not published (PHASE7_REPORT §8).</p>
  <table><thead><tr><th>Concurrency</th><th>TTFT p50 off (ms)</th><th>TTFT p50 on (ms)</th>
  <th>Latency p50 off (ms)</th><th>Latency p50 on (ms)</th><th>Out tok/s off</th><th>Out tok/s on</th></tr></thead>
  <tbody>${me}</tbody></table>
  <ul class="findings">
    <li><strong>TTFT p50 falls ${s(q.speedups.c8.ttft_x,0)}× at concurrency 8 and
    ${s(q.speedups.c32.ttft_x,0)}× at concurrency 32</strong> (throughput
    ${s(q.speedups.c8.throughput_x,1)}× / ${s(q.speedups.c32.throughput_x,1)}×). With caching
    off, every request re-prefills ~4.6K tokens, the GPU saturates and the queue explodes — TTFT p50
    ≈ 59 s at c32. For this workload shape, prefix caching is not an optimisation; it is the
    difference between a viable and a non-viable deployment.</li>
  </ul>
  <h3>32B serving (A100-80GB, short profile) — TTFT p50 ms / latency p50 ms / out tok/s</h3>
  <table><thead><tr><th>Model</th><th>Concurrency 1</th><th>Concurrency 8</th><th>Concurrency 32</th></tr></thead>
  <tbody>${he}</tbody></table>
  <ul class="findings">
    <li><strong>The tuned 32B has lower end-to-end latency than base 32B at every concurrency</strong>
    despite slightly higher per-token time — the same Phase 3 effect: it emits shorter answers
    (it answers or abstains instead of rambling).</li>
    <li>Cross-phase caution: the 32B ran on an A100-80GB and the 8B matrix on an L4 — different
    hardware. The honest comparison is base-vs-tuned on the same card, above.</li>
  </ul>
</section>`;const $=b.traffic,ge=[["overall",$.overall],["short",$.profiles.short],["long",$.profiles.long]].map(([e,t])=>`<tr><td>${e} (${t.n_requests.toLocaleString()})</td>
  <td>${t.latency_p50_ms.toLocaleString()}</td><td>${t.latency_p95_ms.toLocaleString()}</td>
  <td>${t.ttft_p50_ms.toLocaleString()}</td><td>${t.ttft_p95_ms.toLocaleString()}</td>
  <td>${R(t.slo_latency_le_5000ms)}</td><td>${R(t.slo_latency_le_10000ms)}</td>
  <td>${R(t.slo_ttft_le_1000ms)}</td></tr>`).join("");m.innerHTML+=`
<section>
  <h2>8 · Traffic test — SIMULATED (no real users exist)</h2>
  <div class="banner"><strong>SIMULATED:</strong> ${_($.note)} Nothing on this page is
  production traffic, and this section least of all.</div>
  <p class="lede">Tuned 8B (LoRA-served, Phase 3 config) on one L4. SLO budgets stated in advance:
  latency ≤ 5 s and ≤ 10 s, TTFT ≤ 1 s, as fractions of successful requests.
  ${$.overall.n_requests.toLocaleString()} requests, ${$.overall.n_errors} errors over the
  30-minute soak; six ${$.bucket_s.toLocaleString()}-second buckets, error rate 0.0% in every
  bucket, latency p50 between 2.59 s and 3.08 s — no degradation over the soak.</p>
  <table><thead><tr><th>Profile (requests)</th><th>Latency p50 (ms)</th><th>Latency p95 (ms)</th>
  <th>TTFT p50 (ms)</th><th>TTFT p95 (ms)</th><th>≤ 5 s</th><th>≤ 10 s</th><th>TTFT ≤ 1 s</th></tr></thead>
  <tbody>${ge}</tbody></table>
  <ul class="findings">
    <li><strong>99.6% of simulated requests landed inside the 10 s budget</strong> and 89.2% inside
    5 s, with zero errors — the tuned 8B sustains a 1 req/s mixed load on one L4 for 30 minutes.</li>
    <li><strong>The long profile's TTFT ≤ 1 s is 0.0% — physics, not failure:</strong> an uncached
    ~4.6K-token prefill takes ~1.7 s at p50 on an L4. §7 shows the fix when the context is shared
    (prefix caching); these long prompts each carry a unique context, so caching cannot help them.</li>
  </ul>
</section>`;const l=f.cost,fe=l.hosted_comparison.map(e=>`<tr>
  <td>${e.model}</td><td>${e.profile}</td>
  <td>${n(e.self_host_peak_cell.cost_per_1m_blended_tokens_usd)}</td>
  <td>${n(e.hosted_api.cost_per_1m_blended_tokens_usd)}</td>
  <td>${n(e.self_host_peak_cell.cost_per_1000_requests_usd,3)}</td>
  <td>${n(e.hosted_api.cost_per_1000_requests_usd,3)}</td>
  <td><strong>${R(e.breakeven_utilization)}</strong></td></tr>`).join(""),be=l.project_total.phases.map(e=>`<tr>
  <td>Phase ${e.phase}</td><td>${e.gpu_s?`${Math.round(e.gpu_s).toLocaleString()} s`:"—"}</td>
  <td>${n(e.estimate_usd,2)}</td><td style="text-align:left">${_(e.note)}</td></tr>`).join(""),W=l.training.selected_adapter,M=f.benchmarks.cells.reduce((e,t)=>e.cost_per_1000_requests_usd<=t.cost_per_1000_requests_usd?e:t),d=b.project_cost,ye=d.phases.map(e=>`<tr>
  <td>Phase ${e.phase}</td><td>${e.gpu_s?`${Math.round(e.gpu_s).toLocaleString()} s`:"—"}</td>
  <td>${n(e.estimate_usd,2)}</td><td style="text-align:left">${_(e.note)}</td></tr>`).join("");m.innerHTML+=`
<section>
  <h2>9 · Cost analysis</h2>
  <p class="lede">All self-host figures are derived from the measured Phase 3 cells at Modal's published
  L4 rate — <strong>${n(l.rate.usd_per_gpu_s,6)}/GPU-s (${n(l.rate.usd_per_gpu_hour,2)}/GPU-hour)</strong> —
  the same rate every phase ledger used. Estimates from measured GPU-seconds, not billing exports.</p>
  <div class="kpis">
    <div class="kpi"><div class="v">${n(d.all_in_range_usd[0],2)}–${n(d.all_in_range_usd[1],2)}</div>
    <div class="k">final total project cost, Phases 0–8a (≈ ${Math.round(d.total_gpu_s).toLocaleString()} GPU-s
    across all ledgers) — about half of the ${n(d.cap_usd,0)} cap; ${n(d.measured_total_usd,2)}
    is measured-stage estimates, the range adds failed/superseded attempts</div></div>
    <div class="kpi"><div class="v">${n(W.train_estimate_usd,2)}</div>
    <div class="k">the full-v1 training run alone (3,134 GPU-s); ${n(W.train_plus_dev_eval_estimate_usd,2)} incl. dev-split selection eval</div></div>
    <div class="kpi"><div class="v">${n(M.cost_per_1000_requests_usd,3)} / 1k req</div>
    <div class="k">cheapest measured serving cell — ${M.model}, ${M.profile} prompts, concurrency ${M.concurrency}</div></div>
  </div>
  <h3>Self-host vs hosted API (external price reference)</h3>
  <p class="lede">Reference only — <strong>not a measurement</strong>: OpenRouter's list price for the
  <em>same base model</em> hosted (<span class="mono">${_(l.hosted_reference.model)}</span>),
  ${n(l.hosted_reference.input_usd_per_1m_tokens,3)} / 1M input tokens and
  ${n(l.hosted_reference.output_usd_per_1m_tokens,3)} / 1M output tokens —
  source: <a href="${_(l.hosted_reference.source)}">Inference360 tracking OpenRouter</a>,
  updated ${l.hosted_reference.source_updated}, retrieved ${l.hosted_reference.retrieved}.
  API costs below apply those prices to this project's <em>measured</em> token mix per profile.
  “Break-even utilisation” = the fraction of the peak measured throughput at which the rented L4's
  blended $/1M equals the API's; below it the API is cheaper, above it the L4 is — GPU cost only.</p>
  <table><thead><tr><th>Model</th><th>Profile</th><th>Self-host $/1M blended (peak cell)</th>
  <th>API $/1M blended (same mix)</th><th>Self-host $/1k req</th><th>API $/1k req</th><th>Break-even utilisation</th></tr></thead>
  <tbody>${fe}</tbody></table>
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
  <tbody>${be}
  <tr><td><strong>Total</strong></td><td><strong>${Math.round(l.project_total.total_gpu_s).toLocaleString()} s</strong></td>
  <td><strong>${n(l.project_total.total_estimate_usd,2)}</strong></td>
  <td style="text-align:left">${_(l.project_total.upper_bound_note)}</td></tr></tbody></table>
  <h3>Final project cost — all phases, summed from the phase ledgers</h3>
  <table><thead><tr><th>Phase</th><th>GPU time</th><th>Estimate</th><th>Note</th></tr></thead>
  <tbody>${ye}
  <tr><td><strong>Total</strong></td><td><strong>${Math.round(d.total_gpu_s).toLocaleString()} s</strong></td>
  <td><strong>${n(d.measured_total_usd,2)} measured</strong></td>
  <td style="text-align:left">≈ ${n(d.all_in_range_usd[0],2)}–${n(d.all_in_range_usd[1],2)} including
  failed/superseded attempts; ≈ ${n(d.worst_case_usd,2)} at the Phase 1 worst case — against the
  ${n(d.cap_usd,0)} Modal-credit cap the build was required to fit.</td></tr></tbody></table>
  <ul class="limits">${l.caveats.map(e=>`<li>${_(e)}</li>`).join("")}</ul>
</section>`;m.innerHTML+=`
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
  <pre>${_(L.serve_command.replace(" --",`
  --`))}</pre>
  <p class="lede">Full reproduction path (dataset builds, training, eval, benchmarks, cost) is in the
  repo README and PHASE0–8 reports; every published number recomputes from the raw logs and ledgers
  committed under <span class="mono">results/</span> and <span class="mono">bench/raw/</span>.</p>
</section>
<footer>Generated from the frozen result JSON in
<a href="https://github.com/Mandy8639/tune-and-serve">github.com/Mandy8639/tune-and-serve</a>
(<span class="mono">results/</span>, via <span class="mono">bench/build_dashboard_data.py</span>).
Data snapshot generated ${f.run_date}; no runtime requests are made by this page.</footer>`;
