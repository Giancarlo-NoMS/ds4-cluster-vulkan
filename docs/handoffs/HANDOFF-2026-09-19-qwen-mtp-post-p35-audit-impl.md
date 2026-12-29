# HANDOFF — Implementação da auditoria Qwen MTP pós-P3.5 (2026-09-19)

Execução da sequência §9 da
[AUDIT-2026-09-19-qwen-mtp-post-p35-optimization](audits/AUDIT-2026-09-19-qwen-mtp-post-p35-optimization.md)
sobre o estado P3.5 (`ds4.c d4e8ee1d…`, `ds4 2fda7e66…`).  O diário
detalhado, com cada passo e evidência, está em
[IMPLEMENTATION-2026-09-19-qwen-mtp-post-p35-audit](IMPLEMENTATION-2026-09-19-qwen-mtp-post-p35-audit.md);
os artefatos brutos em `artifacts/qwen-mtp-post-p35-impl/`.

## 1. Binário final desta sessão

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4` | `6973915c90915aa5` |
| `ds4.c` | `223223235edce407` |
| `ds4.h` | `42ba4e6b61d68382` |
| `ds4_cli.c` | `fe9d8a032840c114` |
| `ds4_vulkan.c` | `2563d3f7ed7e995b` (inalterado) |
| `tests/test_qwen_mtp_session` | `30bceaaa0187218a` |

Qualificação fase 6b: `qualified=0x3d`, mesmos 10 `pass=1` e os 2
`pass=0` históricos (`prim=moe`/`prim=all`), M=2..5 e K sweep ok
(`p2b-qual-default2.stdout`, `prime_ms=29.42`; executada no build com o
prime batelado default, antes dos marcadores R6 — que são no-op sem
`DS4_QWEN_PROFILE`/`DS4_QWEN_GPU_PROFILE`).

## 2. O que foi implementado e medido

### P0 — instrumentação (completo)

* **Árvore do profiler**: `scope=top|child parent=NAME` no relatório
  coarse (`vulkan/vk_pipeline.c`); o analyzer
  `artifacts/qwen-mtp-p35-20260920/analyze_gpu_profile.py` agora separa
  pais/filhos, valida a partição contra o TOTAL e ignora blocos de
  prefill.  A tabela legacy do P3.5 reproduz 43.51/21.53/19.28 ms de
  `vf_moe`/`vf_dense1`/`vf_attn` sem warnings.
* **Manifesto**: flags promovidas (`Q4/Q5/Q6/Q6_F32_TM2`, `HC_TM2`,
  `GDN_SSM_OUT_BATCH`, `QSA_*_BATCH`, todos os `DS4_QWEN_MTP_*`) saíram do
  “unknown flag”; nova linha `Qwen MTP verify policy:` com rows/EP/tier.
* **Counters**: `prime_startup_ms` e `repair_ms`/`repair_steps` separados
  no `mtp-accounting` (`prime_ms` continua total).
* **Shape**: header do coarse profile com `n_tokens=`, marcado antes de
  cada report.

### P1 — EP (R2)

A/B EP coding, K=1, `full-exact`, 6 células, todas com saída idêntica:

| célula | gen t/s | vs OFF | E[c] | verify ms | ciclo ms |
|---|---:|---:|---:|---:|---:|
| OFF | 15.89 | 1.000× | — | — | — |
| base (`noq6`) | 18.45 | 1.161× | 1.939 | 97.69 | 105.10 |
| `Q6_F32_TM2=1` | 18.43 | 1.160× | 1.939 | 97.48 | 105.19 |
| `EP_HEAD_TM2=1` | 18.41 | 1.159× | 1.939 | 97.42 | 105.28 |
| `EP_SHARED_BATCH=1` | 18.97 | **1.194×** | 1.939 | **94.85** | **102.18** |
| all | 19.02 | **1.197×** | 1.939 | **94.25** | **101.94** |

* `Q6_F32_TM2` e o head TM=2 EP são neutros; mantidos/opt-in.
* O **shared EP batelado** é o ganho real (R2.1): routed segue M=1 exato,
  shared uma vez por banda com a partição split, uma troca FFN por camada.
  Porém no **2k** a saída divergiu do caminho por linha
  (`72880eee` vs `cad717e7`) e o ganho foi +3.6 % (15.66 → 16.23 t/s,
  verify 103.47 → 99.63 ms).  Como o contrato da auditoria exige
  equivalência por rank/prefixo, **não foi promovido**: continua opt-in
  `DS4_QWEN_MTP_EP_SHARED_BATCH=1`.  Hipótese aberta: ordem de redução do
  `kslice_compact_batch` do down split vs o `kslice` por linha.

### P2a — R5 device argmax (primeiro marco)

`mtp_gpu_step_core` despacha `ds4_gpu_argmax_tensor` após o head;
`qwen_mtp_session_draft_ex` lê 4 bytes em vez da linha de logits
(192 KiB compacto / 1 MiB completo) e mapeia o ID.  Desempate por menor
ID igual ao argmax CPU.  Qualificação passa; draft coding cai para
~4.9 ms (compacto).  Pendente: router/top-k/softmax device, sigmoid do
shared scalar, buffers persistentes.

### P2b — R7 prime batelado (promovido a default)

Instrumentação do prime (2k, 2039 linhas): embed **753.7 ms**,
eh_proj **677.2**, hc_mix **199.7**, kv **103.7** (total 1734 ms).
`mtp_gpu_prime_rows` batela um chunk de até 64 linhas com embedding,
normas por linha, `repeat_hc_rows`, eh_proj em dois kslice compactos +
add, HC mix por linhas (`hc_reduce_rows`), K/V/index batelados, RoPE
multi-token e scatter contíguo.

| fixture | prime startup per-row | prime startup batch | TTFT per-row | TTFT batch | saída |
|---|---:|---:|---:|---:|---|
| coding 94 | 70.3 ms | **14.3 ms** (4.9×) | 2.761 s | **2.724 s** | idêntica |
| 2k 2025 | 1555.9 ms | **276.1 ms** (5.6×) | 40.386 s | **38.965 s** | idêntica |
| 8k 8024 | 6196.7 ms | **1128.4 ms** (5.5×) | 166.303 s | **161.099 s** | idêntica |

Qualificação com a flag ligada reproduziu o oráculo 6b (`qualified=0x3d`)
e o `prime_ms` caiu de ~43 para ~28 ms no teste.  Promovido a default;
`DS4_QWEN_MTP_PRIME_BATCH=0` restaura o controle por linha.

### P6 — R8/R9 (parcial)

* **R8 shortlist**: A/B coding compacto vs vocabulário completo — E[c]
  `1.882` vs `1.910` (−1.5 % de aceitação), draft 4.91 vs 8.92 ms,
  saída idêntica; cobertura do argmax completo do predictor na shortlist
  **95.5 %** (64/67; fora: 71093, 76531, 84282).  O head compacto
  continua ganho líquido; a perda é pequena mas existe.  Cobertura por
  idioma/tarefa e posição do primeiro erro ficam pendentes.
* **R9 AUTO**: janela de 12 documentada; `trend` agora exige que a janela
  seja pior que o contrafactual (`win > target × margem`), o que elimina
  o falso fallback do contraexemplo sintético (verificado por
  `check_auto_policy.py`); `band_factor` e `max_prompt` expostos como
  knobs; `qwen_mtp_auto_reset` limpa o estado por sequência/época.
  Runs reais: coding AUTO manteve MTP (sem fallback); 2k AUTO caiu no
  ciclo 21 por `trend` legítimo (win 79.80 > target 68.83), saída igual
  ao golden P3.5 (`6f58ba7b`).

## 3. O que não foi implementado nesta sessão

| Item | Estado | Design/evidência |
|---|---|---|
| **R1/P3 small-M M=2..5** | pendente | qualificação mede band M=2 99.1, M=3 174.6, M=4 229.9, M=5 285.5 ms; TM2 dedicado só em M=2.  Plano da auditoria: plano de execução resolvido + TM2+tail com captura de bancos na fronteira. |
| **R3/P5 IQ4 down pair** | pendente | down IQ4 ~17.5 ms/banda segue M=1; exige kernel selected rows2 com duas ativações e ordem de blocos preservada. |
| **R4 PLE overlap** | pendente (condicional) | exige tracing para provar parcela exposta. |
| **R6/P4 predictor** | instrumentação feita | medido 2k: consumer da atenção indexed = **4.51 ms/draft** (dominante), head 1.27, MoE 1.26, selector 0.03; falta o kernel consumer GQA/tiled. |
| **WMMA prime/GQA (§8)** | pendente | contrato numérico Q8 de ativação; o prime batelado exato agora é a linha de base do A/B. |
| **R2.1 shared EP bit-exact** | aberto | divergência 2k documentada; opt-in. |
| **R5 completo** | parcial | falta router/top-k/softmax device. |

## 4. Recomendações

1. Antes de promover o shared EP, reproduzir a divergência 2k e corrigir a
   ordem de redução do down split (ou manter opt-in).
2. Aplicar o mesmo padrão de batch do prime a R1 (TM2+tail) e a R6
   (consumer GQA) — o ganho de TTFT do prime (5.5×) mostra que o caminho
   de dispatch por linha era o gargalo, não o kernel.
3. Medir cobertura da shortlist em corpus reservado (idioma/tarefa) e a
   posição do primeiro erro recursivo (R8).
4. Recalibrar `DS4_QWEN_MTP_AUTO_BAND_FACTOR` por modo/tier com os dados
   do prime batelado (o TTFT mudou; a decisão de produto também).

## 5. Reprodutibilidade

* Runs locais: `artifacts/qwen-mtp-post-p35-impl/run_local_cell.sh` +
  `p6-local.log`, `p2b-2k.log`, `p2b-8k.log`, `p2b-*-qual-*.stdout`.
* Runs EP: `run_ep_p1_ab.sh` (coding) e `run_ep_p1_2k.sh` (2k), com
  manifests por célula em `p1ep-*-manifest.txt`.
* Análise: `analyze_p1_ep_ab.py`, `analyze_p6_local.py`,
  `check_auto_policy.py`, `analyze_gpu_profile.py`.
