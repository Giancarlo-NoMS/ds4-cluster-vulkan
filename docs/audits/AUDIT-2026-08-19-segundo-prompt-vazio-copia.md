# AUDIT-2026-08-19 — Segundo prompt em sequência vazio ou cópia da primeira resposta (causa raiz CONFIRMADA + fix implementado)

> **Escopo:** bug relatado pelo usuário ("o segundo prompt em sequência retorna vazio ou cópia da
> primeira resposta", máquina solo E par TP-EP). Sessão original 19/08 ~12:30–12:57 (crashed driver
> de vídeo às 12:57:44, máquina reiniciada 12:09/12:02&12:09) + sessão de recuperação 13:00+.
> **Diretiva do usuário:** diagnosticar e escrever auditoria; autorizado a implementar a solução ao
> encontrar o problema. **Resultado:** causa raiz CONFIRMADA no caminho indexado da atenção batch do
> Vulkan (`ds4_gpu_attention_indexed_mixed_batch_heads_tensor`); fix implementado; parity 1844/0;
> uma segunda anomalia (turno-1 do repro, prefill 1862 tok) documentada como questão aberta com os
> caminhos exonerados por evidência.

---

## 0. Resumo executivo

**O bug relatado é real e tem causa raiz única e confirmada:**

`ds4_gpu_attention_indexed_mixed_batch_heads_tensor` (backend Vulkan, `ds4_vulkan.c:5442`)
**descarta `n_tokens` (e `pos0`/`window`/`ratio`) e delega para o kernel de atenção de QUERY ÚNICA**
(`ds4_gpu_attention_decode_heads_tensor`). O kernel single-query computa **apenas a row 0** do batch:
as rows 1..n-1 do tensor de saída (`batch_heads`, 43 camadas × todos os heads) **nunca são escritas**.
O conteúdo delas fica sendo o que o scratch tinha antes — resto da atenção do turno anterior
(⇒ "cópia da primeira resposta") ou zeros/memória não inicializada do processo anterior (⇒ "vazio").
Essas rows corrompidas propagam por todas as camadas e escrevem KV cache lixo para os tokens do
segundo turno ⇒ a geração degenera/eco, o que o usuário observa.

Dispara em **qualquer batch de prefill indexado** — fresco com contexto > 2048 tok, ou retomado
(2º+ turno) com contexto acumulado > 2048 — e no **TP-EP** (mesma função, 3 call sites incluindo
os row-splits). Confirmação empírica: `tests/test_indexed_batch_attn.c` (sentinel 5/6 rows nunca
escritas ⇒ após o fix, todas escritas). Push-constant/máscara para n_tokens já eram corretas; a
correção usa o kernel batch existente (`ds4_vk_attn_prefill_common` com máscara densa por query),
o mesmo kernel validado do caminho não-indexado — bit-semântica idêntica. **Parity 1844/0 pós-fix.**

O crash de vídeo 12:57:44 é **classe §1b das MACHINE SAFETY RULES** (2ª arena de 80.76 GiB em
demanda ~40 s após a fini da 1ª, TTM ainda drenando ⇒ exaustão CS do amdgpu ⇒ display caiu) —
**independente do bug acima**; os testes sintéticos rodados nesta sessão são todos sem-modelo
(tiny tensors) e não representaram risco.

---

## 1. Sintoma e material da sessão que caiu

- Sintoma: 1º prompt responde corretamente; o 2º prompt (turno seguinte, com KV acumulado) vem
  **vazio** ou **cópia/conteúdo de resposta anterior**. Ocorre na máquina solo e no par TP-EP.
- Evidências recuperadas em `/tmp` (sessão 19/08 12:30–12:57):
  - `/tmp/repl_run.log` (REPL, stdin = `/read /tmp/turn1.txt` + pergunta + `/quit`; turno 1 =
    história de 1862 tok via prefill fresco; turno 2 = 15 tok):
    - Turno 1: prefill 9.31 t/s, geração 6.82 t/s → resposta `You`×~309 (**degenerada**).
    - Turno 2: `processing 15 input tokens` → saída = **prompt de OUTRA sessão** (persona
      1700s/"Miss Eliza": ` with images: user_1: I want you to act like a person from the 1700s...`).
      Esse texto NUNCA esteve no stdin desta sessão ⇒ leitura de memória stale da GPU (rows não
      escritas + memória driver-alocada reciclada entre processos) — a assinatura exata do bug #1.
  - `/tmp/oneshot.log` (run único, prompt ≈ 1839 tok): mesma degeneração `You`×N + prefill 9.33 t/s.
  - Avisos (comuns aos dois): stubs `not implemented yet` (4 funções f16 — **todos com fallback
    correto no engine**, ver §4) e `push-constant block ... zero 64-bit word ... (run-16 fault class)`
    (diagnóstico conhecido, benigno quando o campo é legitimately 0).
- Runs de referência de ontem (18/08, **mesmo binário**): prompt 376 tok, `-n 8`, seed 42 →
  geração `new` (P1 baseline e tiled, idênticas) — prefill curto OK.

---

## 2. Causa raiz CONFIRMADA — o caminho indexado da atenção batch

### 2.1 Mapa de caminhos do engine (prefill, ds4.c ~28200–29900)

`zero_prefix = (pos0 == 0)` (prefill fresco). Para um ubatch com `n_tokens <= g->raw_cap` (4352):

- **Layers ratio-4 com `n_comp > DS4_N_INDEXER_TOP_K` (=512), fresh** (`topk_prefill_needed`,
  ds4.c:29493) → indexer scores + top-512 → `ds4_gpu_attention_indexed_mixed_batch_heads_tensor`
  **com n_tokens>1** (call sites 29560 [TP row-split] e 29590 [não-TP]).
- **Layers ratio-4 com `n_comp <= 512`, fresh** (ds4.c:29621) → `prefill_static_mixed_heads_tensor`
  (atenção batch sem indexer — kernel validado, §3).
- **Retomado (!zero_prefix), `n_comp > 512`** (ds4.c:29356) → indexer scores+batch topk →
  `ds4_gpu_attention_indexed_mixed_batch_heads_tensor` com n_tokens>1.
- **Retomado, `n_comp <= 512`** → `decode_mixed_batch_heads_tensor` (ring + window + comp visibility
  por query — kernel validado, §3).
- **Decode (1 token por passo)** → `ds4_gpu_attention_indexed_mixed_batch_heads_tensor` com
  n_tokens=1 (23163/23218/23275) — correto no código antigo (1 row).

O gatilho do bug: `n_comp = (pos0 + n_tokens)/4 > 512` ⇔ **posição acumulada > 2048 tokens** em
qualquer camada ratio-4 com batch (fresco ou retomado) — exatamente o "segundo prompt longo".

### 2.2 O defeito (antes do fix)

```c
/* ds4_vulkan.c:5442 — ANTES DO FIX */
(void)pos0; (void)window; (void)ratio;      /* descarta posicionamento do batch */
...
/* 3) a atenção DECODE com a máscara */
return ds4_gpu_attention_decode_heads_tensor(heads, ..., g_attn_mask_scratch,
                                             1 /* use_mask */, n_head, head_dim);
```

`ds4_gpu_attention_decode_heads_tensor` é o kernel single-query (grid por head, 1 query):
- para `n_tokens > 1` escreve **somente a row 0** de `heads`; rows 1..n-1 **nunca são tocadas**;
- até a row 0 usa só a máscara da query 0 (o top-k da row 0 vale para todas).

As rows não escritas contêm o que estiver no scratch (`batch_heads` reutilizado entre turnos:
restos da atenção do turno anterior = "cópia da primeira resposta"; ou, num processo novo com
memória driver-alocada reciclada sem zerar, lixo do processo anterior = "Miss Eliza"). Essas rows
viram input das camadas seguintes e o KV/máscara dos tokens do 2º turno são escritos a partir delas
⇒ geração lixo/eco/vazio.

### 2.3 Confirmação empírica

`tests/test_indexed_batch_attn.c` (criado na sessão que caiu; reproduz o shape do pos>2048 com
`n_tokens=6, n_comp=24, top_k=8, pos0=200, raw_cap=64, n_raw=48, raw_start=17, window=128, ratio=4`):

```
ANTES do fix:  row 1..5 → SENTINEL (never written by the kernel!)   [5/6 rows]
DEPOIS do fix: row 0..5  → computed, rows 1..5 differ from row 0    [6/6 rows]
```

`ds4_gpu_attention_decode_heads_tensor` (kernel single-query) em si está correto — validado por
token-for-token na fase 3 e pelo parity — o defeito é o **delegação** de um batch para ele.

---

## 3. Caminhos que foram EXONERADOS por evidência (evitam re-investigação)

| Item | Evidência | Resultado |
|---|---|---|
| Kernel batch não-indexado `decode_mixed` (ring + window mordendo + comp visibilidade por query) | `test_mixed_batch_window.c` vs oráculo CPU (espelha `attn_prefill_q_cpu`): shape `n_q=12, pos0=300, raw span 40 > window 8, comp 16, ring wrapping` | **PASS** max_rel_err=4.1e-06, 0/12 bad |
| Kernel batch fresco `static_mixed` no SHAPE EXATO do turno-1 quebrado | `test_static_mixed_scale.c` vs oráculo: `n_q=1862, pos0=0, n_kv=1862, n_comp=465, window=128, ratio=4, n_head=64, hd=512` | **PASS** max_rel_err=8.6e-06, 0/1862 bad |
| Kernels tiled default-on das projeções (Q8_0 matvec, f16 matmul, groups attn-output) no n_tok=1862 | `test_tiled_scale_ab.c`: tiled vs baseline (via env kill-switch) bit-exact | **3/3 bit-exact** (0.000e+00); oráculo q8 1.4e-1 = ruído do oráculo do teste (os dois caminhos GPU concordam bit-a-bit) |
| Stubs `not implemented yet` (4 f16: `attn_q_b_f16_head_rms_rope_tail`, `attention_output_q8_batch_f16`, `matmul_q8_0_f16_out`, `matmul_f16_pair_compressor_store`) | Retornam 0 (falha segura) e o engine tem fallback não-fundido correto em todos (ds4.c:22701→matmul_f16_pair, 28488→matmul_q8_0_named+head_rms+rope, 29832→groups path, 30263→matmul_q8_0_named "shared_down") | **benignos** (só perf) |
| Estado do compressor recorrente (attn/indexer state_kv/score) | Zerado na alocação (ds4.c:17162-17166) e no reset (34230-34231) | ok |
| Cache de atenção comp (f32, Linux) no prefill fresco | `attn_comp_prefill_target` retorna view DIRETA no cache (F16=0, ds4.c:20087+); `compressor_prefill_tensor` implementado (não-stub) | escrito diretamente |

---

## 4. Questão secundária ABERTa — turno 1 do repro (prefill fresco 1862 tok → "You"×309)

Não é a causa do sintoma do usuário (o turno 1 do repro é um caso não-indexado n_comp=465 ≤ 512 —
mesmo caminho que os runs de 376 tok de ontem, que funcionaram). Mas ficou inexplicado com os
testes acima. Suspeitos restantes (por ordem):

1. **`ds4_gpu_compressor_prefill_tensor` em 465 linhas comp** (kernel `compressor_prefill` do
   caminho batched ratio-4 fresco; parity só cobre shapes pequenos). Se corromper em escala, as
   queries que dependem de comp (qualquer query com janela cheia) ficam lixo → encaixa no "You"×309.
2. **`ds4_gpu_store_raw_kv_batch_tensor` em 1862 linhas** (alimenta o ring para o decode).
3. MoE/mHC/rotas em 1862 tokens (a A/B do P2 — 376 tok — mostrou drift de 1ª palavra "new"/"cargo"
   já documentado como fp; não cobre 1862).

**Próximo discriminador sugerido (seguro, sem modelo):** teste sintético de `compressor_prefill_tensor`
com 465 linhas vs oráculo CPU (estilo do caso 5397 do parity); se passar, um A/B real com
`DS4_VK_F16_TILED=0`/`DS4_VK_Q8_TILED=0` num prompt > 2048 tok (respeitando a regra §1: 1 run por
vez, `free -g` ≥ 86-88, esperar TTM drenar) isola projeções × compressor.

---

## 5. Correção implementada + validação

### 5.1 Diff (ds4_vulkan.c)

1. Removido `(void)pos0; (void)window; (void)ratio;` (agora usados).
2. Forward declaration de `ds4_vk_attn_prefill_common` (estática, definida abaixo do ponto de uso).
3. Passo 3 trocado de `ds4_gpu_attention_decode_heads_tensor` (single-query) para o kernel batch:

```c
/* 3) batched attention over raw (causal+window) + selected comp rows (per-query
 * mask; unselected rows contribute exp(-inf) = 0). AUDIT-2026-08-19: o código
 * anterior delegava ao kernel single-query, que computa SÓ a row 0 p/ n_tokens>1
 * e deixa rows 1..n-1 não escritas (stale scratch) — origem do bug
 * "segundo prompt vazio/cópia da primeira resposta". */
if (n_raw > pos0 + n_tokens) return 0; /* first_kpos underflow guard */
return ds4_vk_attn_prefill_common(
        heads, model_map, model_size, sinks_offset, q, raw_kv,
        comp_kv, comp_kv_f16, g_attn_mask_scratch, 1,      /* USE_COMP_MASK */
        n_tokens, pos0, pos0 + n_tokens - n_raw, n_raw, n_comp,
        window, ratio, raw_cap, raw_start, n_head, head_dim, true);
```

Semântica: o kernel batch já implementa raw causal+window (`kpos <= qpos`, `qpos-kpos < window`),
ring (`(raw_start+k)%raw_cap`), comp via máscara densa `[n_tokens][n_comp]` (0/−inf, consumida
f16-rounded) — mesma semântica exata que a máscara row-0 do caminho antigo, agora por LINHA de query.
`first_kpos = pos0 + n_tokens - n_raw` espelha o wrapper `decode_mixed` (convenção do engine).
Para os 3 call sites: fresh>2048 (n_raw=n_tokens, raw_start=0 → first_kpos=pos0), retomado
(n_raw=janela, raw_start do span), TP row-split (pos0+tp_row0, n_raw=tp_row0+tp_rows → first_kpos=
pos0) — todos produzem `first_kpos` correto.

### 5.2 Validação (tudo sem-modelo)

```
tests/test_indexed_batch_attn : ANTES 5/6 SENTINEL  →  DEPOIS 6/6 computed, rows distintas  ✓
tests/test_mixed_batch_window  : 4.107e-06, 0/12    →  (inalterado)                       ✓
tests/test_static_mixed_scale  : 8.6e-06, 0/1862    →  (inoalterado)                      ✓
tests/test_vulkan_parity       : 1844 checks, 0 failures                                 ✓
```

Estado da máquina pós-testes: `free -g` 88 livre, 0 processos ds4, dmesg sem erros novos
(últimos erros = 12:57:44, anteriores a esta sessão).

---

## 6. Crash do vídeo 12:57:44 — causa documentada (NÃO é o bug acima)

- Timeline: reboot 12:09 (após 1º crash 12:02–12:07). `repl` (pid 9983) fini 12:52:38; `oneshot`
  (pid 10308) iniciou ~40 s depois (arena 80.76 GiB em demanda antes da TTM drenar a anterior).
  12:57:44 → `Not enough memory for command submission!` ×3 + `VM memory stats non-zero` para
  Xorg(839)/xfwm4(977)/(0) no mesmo instante → display caiu; relogado 13:00:55. Máquina de pé
  (uptime 57 min às 13:06, boot 12:09).
- Classe: **§1b das MACHINE SAFETY RULES do plan.md** — 2ª arena antes do drain da TTM ⇒ exaustão
  CS do amdgpu; mesma assinatura da teardown 18:20 do handoff §4c, que desta vez derrubou o display.
- **Regra §1 reafirmada:** 1 run pesado por vez + `free -g` ≥ 86-88 + esperar as páginas TTM
  drenarem (dmesg limpo de `ds4`/fault) antes do próximo. Os testes de NGESTA sessão (tiny tensors,
  sem modelo) são classe "safe anytime" e não tiveram relação com o crash.

---

## 7. Recomendações / próximos passos

1. **Integrar esta auditoria + fix + testes** (commit; inclui os `tests/test_*.c` novos) e rebuildar
   os binários `ds4`, `ds4-server`, etc. (`make vulkan`) com o `ds4_vulkan.o` corrigido.
2. **Verificação real (uma run só, regra §1):** REPL com prompt curto (<128 tok) + 2º turno com
   contexto acumulado > 2048 (ex.: 1º prompt longo ~2000 tok, 2ª pergunta). Antes:
   `YouYouYou...`/eco/cópia. Depois: continuação coerente. Comparar com o mesmo run em `--cuda`
   (referência CPU). Também confirmar que um prompt fresco > 2048 tok deixa de degarar.
3. **Questão aberta (turno-1):** teste sintético do `compressor_prefill` em 465 rows (discriminador
   seguro); depois A/B real com kill-switches de projeção, 1 run por vez.
4. **Backport do mesmo bug para o caminho do CUDA** (se ainda usam): conferir se
   `ds4_gpu_attention_indexed_mixed_batch_heads_tensor` do CUDA/ROCm/Metal trata n_tokens>1 —
   o Metal é o blueprint e deve estar certo; o CUDA pode ter o mesmo defeito de delegação.
5. **Memória driver-alocada entre processos:** considerar zeroing dos buffers de scratch pesados no
   init (KV/attn heads) para eliminar também o vazamento de conteúdo entre sessões/processos
   (o eco "Miss Eliza" vem daí; o fix do batch corrige a escrita, mas zerar remove a classe toda).