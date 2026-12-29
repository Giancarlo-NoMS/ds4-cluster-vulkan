# Handoff — 2026-08-12 (sessão 2, tarde) — Vulkan backend bring-up no 96 GB box

> Documento novo para começar com contexto fresco. A conversa anterior encheu.
> Leia também `plan.md` (§7.2e/f, §7.4) e `HANDOFF-2026-08-12.md` (o handoff anterior).
> Em português porque o usuário escreve em português; termos técnicos em inglês.

## Estado atual (resumo de 30 segundos)

- **O kernel não oopsa mais** — o crash que derrubava a máquina (~50 s após rodar o modelo)
  está resolvido (sysctl + hardening no backend). O modelo carrega, prefill e decode rodam.
- **Harness de paridade: 605/605 verde.**
- **Decode (first-token test) BATE com o CPU**: logits_max 0.12, argmax idêntico.
- **Prefill AINDA diverge do reference CPU**: prompt test logits_max ~23.9, argmax GPU `,` vs
  CPU `We` para o prompt "What is the capital of France?" (seed 42).
- A geração atual produz texto coerente ("...the capital of France is indeed Paris...") mas
  ainda não replica a continuação do CPU ("We need to answer the question...").
- **Último bug conhecido (não resolvido)**: o compressed-KV cache do prefill difere do
  reference CPU em ~25% (layer 2: cpu 0.3438 vs gpu 0.1719). O GPU bate EXATAMENTE com o
  pipeline pool→norm→rope→fp8 (verificado em python). O reference CPU usa um pool baseado
  em STATE com 8 candidatos; o GPU (e o oracle do harness) usa 4 candidatos diretos no
  primeiro chunk — **semântica diferente para o primeiro chunk, precisa decidir qual é a
  correta** (ver "Próximo passo" no fim).

## Ambiente

- 96 GB box: Ryzen 5 8600G / Radeon 760M (gfx1103, RADV), kernel 7.1.2-3-cachyos, Mesa 26.1.
- `ulimit -l` unlimited; `vm.compact_unevictable_allowed=0` JÁ SETADO e persistido
  (`/etc/sysctl.d/99-ds4.conf`) — **não remover**.
- Modelo: `ds4flash.gguf` (symlink) = DeepSeek-V4-Flash-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8
  (80.76 GiB). Layout REAL (numeração DS4): projeções/shared/output = Q8_0 (tipo 8),
  experts gate/up = IQ2_XXS (tipo 16), down = Q2_K (tipo 10), token_embd = F16 (tipo 1),
  norms = F32 (tipo 0). É o layout suportado — o arquivo está correto (o usuário confirmou;
  roda no llama.cpp e o CPU reference do ds4 responde "Paris").
- O engine é o DS4F (DeepSeek V4 Flash); GLM é irrelevante.

## Problemas resolvidos nesta sessão (em ordem)

### 1. Oops do kernel — kcompactd, não kswapd (o crash das 3 vezes)
- **Sintoma**: terminal trava ~50 s após `./ds4 --cuda ...`; oops
  `BUG: kernel NULL pointer dereference` em `amdgpu_hmm_invalidate_gfx+0x39`, Comm=kcompactd0
  (boots -2 e -1: 10:54:45 e 11:23:08).
- **Causa raiz (logs)**: `kcompactd → compact_zone → migrate_pages → try_to_migrate_one →
  __mmu_notifier_invalidate_range_start → amdgpu_hmm_invalidate_gfx`. O handoff anterior
  culpava o kswapd — **errado**. O default `vm.compact_unevictable_allowed=1` permite ao
  kcompactd **migrar páginas mlocked**. A cópia de 80 GiB do arena fragmenta a memória →
  kcompactd migra páginas de ranges userptr do amdgpu → notifier → NULL deref. O mlock
  (fix anterior) protege contra kswapd/reclaim, mas NÃO contra kcompactd.
- **Fix (usuário + código)**:
  - `sudo sysctl vm.compact_unevictable_allowed=0` + persistir (feito pelo usuário).
  - `vulkan/vk_mem.c` (commit 4ae69a1): lê o sysctl na init e tenta setar; **recusa
    imports ≥ 256 MiB** enquanto =1 (com a mensagem do comando exato) — o arena de 80 GiB
    é recusado ANTES da cópia; `MADV_NOHUGEPAGE` em todo host alloc (THP está `[always]`
    e khugepaged é outro vetor de notifier); mlock hard-fail para ranges grandes.
- Depois disso: zero oops, swap ~0-3 GiB, máquina estável.

### 2. Prefill falhava: `ds4_gpu_matmul_quant_tensor` era stub (commit 44882f4)
- O engine roteia TODAS as projeções Q8_0 por `matmul_quant_tensor`
  (`tensor_type_is_dense_quant()` inclui Q8_0 em ds4.c). Implementado: Q8_0 →
  `matvec_q8_0_common` (mesmo kernel do matmul_q8_0); Q4_K/Q4_0 (GLM) recusa loud.

### 3. Router batch em hash mode (commit 15f1e92)
- Layers 0-2 usam hash routing (`ffn_gate_tid2eid`, tabela [6][129280]); o batch
  (`router_select_batch_tensor`) recusava hash_mode com n_tokens>1. `vk_router_finalize`:
  workgroup por token (`use_token_buffer`, lê `tokens[wg]`), grid=n_tokens. O decode
  single-token não muda (use_token_buffer=0).

### 4. Prefill attention com comp cache F32 (commit d436b13)
- `DS4_GPU_ATTN_COMP_CACHE_F16=0` no Linux → compressed-KV cache é **F32**; o
  `vk_attn_prefill` só lia f16 e a validação rejeitava. Adicionada flag COMP_F16 (bit 3),
  leitura f32 consumida f16-rounded (como o decode split kernel).

### 5. Embedding: token_embd é F16 (commit 92cc454)
- `embed_token_hc` usava o get_rows Q8_0 → row_bytes 34B/32elem → 129280×4352 = 562 GB >
  model_size → retorno 0 silencioso (o decode "morria" após o BOS). Novo `vk_get_rows_f16`;
  scratch persistente para o token id (endereço de stack não está em span nenhum →
  `ds4_vk_addr_of` retornava 0).

### 6. Attention output low-rank: layout group-blocked (commits 4abb74c, 069f076)
- `attention_output_low_q8_tensor` e `attention_output_q8_batch_tensor` liam o `out_a`
  como matriz contígua (n_groups×rank × n_groups×group_dim). O layout REAL é
  **group-blocked**: grupo g = linhas [g·rank, (g+1)·rank), cada linha com in=group_dim
  (o fallback não-fusado do engine fatia por grupo; o Metal despacha um matvec por grupo).
  Loop por (token, grupo). O harness **não cobria** essas funções (por isso o bug
  sobreviveu) — novos testes com o layout correto.

### 7. MoE IQ2_XXS: extração do grid index (commit 148e7a3)
- O shader (e o oracle do harness!) extraía o índice do grid como `u16 & 0xff`. O formato
  real (igual à referência CPU `aux8[0..3]`) usa os **4 BYTES** dos 2 u16s (lo, hi, lo,
  hi). O harness era auto-consistente (os dois errados) → passava. Com dados reais o MoE
  decode ficava ~200× menor. Teste com as shapes reais (4096/2048/256 experts/6 slots).

### 8. MoE pair+sum6: avanço do chunk de ativação (commit db05191)
- Os ports GLSL perderam o avanço do ponteiro por iteração (Metal: `y4 += 32*32` no
  `kernel_mul_mv_iq2_xxs_pair_f32_impl`; `+256` por bloco Q2_K no sum6). O x/mid era
  indexado pela lane (invariante no loop) em vez do chunk/bloco atual → ~4× errado em
  linhas específicas. O harness (dados aleatórios) não discriminava.

### 9. Readback do `selected` no MoE — stale (commit c45deef)
- O finalize do router está no cb atual **não submetido**; `ds4_vk_timeline_host_wait`
  retornava na submissão anterior → readback do selected **stale** → experts errados (o
  stage trace pegou: linha 1409 com gate 0.016 vs 9.95). Fix: submeter o frame cb
  (com wait) antes do readback; mid-capture (decode graph island) falhar loud para o
  engine retentar eager. **Efeito: first-token test caiu de logits_max 22.6 → 0.12,
  argmax bate com o CPU (token 5).**

### 10. RoPE: posição por token + pareamento adjacente (NÃO COMMITADO)
- Dois bugs no `vk_rope_tail`:
  (a) pos = `pos0` para TODOS os tokens do batch (o Metal lê `pos[i2]` por token) →
  `pos = pos0 + row/n_head`.
  (b) pareamento **neox** (r, r+n_half) mas a DS4F usa **pares adjacentes** (2r, 2r+1) —
  o pos 0 é identidade (cos=1, sin=0), então os testes single-token nunca pegaram.
  Oracle do harness corrigido também (5 lugares). Tolerância do "rope rows" relaxada
  para 5e-4 (fp32 exp2-vs-pow).

### 11. MoE batch: experts por token (NÃO COMMITADO)
- A tabela de endereços era só por slot (6 entradas) → **todos os tokens usavam os
  experts do primeiro token**. Fix: tabela per-(token,slot) (n_tokens×18 = gate+up+down),
  shaders indexam `token*n_expert + slot`. O harness batch usava os MESMOS experts por
  token (não discriminava) — teste atualizado para experts diferentes por token.

## Estado detalhado (onde parei)

### Verificado e correto (GPU vs referências)
- Arena/cópia pread: swap 0, sem oops.
- KV raw do prefill: bate com o CPU (diff 0.125 = só o f16r esperado nos cols rotary).
- Compressor scores (`attn_comp_score`) e comp_kv: batem com python (1e-7 / 3e-8) —
  gate/kv matmuls corretos.
- Comp pipeline completo (pool 4-cand → norm → rope adjacente → fp8): **GPU bate
  EXATAMENTE** com o python (0.1719, 0.3438, -0.5625, ...).
- MoE decode e prefill: gate/up/mid batem (worst 0.0000 / q8_K noise).
- Decode completo (first-token full test): logits_max 0.12, argmax = CPU.

### O problema atual (o que falta)
- **Comp cache do prefill difere do reference CPU (~25%)**:
  - layer 2, comp[0..7]: CPU cache = 0.3438, 0.3750, -0.3750, ... | GPU = 0.1719, 0.3438,
    -0.5625, ... | python (GPU-style) = 0.1719, ... (bate com o GPU).
  - O reference CPU (`compressor_decode_one` + `compressor_pool_decode_state`, ds4.c
    ~12511-12590) faz o pool sobre o **state** com 8 candidatos SEMPRE (state rows 0-3 =
    grupo anterior + rows 4-7 = atual), inclusive no primeiro chunk (state inicial).
  - O GPU (e o oracle do harness `comp_pool_cpu`) no c=0 sem replay usa só os 4
    candidatos do grupo atual. O state inicial (score 0?) entra no softmax do CPU.
  - **Decisão pendente**: qual é a semântica correta (CUDA/Metal vs CPU)? O CUDA kernel
    (`compressor_prefill_pool_kernel`) é o espelho do GPU. Se o CPU reference é o que
    está errado, o teste de paridade do engine (CPU) precisaria ser ajustado; se o GPU
    está errado, o kernel `vk_comp_prefill_pool` precisa incluir o state no primeiro
    chunk. O `--first-token-test`/`--metal-graph-full-test` (decode) batem; o
    `--metal-graph-prompt-test` (prefill) diverge por causa disto (logits_max ~23.9).
- Geração atual (run 18, todos os fixes): "ops I messed up earlier, the capital of France
  is indeed Paris, but the user likely wants" — coerente, mas não replica o CPU
  ("We need to answer the question..."). Primeiro token do prefill ainda diverge.

## Próximos passos sugeridos (em ordem)

1. **Decidir a semântica do comp pool** (state rows 0-3 no primeiro chunk):
   comparar `compressor_pool_decode_state` (CPU) com o CUDA kernel e com o que o Metal
   faz. Se o GPU está certo, o diff do prompt test é do reference CPU — documentar e
   seguir para a paridade token-a-token com o CPU (o que pode falhar por causa disso).
   Se o CPU está certo, ajustar `vk_comp_prefill_pool` (e o oracle do harness) para
   incluir o state inicial no c=0.
2. Rodar a paridade token-a-token: `./ds4 --cpu ...` vs `./ds4 --cuda ...` (mesmo seed)
   — já existe infra (dump-logits, decode-consistency).
3. Commit pendente: rope fix + MoE per-token + os debug prints do ds4.c (DBG
   tensor_data_pos, DBG raw/comp/routed no stage trace, trace stage reads) — **limpar os
   DBGs antes de commitar** (ou commitar em um commit separado "debug aids").
4. Depois de verde: decode-graph warm/capture/replay, `ds4-bench`, per-layer hash,
   investigar o "CUDA preparing model tensor mappings" (27-29 s, ok), e a lentidão da
   geração (loops por grupo no attention output / MoE — Phase-5 tuning).

## Comandos úteis

```sh
# build
make vulkan-shaders && make vulkan
make tests/test_vulkan_parity && ./tests/test_vulkan_parity   # 605/605

# run real (32 tokens, seed 42)
./ds4 --cuda -m ds4flash.gguf -n 32 --seed 42 -c 4096 -p "What is the capital of France?"

# prompt test (prefill CPU-vs-GPU logits; AINDA DIVERGE ~23.9)
./ds4 --cuda -m ds4flash.gguf -n 1 --seed 42 -c 4096 --metal-graph-prompt-test -p "Hi"
DS4_METAL_GRAPH_TRACE_CACHE=1 ...   # per-layer KV/comp cache diffs
DS4_METAL_GRAPH_PROMPT_TOKENS=3 ... # limita tokens (isola compressor)

# first-token full test (decode CPU-vs-GPU por layer; AGORA BATE: logits_max 0.12)
./ds4 --cuda -m ds4flash.gguf -n 1 --seed 42 -c 4096 --metal-graph-full-test -p "Hi"
DS4_METAL_GRAPH_TRACE_LAYERS=1 DS4_METAL_GRAPH_TRACE_STAGE_LAYER=0 ... # estágios por layer
DS4_VK_DECODE_GRAPHS=0 ...        # desliga decode graphs (eager)

# dumps de tensores (escreve /tmp/dbg_NOME-il_posN.bin)
DS4_METAL_GRAPH_DUMP_PREFIX=/tmp/dbg DS4_METAL_GRAPH_DUMP_LAYER=2 DS4_METAL_GRAPH_DUMP_POS=0 ...

# logits
./ds4 --cuda -m ds4flash.gguf -n 2 --seed 42 -c 4096 --dump-logits /tmp/x.json -p "Hi"
```

## Gotchas / notas importantes

- **data_pos do engine = 5.333.824** (header_end 5.333.818 + align 32). Meu primeiro
  parse python deu 5.248.128 (errado — o parse do metadata consumiu 85.697 bytes a
  menos; os offsets dos tensores ficam todos errados). Sempre validar: data_pos +
  max(rel+size) == tamanho do arquivo.
- O harness passava com vários bugs "auto-consistentes" (oracle = kernel errado):
  IQ2_XXS grid bytes, rope neox, MoE chunk advance, experts por token. **Desconfie de
  qualquer teste que passe**; a referência final é o CPU reference do ds4.c e o Metal.
- Os decode-graphs (island capture) mudam resultados: o capture grava os dispatches no
  capture cb (não submetido na hora) — readbacks mid-island ficam stale (o fix #9 faz o
  MoE falhar loud e o engine retenta eager). Debug dumps desqualificam a capture (eager).
- A geração é lenta (~0.3-2 t/s): o attention output e o MoE fazem loops por
  (token,grupo) com um dispatch por grupo (128 dispatches/layer) — Phase-5 tuning
  (kernels fundidos).
- O debug no `ds4.c` (fprintf DBG...) está no working tree — remover/limpar antes do
  commit final (ou commit separado).
- `pkill -x ds4` às vezes não mata (D-state em momentos de I/O); usar `kill -9`.
- Não rodar o harness de paridade CONCURRENTEMENTE com um run do modelo (importa
  userptr spans; pressão de memória → risco de GPUVM faults).

## Commits desta sessão (até agora)

```
c45deef vulkan: flush the frame cb before the routed-MoE selected readback
db05191 vulkan: fix MoE kernels' activation chunk advance (pair + sum6)
148e7a3 vulkan: fix IQ2_XXS grid index extraction (byte view, not low-byte)
069f076 vulkan: fix attention_output_q8_batch_tensor group-blocked out_a
4abb74c vulkan: fix attention output low-rank Q8_0 group-blocked layout
92cc454 vulkan: F16 token embedding (embed_token_hc), fix single-token scratch
d436b13 vulkan: prefill attention f32 comp cache support
15f1e92 vulkan: router batch hash mode (workgroup-per-token hash copy)
44882f4 vulkan: implement ds4_gpu_matmul_quant_tensor (Q8_0 dense dispatch)
4ae69a1 vulkan: kcompactd oops fix — compact_unevictable_allowed=0 ...
```

Pendente no working tree (NÃO commitado): rope fix (pos por token + pares adjacentes),
MoE batch per-token, `ds4_cli.c` (flags --metal-graph-* habilitadas no build vulkan),
debug prints do ds4.c, harness updates (oracles rope/comp, testes novos), spv headers.
