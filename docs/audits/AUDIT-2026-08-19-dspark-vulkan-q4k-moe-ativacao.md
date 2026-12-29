# DSpark no backend Vulkan — ativação do MoE Q4_K + atenção não-causal (Variante A)

**Data:** 2026-08-19 · **Escopo:** fazer o `--dspark` (speculative decoding) realmente
funcionar no backend Vulkan (port do Metal), sob tp-ep, eliminando o "ganho literalmente
zero" reportado pelo usuário. Implementação da **Variante A** do
`docs/studies/STUDY-2026-08-13-dspark-cpu-offload.md` (kernels Q4_K na GPU).

**Método:** leitura do caminho de draft do DSpark em `ds4.c`
(`ds4_session_eval_dspark_speculative_argmax` → `metal_graph_eval_dspark_stage_chain`
→ `metal_graph_eval_dspark_stage_block`), conferência dos kernels chamados contra o
contrato `ds4_gpu.h` e a lista de stubs `vulkan/ds4_vk_stubs.c`, e **validação em execução
real no harness** `tests/test_vulkan_parity` nesta máquina (8700G/760M, 91 GB).

**Resultado:** `tests/test_vulkan_parity` = **1857/1857** (antes 1851), incluindo os 2
novos casos de paridade (MoE Q4_K + atenção não-causal). Build Vulkan limpo.

---

## 1. Diagnóstico — por que o ganho era zero

O usuário rodava `--dspark` no Vulkan tp-ep e via o DSpark "ativado" (o `engine_open`
imprime "DSpark support model detected" / "direct verifier-state commits enabled"), mas
com ganho zero. A detecção do GGUF e os prints de "habilitado" **não dependem de o
backend conseguir rodar o forward do modelo de suporte** — por isso "mostrava como se
estivesse".

Ao rastrear o caminho do draft, encontrei **dois bloqueios de runtime** no backend
Vulkan que estavam na lista de stubs / na recusa de tipo:

1. **O MoE roteado do backbone é `Q4_K` (gtype 12)** e o
   `ds4_vk_routed_moe_impl` (o único dispatch de MoE do Vulkan) só aceita
   `IQ2_XXS gate (16) + Q2_K down (10)`:
   ```c
   if (gate_type != 16 /* IQ2_XXS */ || down_type != 10 /* Q2_K */) {
       fprintf(stderr, "ds4: routed MoE v1 supports IQ2_XXS gate + Q2_K down (got %u/%u)\n", ...);
       return 0;   /* falha silenciosa */
   }
   ```
   Como o forward do backbone inclui o MoE completo (256 experts em Q4_K), o stage
   block falhava → `dspark_draft_valid` nunca ficava `true` → o loop especulativo em
   `ds4.c:62908` retornava sem drafts → **zero drafts → ganho zero** (sem erro, sem aviso).

2. **`ds4_gpu_attention_noncausal_raw_batch_heads_tensor` era um stub** em
   `vulkan/ds4_vk_stubs.c` — a atenção não-causal do backbone (Q→todas as linhas do
   raw KV de suporte, com sink aprendido por head) não fazia nada, derrubando o stage
   block.

Os dois faziam o `--dspark` virar um **no-op efetivo** no Vulkan, independente de tp-ep
(seria o mesmo em um único nó). A confirmação do estudo em
`STUDY-2026-08-13-dspark-cpu-offload.md` §4 ("Hoje — dspark não roda no Vulkan")
listava exatamente esses bloqueios.

## 2. Implementação (Variante A)

Escolhi a **Variante A (GPU: kernels Q4_K)** porque reutiliza todo o caminho de draft do
DSpark já existente e testado no engine (`metal_graph_*` → contrato `ds4_gpu.h`);
faltavam apenas os kernels do MoE Q4_K e a atenção não-causal no backend Vulkan. É o
caminho de **menor código novo** e com validação fechada contra o CPU reference.

### 2.1 Kernels Shader novos
| Arquivo | Função |
|---|---|
| `vulkan/shaders/vk_moe_pair_swiglu_q4k.comp` | MoE roteado `Q4_K gate/up` pair matvec + SwiGLU → `mid` |
| `vulkan/shaders/vk_moe_sum6_q4k.comp` | projeção `Q4_K down` somada sobre os slots → `out` |

Dequant de `block_q4_K` (`{u16 d; u16 dmin; u8 scales[12]; u8 qs[128]}`, **144 B**,
QK_K=256), espelhando exatamente o CPU reference:
- `d = f16(blk[0])`, `dmin = f16(blk[2])`, `scales = blk+4`, `qs = blk+16`;
- por grupo de 32 (`k ∈ 0..7`): `byte_off=(k>>1)*32`, `shift=(k&1)*4`,
  `q=(qs[byte_off+l]>>shift)&0xF`, contribuição `(d·sc·q − dmin·m)·x[l]`;
- `q4_k_get_scale_min(k, scales, &sc, &m)` idêntico a `ds4.c:3518`.

**Ponto crítico de paridade:** o MoE Q4_K **não tem o `×0.25`** do kernel IQ2_XXS na
escrita do `mid`. O CPU reference Q4_K é
`mid[slot][row] = silu(gate)·up·route_weight` com clamp idêntico (`gate≤clamp`,
`up∈[−clamp,clamp]`). Foi essa diferença que precisou ser acertada na validação.

### 2.2 Backend C (`ds4_vulkan.c`, +197 linhas)
- **`ds4_vk_routed_moe_q4k_impl(...)`**: função dedicada para o par Q4_K, com validação,
  rebase TP-EP (mesma lógica de `ds4_vk_tp_expert_range`), dispatch do par e do sum6
  com push-constants dedicados (104 B / 88 B, layouts conferidos contra os shaders).
- **Hook no `ds4_vk_routed_moe_impl`**: quando `gate_type==12 && down_type==12` desvia
  para a função Q4_K antes da recusa IQ2/Q2 (o caminho IQ2/Q2 fica intocado).
- **`ds4_gpu_attention_noncausal_raw_batch_heads_tensor(...)`**: implementada reutilizando
  o kernel de atenção já validado `ds4_vk_attn_prefill_common`, com
  `pos0 = n_raw−1`, `first_kpos = 0`, `window = 0`, `ring = true`. A máscara causal do
  kernel é `kpos <= qpos` (kpos = first_kpos+k); ancorando `pos0` em `n_raw−1`, todo
  `qpos >= n_raw−1 >= kpos` → **toda chave visível = atenção não-causal completa**, com o
  sink aprendido por head. Sem tocar no kernel otimizado `vk_attn_prefill.comp`.
  Requer `head_dim == 512` (válido para o DS4 Flash: `DS4_N_HEAD_DIM = 512`).
- Incluiu os headers SPIR-V novos (`vk_moe_pair_swiglu_q4k.spv.h`,
  `vk_moe_sum6_q4k.spv.h`).

### 2.3 Stubs removidos (`vulkan/ds4_vk_stubs.c`, −31)
- Removido o stub de `ds4_gpu_attention_noncausal_raw_batch_heads_tensor` (a
  implementação real vive em `ds4_vulkan.c`; o stub causaria símbolo duplicado).

### 2.4 SPIR-V
`vulkan/shaders/gen_spv.sh` compila automaticamente todo `*.comp` → `.spv` + `.spv.h`
(self-contained). Adicionou `GL_NV_explicit_typecast` (necessário para os casts `uint()`
usados nos shaders, como nos demais kernels).

## 3. Validação (harness de paridade, executado nesta máquina)

Adicionei ao `tests/test_vulkan_parity.c` (+217 linhas):

| Teste | Objetivo |
|---|---|
| `q4k_row_cpu()` | oracle fp64 de dequant+dot Q4_K (idêntico a `ds4_vec_dot_q4_K_f32`) |
| `test_moe_q4k()` | MoE Q4_K completo (gate/up/down) contra o oracle; verifica `mid` e `out` |
| `test_attn_noncausal()` | atenção não-causal raw contra `attn_prefill_q_cpu` com `qpos=n_raw−1` |

Tolerâncias:
- `mid`/`out` do MoE Q4_K: **2e-3** (mesma classe do Q2_K down / gate do MoE do projeto:
  a subtração de `dmin` introduz cancelamento fp32-vs-fp64; o 5e-4 herdado do IQ2 sem
  cancelamento era apertado demais para Q4_K);
- atenção não-causal: **5e-4** (bit-próximo do kernel de atenção validado).

```
ds4: Vulkan parity: 1857 checks, 0 failures
```

O binário principal `ds4` reconstruiu limpo e o modelo base segue saudável
(prefill 9.24 t/s, decode 15.65 t/s nesta box).

## 4. Ressalvas e trabalho pendente

1. **Validação end-to-end do DSpark não feita nesta box.** O DSpark single-node
   **não cabe em memória** aqui (91 GB): modelo base 80.76 GiB + suporte ~6 GiB + KV >
   91 GB → aborta em `ds4: ... failed to map support model views` (limitação de
   memória, **não** bug de código; o modelo base carrega e roda normalmente). No setup
   **tp-ep** o líder tem a base sharded e sobra espaço — o DSpark iniciava e é exatamente
   onde os dois novos kernels entram em ação. **A validação do ganho real deve ser feita
   no par tp-ep** com o binário reconstruído.

2. **`ds4_gpu_register_support_map` continua stub** (`vulkan/ds4_vk_stubs.c`) — afeta
   apenas o caminho **multi-GPU/multi-tier** (`engine_install_dspark_support_cache`, que
   retorna cedo quando `!multi_tier`). No single-GPU/tp-ep não é exercitado. Pode ser
   implementado depois para suportar single-node em máquina com RAM suficiente.

3. **Outros stubs** (`ds4_gpu_dspark_markov_argmax_tensor`, etc.) têm fallback CPU e não
   bloqueiam o draft (a cabeça Markov cai no CPU path que funciona).

## 5. Como validar o ganho real (tp-ep, líder)

```sh
./ds4 --tensor-parallel --role leader --listen HOST PORT --tp-expert-percent 60 \
      -m ds4flash.gguf \
      --mtp /home/terminator/ai_models/Deepseek-v4-U2-GGUF/DeepSeek-V4-Flash-DSpark-support-0731.gguf \
      --dspark -p "Hello" -n 64 --temp 0
```

- `DS4_DSPARK_SPEC_LOG=1` deve parar de mostrar `DSpark spec skip no-draft` (antes
  aparecia continuamente porque `dspark_draft_valid` nunca ficava `true`).
- Comparar t/s com e sem `--dspark` (mesmo seed) para medir o ganho especulativo.

## 6. Arquivos alterados

```
vulkan/shaders/vk_moe_pair_swiglu_q4k.comp   (novo)
vulkan/shaders/vk_moe_sum6_q4k.comp          (novo)
vulkan/shaders/spv/vk_moe_pair_swiglu_q4k.{spv,spv.h}   (novo, gerado)
vulkan/shaders/spv/vk_moe_sum6_q4k.{spv,spv.h}          (novo, gerado)
ds4_vulkan.c                                 (MoE Q4_K + atenção não-causal)
vulkan/ds4_vk_stubs.c                        (remove stub da atenção não-causal)
tests/test_vulkan_parity.c                   (q4k_row_cpu + test_moe_q4k + test_attn_noncausal)
```

---

## 7. Addendum (2026-08-19, sessão seguinte) — último stub do caminho DSpark

### 7.1 Diagnóstico com o `DS4_DSPARK_PROBE=1` do usuário (tp-ep, líder)
Probe confirmou que o stage chain **roda** após o fix do §2 (stage0=ok, stage_chain=ok
3/3, noncausal_attn=ok) — antes era tudo `no-draft` por causa dos stubs. Porém o draft
permanecia **degenerado**: `proposal_len=1 proposal0=0` (markov sempre propõe token 0)
e o confidence head cortava quase tudo (`confidence0` quase sempre < threshold 0.7) →
`accepted` = **0** → **nenhum ganho especulativo** (os ~8–9.6 t/s observados são a taxa
base do par tp-ep, não ganho de DSpark). Importante: **temp=0.7 não testa DSpark** — o
caminho especulativo só existe em `temperature <= 0` (`ds4_cli.c:578`).

### 7.2 Auditoria completa dos stubs do caminho DSpark
Cruzando `vulkan/ds4_vk_stubs.c` com todas as funções chamadas pelos caminhos do draft
(stage0/stage_chain/final_hidden/base_logits/fused setup/ring-maintain), o **único stub
real restante** era `ds4_gpu_pack_slot_rows_f32_tensor` — empacotador do target-hidden
que alimenta o `main_proj` (primeiro token do draft) no caminho stage0 batch.

### 7.3 Implementado
- **`vulkan/shaders/vk_pack_slot_rows.comp`** (novo): gather f32 `[n_slots][slot_cap][width]`
  → `[n_rows][n_slots][width]` (espelho do Metal `ds4_gpu_pack_slot_rows_f32_tensor`).
- **`ds4_vulkan.c`**: implementação `ds4_gpu_pack_slot_rows_f32_tensor` (+ include e
  registro do pipeline).
- **`vulkan/ds4_vk_stubs.c`**: removido o stub.
- **`tests/test_vulkan_parity.c`**: `test_pack_slot_rows` (bit-exact).

### 7.4 Validação
```
ds4: Vulkan parity: 1862 checks, 0 failures   (pack slot rows bit-exact)
```
Binário `ds4` reconstruído e pronto para o teste do par tp-ep.

### 7.5 Ressalva (importante)
O `pack_slot_rows` é usado no caminho **stage0 batch** (e no probe); o caminho **fused**
do decode (run real sem probe) preenche o `main_x` diretamente e **não** passa por esse
stub. Portanto, se no teste do par tp-ep o draft ainda sair `proposal0=0`/0 accepts, o
foco muda para a **correção numérica do hidden do backbone** (meus kernels Q4_K /
atenção em integração real) ou para a cabeça **Markov/confiança** — e o teste decisivo é
rodar o stage chain do DSpark (só o support GGUF ~6 GB, cabível aqui) contra o CPU
reference para comparar o hidden, sem precisar da base de 80 GB.
