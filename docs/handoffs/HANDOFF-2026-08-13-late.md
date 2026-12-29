# HANDOFF — 2026-08-13 (fim de sessão, máquina vai desligar)

**ESTADO: build quebrado no meio da correção do `vk_moe_sum6_ls.comp` — NÃO rode
o modelo. O resto da árvore está commitado e verde (parity 1763/1763 com o
LS desligado).**

## O que foi entregue na sessão (commits em main)

| Commit | Conteúdo | Ganho |
|---|---|---|
| `406aa21` | OT-0: probe subgroup (pipelines wave32), dump registradores, timestamps DS4_VK_TS=1 | diagnóstico |
| `5989f6f` | OT-3: MoE pair bfe+unroll (DEFAULT) | **decode +10.6%** (8.78 t/s) |
| `22675c2` | fixes do TS (pool 65536, take sem gate, cleanup flush) | prefill profile |
| `6d0bbe2` | docs sessão 3 + design OT-5.1 | — |
| `d632f03` | OT-5.1 tiled attention A/B: NÃO transferiu (−5%) — atrás de env | descartado |
| `62ee072` | OT-5.3 token-tiled Q8_0 GEMM (env) | prefill +27.8% (6.75→8.63) |
| `52c3730` | OT-5.3 GEMM = DEFAULT (n_tok≥32), tokens idênticos | prefill +32% (7.53→9.96) |
| `e4e9dfc` | attn prefill loads vec4 + groups tiled (DEFAULT) | **prefill 11.19 t/s (+65.8%)** |

**Progression do prefill (ds4-bench 1024 fresh): 6.75 → 8.63 → 10.12 →
11.19 t/s.** Paridade 1757/1757 após `e4e9dfc`.

## Investigação em andamento: OT-5.2 MoE LDS (pair+sum6 com x/mid em LDS)

**Motivação:** o prefill MoE pair relê o x do token 3072× (50 GB/camada de
51.5 GB; 460 ms/camada medido) e o sum6 relê o mid 2×256× (25 GB/camada;
247 ms/camada). Redesign com LDS promete MoE 30.4 s → ~2-4 s.

### Estado do par LS (`vk_moe_pair_swiglu_ls.comp`) — ✅ FUNCIONA

- x do token em LDS (16 KB), workgroup 256 thr = 1 token × 6 slots × 256 rows,
  grid (ne0/256, n_tokens, 1); mapping lane=valor (LDS sem conflito de banco).
- O teste do harness: `moe real mid max_rel_err < 5e-4` PASSA → o pair LS
  está correto. Atrás de `DS4_VK_MOE_LS=1`.

### Estado do sum6 LS (`vk_moe_sum6_ls.comp`) — ❌ BUG IDENTIFICADO, CORREÇÃO INCOMPLETA

**Sintoma:** `moe real out max_rel_err=2.55` (got ~1/100 do exp) em TODAS as
variantes (ls, nols, oracle_struct, oracle_nolds). O mid (entrada) está
bit-exato; o dump GPU vs CPU dos dados (dall/dmin/q/sc/yl) é IDÊNTICO; o
mapping lane=valor foi validado em C (`/tmp/test_map.c`: q2k_ls ==
q2k_row_cpu, rel=2.9e-8).

**CAUSA RAIZ (encontrada no final):** o `out[row]` deve ser a SOMA dos 6
slots, mas o shader escrevia `pc.dst` DENTRO do loop de slots (sobrescrevia
— o out[0] ficava = só o último slot ≈ 2.126 vs exp 13.78 = 6 slots) E o
grid z=2 (2 grupos de 3 slots) fazia workgroups diferentes sobrescreverem o
mesmo out. O sum6 ORIGINAL acumula `sumf` sobre os slots e escreve 1×.

**Correção aplicada (INCOMPLETA — o shader atual NÃO compila):**
- grid z=1, todos os 6 slots no loop interno, acc por (rr) acumulando os 6,
  write 1× por row DEPOIS do loop de slots.
- LDS = 4 slots × 2048 = 32 KB (o limite); slots 4-5 lidos direto do mid.
- **ERRO DE COMPILAÇÃO ATUAL:** `vk_moe_sum6_ls.comp:149: 'acc' : undeclared
  identifier` — o python edit deixou o `float acc = 0.0f;` dentro do loop s
  (agora o loop s é interno ao rr) e há chaves desbalanceadas (o bloco do
  `if (slot...)` + o loop c). PRECISA REESTRUTURAR O SHADER À MÃO.

### Próximos passos exatos

1. **Reescrever `vulkan/shaders/vk_moe_sum6_ls.comp` com a estrutura:**
   ```glsl
   for (uint rr = 0u; rr < 32u; rr++) {
       float acc = 0.0f;                       // acumula os 6 slots
       for (uint s = 0u; s < 6u; s++) {        // TODOS os slots
           if (s >= pc.n_expert) continue;
           exp_id = selected[...]; if inválido continue;
           dbase/brow = ...;
           for (uint c = 0u; c < nb; c++) {
               yl = (s < 4u) ? mid_lds[s*ne00 + c*32 + lane]
                             : pc.mid.v[token*(mid_token_bytes>>2) + s*ne00 + c*32 + lane];
               ... o mapeamento lane=valor (j,k,ir,iq,u16i,sc,dall,dmin,qv) ...
               acc += dall*qv*(sc&0xF)*yl - dmin*(sc&0xF0)*yl;   // f=1 (o 4^k cancela)
           }
       }
       tot = subgroupAdd(acc);
       if (lane == 0u) pc.dst.v[token*pc.ne0 + r0 + rr] = tot;
   }
   ```
2. **Wrapper (`ds4_vulkan.c`):** o sum6 LS já degrada com guard; mudar o
   dispatch para `(out_dim/256, n_tokens, 1)` (z=1, não 2) e o guard do LDS
   para `expert_mid_dim == 2048 && out_dim % 256 == 0 && n_expert <= 6` (já
   existe). O par LS fica igual.
3. **Limpar os TEMPs:** remover `vk_tmp_dump_sum6.comp`, `vk_moe_sum6_nols.comp`,
   `vk_moe_sum6_oracle_struct.comp`, `vk_moe_sum6_oracle_nolds.comp` e os
   blocos TEMP no harness (o dump do down, os prints OUT[], o lane0 acc, o
   dump em `et`/`ot`) e no wrapper (modos '2','3','4','5'). Manter:
   `vk_moe_pair_swiglu_ls.comp`, `vk_moe_sum6_ls.comp` (corrigido), env
   `DS4_VK_MOE_LS=1`.
4. **Testar:** `make tests/test_vulkan_parity` com `DS4_VK_MOE_LS=1` →
   esperado `moe real out max_rel_err < 2e-3`. O harness já roda o pass LS
   (bloco após os modos 0-4).
5. **Microbench/modelo:** se a paridade passar, microbench do pair+sum6 LS
   (o M8 já tem o A/B do pair) e 1 run do modelo (ds4-bench 1024 fresh com
   `DS4_VK_MOE_LS=1`) → esperado MoE 30.4 s → ~2-4 s → prefill ~13-14 t/s.
   Depois flip do default (como o Q8 tiled).

### Notas de segurança do box

- `free -g` deve mostrar ~85-88 livres antes de run do modelo; nunca 2 runs
  pesados back-to-back (o drain da arena atrasa → vkAllocateMemory -2).
- O build atual NÃO compila (o sum6_ls) — `make vulkan` falha até a correção.
- O harness SEM `DS4_VK_MOE_LS` está verde (1763/1763) — o LS é opt-in.
- Os shaders temporários estão referenciados no wrapper (`vk_tmp_dump_sum6_spv`
  etc.) — o `make vulkan` atual falha no sum6_ls ANTES de chegar neles.

## Receitas de run (box 96 GB)

- Prefill A/B: `./ds4-bench --cuda -m ds4flash.gguf --prompt-file tests/long_context_story_prompt.txt --ctx-start 1024 --ctx-max 1024 --step-incr 1024 --gen-tokens 0` (~5 min)
- Tokens: `./ds4 --cuda -m ds4flash.gguf --prompt-file /tmp/prompt_mid.txt -n 8 --seed 42 -c 4096 --prefill-chunk 512` (saída esperada: "ked inside his shirt. He had")
- Envs ativos: `DS4_VK_MOE_LOAD_MODE=4` (default), `DS4_VK_Q8_TILED` (default on), `DS4_VK_Q8_GROUPS_TILED` (default on), `DS4_VK_ATTN_PREFILL_TILED` (off), `DS4_VK_MOE_LS` (off), `DS4_VK_TS=1` (timestamps), `DS4_VK_DUMP_REGS=1` (registradores).
