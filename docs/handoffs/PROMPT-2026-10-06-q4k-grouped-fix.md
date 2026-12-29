# PROMPT de retomada — 2026-10-06 (consertar o caminho agrupado Q4_K×Q8_K)

Cole isto na próxima sessão (depois de `scripts/pi-safe.sh -c` e de ler
`docs/handoffs/RESUME.md`):

---

Retome exatamente pelo **bug do caminho agrupado Q4_K×Q8_K** do MoE
DeepSeek.  O caminho TEM que funcionar: é o §9/D02 do
[AUDIT-2026-10-06-modelos-finais-tp-ep.md](../audits/AUDIT-2026-10-06-modelos-finais-tp-ep.md)
e o que destrava o prefill longo do target final (hoje o F32 simples
estoura o watchdog `gfx_0.0.0` de 60 s no worker 8500G em chunks ≥ 256).
Estado no topo de `docs/handoffs/RESUME.md`; relatório da sessão em
`docs/handoffs/HANDOFF-2026-10-06-modelos-finais-implementacao.md` (§5
item 1).  Binário atual `ds4`=`84f025408a692069` (líder + worker
sincronizados), nada rodando, Xorg vivo, nada commitado.

## Estado do suporte (não reabrir)

DeepSeek Q4_K e Qwen Q8_0 **já rodam E2E no par 50/50** com Xorg ativo e
admissão real (smokes OK, determinismo 2/2, zero ring resets).  O default
do MoE Q4_K é o **par/sum6 F32 simples validado** (gates `MOE_ONLY` 126/0,
`Q4K_ONLY` 37/0).  Não mexer nisso: o caminho agrupado é **opt-in**
(`DS4_VK_MOE_Q4K_GROUPED=1`) e é o que precisa ser consertado.

## O bug (evidência já coletada — não repetir o debug)

- Reprodutor exato: `DS4_VK_MOE_Q4K_ONLY=1 DS4_VK_MOE_Q4K_GROUPED=1
  DS4_VK_Q4K_Q8K_TOKENS=2 tests/test_vulkan_parity` → **43 checks, 2
  falhas**: `q4k q8k mid max_rel_err=3.4e3` e `out max_rel_err=2.0`.
  Com NT=1 (F32) a diferença é só o contrato de ativação (esperado).
- O **oráculo CPU** `dot_q4_k_q8_k_row_ref` e uma **emulação CPU do
  kernel** (mesma ordem lane=8c+g, mesmos nibbles, mesmos bsums) batem
  entre si (35.996388 vs 35.9964).  A leitura do GPU é que diverge.
- Debug instrumentado no `vk_moe_pair_swiglu_q4k_q8k_t4.comp` mostrou,
  para `tile_id=0, r0=0, sg=0, lane=0 (c=0,g=0), row=0, k=0, t=0`:
  - `gb - gate_base = 0` e `q4a - gb = 16` → endereços exatamente onde
    deviam estar;
  - `d=0.0200043` e `dmin=0.0010004` **corretos** (bytes do modelo
    `1f 25 19 14`);
  - `sc=0`, `m=28` **corretos** (scales lidos em `gb+4`);
  - `gw` (qs do peso em `gb+16`) lido como **0** (o modelo tem
    `00 03 06 09` → `0x09060300`);
  - `xw` (q8 da ativação em `xq+4`) lido como **0x0007ef06** (o buffer
    tem `c7 e0 fd 48` → `0x48fde0c7`); o `xd` em `xq+0` está correto.
  - O mesmo padrão se manteve com: carga u32 (`RefU32`), carga byte a
    byte (`RefU8`), endereços recomputados explicitamente em `uint64_t`
    (inclusive a partir de `pc.xq_addr`/`pc.gate_base`, não do `gb`).
  - Sentinelas escritos no mesmo `if` (dst_up[13..15]) aparecem no
    readback → o bloco executa e escreve no buffer certo.
- Conclusão da sessão: **o kernel lê bytes errados em offsets > 0 do
  mesmo buffer** (offset 0 correto) e não é aritmética de endereço —
  cheiro de miscompilação do RADV/ACO para esta estrutura de shader.
- O **down tile** `vk_moe_down_tile_q4k_q8k.comp` usa o mesmo padrão de
  leitura (`RefU32(rbase + 16u + byte_off + cc*4u)`) e provavelmente tem
  o mesmo problema: validar junto.

## Plano recomendado (na ordem)

1. **Reescrever o par a partir do shader IQ2 validado.**
   Copiar `vulkan/shaders/vk_moe_pair_swiglu_ot3_tile_q8k_t4.comp`
   (que passa o gate Q8_K do IQ2) e mudar **somente** o decode do peso:
   trocar o bloco IQ2 (grid/signs, 66 B) pelo decode Q4_K (144 B,
   `q4ksm`, `q4_word`, `dotPacked4x8`).  Manter idênticos o push
   constant (128 B, `pair_tile_args_t`), o mapeamento de lanes, a carga
   do `xw` (Q8_K), o `subgroupClusteredAdd(8)`, os stores e a estrutura
   de loops.  Isso isola qualquer diferença estrutural que eu possa ter
   introduzido.  Fazer o mesmo para o down a partir de
   `vk_moe_down_tile_q8k.comp` (96 B, `down_tile_args_t`).
2. **Se persistir, isolar o load.**  Num shader mínimo de teste (pode ser
   um caso novo em `tests/test_vk_microbench.c` ou um gate novo do
   parity), ler um buffer conhecido em offsets 0/4/16/44 com `RefU32` e
   `RefU8` e devolver os valores; se o offset >0 vier errado num shader
   trivial, é miscompilação do driver e o workaround passa a ser
   estrutural (ex.: carregar o bloco inteiro de 144 B como 18 `uvec4`
   via `RefU32` com índice, ou `RefU8` com índice em vez de aritmética
   de endereço).
3. **Workarounds a testar** (do mais barato ao mais caro):
   - Indexar o buffer com índice de array em vez de endereço:
     `RefU32(gb).v[4 + cc]` para o qs (offset 16 B = índice 4);
   - Carregar o bloco como `uvec4`/`RefU32` com um único endereço base e
     índices constantes;
   - Passar o qs base como `RefU32` separado no push constant (o IQ2 usa
     `x_raw` livre; há 8 B livres no PC?  não: 128 B cheios — usar
     `x_raw` como base de qs do gate, e o up vem com stride fixo);
   - `#pragma unroll` desligado no loop de `cc` (se o unroll estiver
     envolvido na miscompilação).
4. **Paridade.**  Rodar NT=2, 4, 8, 16 (`DS4_VK_Q4K_Q8K_TOKENS`) com
   tolerância 5e-4 no mid e 2e-3 no out; depois o gate completo
   (`DS4_VK_MOE_Q4K_ONLY=1 DS4_VK_MOE_Q4K_GROUPED=1`) tem que dar 43/0.
5. **E2E no par (worker 8500G, Xorg ativo, 50/50).**  Quando a paridade
   fechar:
   - `scripts/tp-final-run.sh deepseek-q4k
     docs/audits/artifacts/final-models-tp-ep-20261006/prompts/smoke-france.txt
     16 2048` (smoke curto, confirmar o path agrupado ativo nos DOIS
     ranks e saída coerente);
   - prompt longo `prompts/promessi-tp1024.txt` (1016 tok, 2 chunks de
     512) — era o que estourava o watchdog; medir prefill t/s e conferir
     `verdict=OK`, zero ring resets, `moe_q4k` nos dois ranks;
   - repetir 2× para determinismo (stdout md5).
   Filas: `docs/audits/artifacts/final-models-tp-ep-20261006/queue-*.queue`
   com `scripts/vk-queue.sh --detach --state ...` (o harness já checa
   drain do worker, RDMA por rank e guard 82 GiB).
6. **Promover ou manter opt-in.**  Se a paridade E2E fechar, promover o
   agrupado como default (e deixar o F32 como fallback/kill switch), ou
   manter `DS4_VK_MOE_Q4K_GROUPED=1` nos scripts se houver dúvida de
   estabilidade no 740M.  Documentar no handoff/RESUME.

## Critérios de aceite

- Gate `DS4_VK_MOE_Q4K_ONLY=1 DS4_VK_MOE_Q4K_GROUPED=1`: **43/0** em
  NT=2 e NT=16.
- Smoke curto e prompt longo de 1016 tok no par 50/50: `verdict=OK`,
  exits 0, zero ring resets, saída coerente, `moe_q4k` L+W, determinismo
  2/2.
- Bench de 256 tokens do caminho agrupado **menor** que o F32
  (referência: 73 ms agrupado vs 1092 ms F32 no 780M — o número
  agrupado ainda não é confiável por causa do bug).
- Nada commitado sem o usuário pedir.

## Comandos/arquivos úteis

- Shaders: `vulkan/shaders/vk_moe_pair_swiglu_q4k_q8k_t4.comp`,
  `vulkan/shaders/vk_moe_down_tile_q4k_q8k.comp`; referências validadas
  `vk_moe_pair_swiglu_ot3_tile_q8k_t4.comp` e `vk_moe_down_tile_q8k.comp`.
- Dispatcher: `ds4_vk_routed_moe_q4k_q8k` e o branch Q4_K em
  `ds4_vk_routed_moe_impl` (`ds4_vulkan.c`); o branch usa o
  `g_moe_rl_*`/`g_moe_tile_*`/`g_moe_q8k_*` compartilhados com o IQ2.
- Gate/teste: `test_moe_q4k` em `tests/test_vulkan_parity.c` (seção
  Q8_K gated por `DS4_VK_MOE_Q4K_GROUPED=1`).
- Rebuild: `make -j16 vulkan-incremental tests/test_vulkan_parity` e
  `scp ds4 root@10.10.10.2:/root/ds4-cluster/ds4` (o harness registra os
  hashes dos dois ranks no status).
- Harness do par: `scripts/tp-final-run.sh` (auto-detecta RDMA ativo,
  checa drain do worker, guard 82 GiB/5000 MiB).
- O worker 8500G congelou 2× sob carga sustentada de GPU nesta sessão
  (power cycle manual); se ele cair, avisar o usuário antes de rebootar.

## Não fazer

- Não usar `DS4_VK_SKIP_MEM_GATE=1` como solução (o harness já roda com
  admissão real por padrão).
- Não rodar bateria longa dentro de tool call: usar `vk-queue --detach`.
- Não mexer no caminho F32 simples (validado) nem no suporte Qwen.
- Não retomar a bateria DSpark arquivada (espera o 8700G).
