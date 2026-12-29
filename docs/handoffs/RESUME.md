# RETOMADA 2026-10-12 — A/B parcial Qwen Q8_0 no par 8700G/8500G

Leia o [handoff da medição](HANDOFF-2026-10-12-desempenho-parcial-qwen-8700g-8500g.md),
o [audit](../audits/AUDIT-2026-10-12-desempenho-parcial-qwen-8700g-8500g.md)
e os [artefatos](../audits/artifacts/qwen-q8-current-8700g-8500g-20261012/README.md).
No A/B 50/50 Qwen Q8_0 (chunk64, ctx1024, 32 tokens), `2bcdedde…` T4 foi
comparado à build atual `9313b96d…` T8 + plano host-exact. O prefill caiu de
20,47 para 19,84 t/s (−3,08%); geração 6,71 para 6,68 t/s (−0,45%, neutra).
32 tokens tiveram logprobs idênticos; 8/8 runs passaram sem ring/CS faults.
Resultado parcial, sem ganho demonstrado no par 8700G/8500G. O worker ativo
continua no binário anterior; a cópia candidata temporária foi removida.
Repetir o A/B final no par 8700G/8700G, split 50/50. Antes de outra fila GPU,
rodar `scripts/pi-resume.sh` e confirmar drenagem dos dois nós.

# HISTÓRICO — execução da auditoria Qwen Q8_0 final — 2026-10-12

Leia o [handoff de execução](HANDOFF-2026-10-12-execucao-qwen-q8-final.md)
e o [audit](../audits/AUDIT-2026-10-12-execucao-qwen-q8-final.md). Q01–Q04
foram corrigidos; T8 com plano exato é default por shape em M64/M65/M128,
com T4 nos demais. Build passou; SPIR-V passou `spirv-val`; wrapper Qwen
15.815/0, incluindo sentinela NaN, plano sem experts locais e crescimento /
shrink do scratch. K-slice exit 0 e input F32 curto rejeitado antes do
dispatch. Wrappers mediram +15,48%/+16,31% em M65/M128 e +16,07%/+16,52% em
duas medições M64 contra T4/metadata GPU no 8700G.

Sem A/B GGUF: líder ainda headless, e `tp-final-run.sh` exige Xorg. Worker
permanece 8500G com binário anterior; não foi escrito nem atualizado. Manter
split 50/50 e fazer a qualificação final quando o worker for 8700G. O router
Q8 residente na GPU continua condicionado ao perfil E2E e à equivalência de
IDs/pesos/digest nos dois ranks. Nenhum commit. Antes da próxima fila GPU,
rodar `scripts/pi-resume.sh` e conferir que o sistema está drenado.

# HISTÓRICO — auditoria Qwen Q8_0 final readonly — 2026-10-12

Leia o [audit](../audits/AUDIT-2026-10-12-qwen-q8-final-shaders-readonly.md)
e o [handoff](HANDOFF-2026-10-12-qwen-q8-final-shaders-readonly.md).
Artefatos: `docs/audits/artifacts/qwen-q8-final-readonly-20261012/`.
Nenhum código/shader/binário de produção alterado: 1.270 hashes iguais.
Wrappers Qwen 166/0 e K-slice rc0; 61 labels de bancada rc0,
1.022 paridades normais sem falhas e 10.731 amostras. Sem nova inferência.

Achados abertos: Q01 merge contamina saída com partial remoto NaN/peso zero;
Q02 guard K-slice esquece conversão elementos F32→bytes; Q03 crescimento
T4 perde owner antigo de tile_count. Nenhum deles corrigido nesta sessão.
T8 é próximo candidato: wall mediano +9,70%/+14,55%/+12,81% em M64/65/128,
paridade exata e repetições positivas; **protótipo, não promovido**.
Produção continua T4 lazy M≥64. Grade exata e plano de rotas/workspace
estão propostos no audit, com gates de integração e E2E ainda necessários.
Correção histórica: unsetenv(R2) já deixa R2 ON no padrão atual.

Local/worker mantêm SHA256
`2bcdeddecd90ed9dd3b91a385f7ae5a1d3ff95aa59549c7adcc8f410aedb87b4`.
Líder 8700G, worker 8500G temporário; split 50/50, alvo final 8700G/8700G.
Sessão headless após reboot, sem faults novos; contador zero neste boot
não apaga os sete CS faults históricos. Guard pico GTT 0,915 GiB,
MemAvailable mínima 86,73 GiB. Rodar pi-resume antes de nova fila GPU.

# HISTÓRICO 2026-10-12 — fechamento Qwen T4 down-lazy

Leia o [audit de fechamento](../audits/AUDIT-2026-10-12-fechamento-seletores-qwen-t4-lazy.md)
e o [handoff](HANDOFF-2026-10-12-fechamento-seletores-qwen-t4-lazy.md). Base:
[audit de execução](../audits/AUDIT-2026-10-11-execucao-revisao-seletores.md)
e [revisão readonly](../audits/AUDIT-2026-10-11-revisao-seletores-proximos-alvos-readonly.md).
Artefatos e filas: `docs/audits/artifacts/selector-completion-20261011/`.

N4 foi promovido: Qwen T4 down-lazy é default na forma final
(`2560/640/10 slots`) para M≥64. Rotas TP reais p10/p50/p90 nos dois ranks e
30 microbenchmarks deram redução GPU positiva em todos os casos; o wrapper
passou 166/0 incluindo scratch M64→M83→M64. A/B M64/M65 passou sem divergência;
REPL 3-turnos deu stdout idêntico. O prefill E2E M64 marcou +1,90%; geração
ficou neutra (+0,15%). `DS4_QWEN_MOE_Q8_T4_LAZY=0` é rollback diagnóstico, não
opt-in.

Executável local e worker `/root/ds4-cluster/ds4`: SHA256
`2bcdeddecd90ed9dd3b91a385f7ae5a1d3ff95aa59549c7adcc8f410aedb87b4`.
Controle anterior `ba2a444410f63f1e88cccf586d593708b7e0c85fcfc6d25e510c1e99e3bd1194`
preservado nos dois nós. Hardware ainda é líder 8700G/780M e worker
8500G/740M; manter split 50/50 e repetir a qualificação final no par
8700G/8700G. A matriz geral DeepSeek/rotas e estados fora das formas medidas
continua aberta; sem nova campanha DeepSeek de alta memória nesta sessão.

Pós-fila: nenhum processo DS4, GTT local 0,26 GiB, MemAvailable 88,9 GiB,
Xorg vivo e contador amdgpu 7 sem delta. Worker drenado. `make -j16
tests/test_vulkan_parity` e a execução filtrada Qwen passaram (166/0);
`test-compare-logits` segue 8/8. Nenhum commit. Rodar `scripts/pi-resume.sh`
antes de qualquer nova fila GPU.

# HISTÓRICO — checkpoint 2026-10-11 anterior ao fechamento N4 M64

Handoff da etapa: [execução dos novos shaders](HANDOFF-2026-10-11-execucao-novos-shaders.md).

Os três seletores vencedores estão implementados e ativos por shape, sem opt-in:
Qwen T4 lazy Q8 (pair M≥64/down M≥83 na forma final de 10 slots),
output_a groups8 em grid.z (M64/M≥256; M128 permanece no loop) e QSA
K-slice RR4/TR12 (shape compacta, M17/M83). Rollback via env existe apenas
para diagnóstico. O audit consolidado em
../audits/AUDIT-2026-10-11-novos-shaders-proximas-otimizacoes-readonly.md
registra seletor, medições e limites; artefatos em
docs/audits/artifacts/shader-next-readonly-20261011/.

Build make -j16 vulkan-incremental tests/test_vulkan_parity tests/test_kslice
passou. Wrappers: Qwen 121/0, output_a 226/0 e K-slice bit-exato. A/B TP
parcial no par 8700G/8500G concluiu 4+4 por braço: Qwen prefill 20,985→23,145
t/s (+10,29%); DeepSeek 33,725→33,825 t/s (+0,30%). Trajetórias passaram o
contrato. Todos os 16 labels de performance passaram, com zero fault nos
braços ON. Resultados da fila concluída: state-tp-e2e-partial-final-20261011/.

Anomalia a carregar adiante: duas tentativas do dump de controle DeepSeek
OFF falharam com dois erros “Not enough memory for command submission” cada
no líder. Pico GTT 80,562 GiB, MemAvailable mínima 7.991/8.039 MiB, nenhum
ring reset; o worker não teve delta. O contador do kernel subiu de 3 para 7.
Isso aconteceu com groupz desativado, inclusive uma repetição após drenagem;
nenhum braço ON falhou. O dump produzido coincide com o controle limpo, mas a
campanha inteira não pode ser declarada sem faults. O guard desktop 82/5000
não preveniu essa falha; revisar seu envelope antes de outra campanha longa.

O binário SHA256 722d271bd1df5b759799d5271d789291391fb4827149e42c94944bc07a4744f4
foi copiado só para /root/ds4-cluster/audit-shader-next-20261011/ds4; o
binário ativo/backup do worker ficaram intactos. Os números são parciais,
orientados pelo 8700G, e não qualificam o par final 8700G/8700G. Não alterar o
split 50/50 com os dados do worker 8500G. Nenhum commit.

# HISTÓRICO: E2E parcial concluído no par 8700G/8500G

O pedido de medir antes da troca do worker foi executado. Leia o
[audit parcial](../audits/AUDIT-2026-10-11-validacao-parcial-8700g-8500g.md)
e o [handoff da campanha](HANDOFF-2026-10-11-validacao-parcial-8700g-8500g.md).
Artefatos completos: `docs/audits/artifacts/partial-8700g-8500g-20261011/`.

Foram concluídos 47 runs: fila principal 41/41, diagnóstico REPL 4/4 e
comparação com prompt aparado 2/2. O hardware era líder 8700G/780M e worker
8500G/740M, split 50/50, contexto 2048, gate de memória ativo, RDMA e Xorg
vivo. Todos os processos terminaram com exit 0; um erro amdgpu de submissão
ocorreu durante N1 e impede considerar esse A/B uma qualificação limpa.

- N1 `output_a` tile64: 33,45→33,71 t/s de prefill (+0,78%); sem a amostra
  `n1-on-6`, 3 ON vs. 4 OFF dá +0,75%. Repetir com o gate corrigido.
- N2 T4 bound: 20,690→21,055 t/s (+1,76%); stdout igual e dumps bit-exatos.
- QSA M83: 20,680→21,065 t/s (+1,86%); contrato near-tie aprovado, não
  bit-exato entre braços.
- REPL M20 concluiu três turnos e repetiu deterministicamente por braço.
  Entre braços, diverge no token 14 após near-tie de margem 0,01, aceito pelo
  critério vigente; as continuações usam históricos diferentes.
- Fallback RDMA single-fragment/cap64 passou trajetória 32/32 contra cap128,
  top-8 8/8 e drift zero.

O kernel registrou três erros de “Not enough memory for command submission”
no dia: dois antes da campanha e um durante `n1-on-6`. O evento ocorreu com
GTT máxima de 80,48 GiB e MemAvailable mínima de 8.071 MiB; não houve ring
reset, e o kernel não identifica o PID. O `scripts/tp-final-run.sh` agora
verifica logs e o delta do contador local/remoto. `bash -n` passou; ainda não
houve campanha para exercitar essa nova regra.

O executável ativo nos dois nós tem SHA256
`304029cf8aa2233dac024cf405482818c020023f54d925765a7d76087accd5b2` (TP v14).
O worker permanece 8500G; o executável anterior foi preservado em
`/root/ds4-cluster/ds4.pre-audit-v14-20261011`. Para números finais, repetir
os mesmos A/B no par 8700G/8700G; não extrapolar estes resultados parciais.
Também continuam pendentes a injeção RDMA malformada real e o histograma de
rotas de todas as camadas. Nada foi commitado.

# HISTÓRICO: implementação pós-auditoria, checkpoint anterior ao E2E

O pedido foi atualizado para corrigir os achados implementáveis e integrar as
duas otimizações sustentadas por dados. Fonte atual: protocolo TP **v14**;
`output_a` Q8 agrupado usa tile64 por padrão, com rollback
`DS4_VK_Q8_OUTA_TILE64=0`; T4 Qwen usa o limite seguro `grid.y` e mantém o
tile-count exato; gates T4/D4 agora falham com mismatch ou valor não finito.
O logger de skew por layer também formata `valid_rows` como uint64.

**Audit novo:**
[AUDIT-2026-10-11-implementacao-pos-auditoria.md](../audits/AUDIT-2026-10-11-implementacao-pos-auditoria.md)
e [handoff](HANDOFF-2026-10-11-implementacao-pos-auditoria.md).

**Validado no líder 8700G:** `make vulkan-incremental`; `make
test-tp-verify-protocol test-qwen-t4-grid-bound`; fila Vulkan isolada com
Qwen T4 microbench, D4 direto e paridade de produção Q8-T4; gate T4 repetido
após impor tolerância ao oráculo. `output_a` agrupado M256: memcmp zero,
86/0 checks, tile64 6,603 ms vs convertido 8,535 ms, mediana de 7 pares (relógio monotônico).
T4: 296.003 distribuições provam o limite; paridade Q8-T4 31/0; variações
de bancada byte-exatas e max-rel do oráculo abaixo de 4,6e-6.

**Pendente:** worker segue 8500G e não foi atualizado para o binário v14;
não houve E2E distribuído nem A/B de performance no par assimétrico. Não
iniciar campanha TP até ambos os nós estarem no mesmo binário v14. A fila 4+4
de cauda QSA foi preparada com split50, ctx2048,
`DS4_QWEN_QSA_TAIL_M=0/1` e chunk físico128 explícitos; há fila separada para
continuação/REPL. Ainda falta validação RDMA malformada fim a fim e cobertura
integral do grafo QSA/estado/cache/GDN/rotas/REPL.

O build correto para este checkout/backend é `make vulkan-incremental`.
`make ds4` simples tentou compilar o ramo sem Vulkan e falhou em referências
WIP ausentes em `ds4.c`; ver limitações no audit. Não repetir a suíte Vulkan
completa: uma tentativa anterior perdeu o device e contaminou as etapas
subsequentes. Antes de qualquer nova etapa GPU, rodar `scripts/pi-resume.sh`.

# HISTÓRICO: auditoria somente leitura de 2026-10-11

O audit [read-only](../audits/AUDIT-2026-10-11-pos-lote-implementacoes-proximas-otimizacoes-readonly.md)
e o [handoff](HANDOFF-2026-10-11-auditoria-pos-lote-readonly.md) preservam
as conclusões e evidências anteriores à implementação. Resultados históricos,
como o bench isolado inicial de N1 (7,568→5,278 ms) e N2 (−3,64%/−2,45%),
continuam referenciados no audit novo como dados de decisão, não como o novo
resultado integrado. O worker observado na auditoria permanece 8500G.

# HISTÓRICO: RETOMADA 2026-10-11 (tarde) — D4 C16×64 PROMOVIDO

**Binário `7aa75a3d41244c3f` L+W** (backup `ds4.pre-d4t64` = o anterior).
Máquinas drenadas; Xorg vivo; nada commitado.

**D4 fechado positivo:** o C16×64 tinha um bug (faltava
`layout(local_size_x=32)` → workgroup de 1 lane → lixo).  Corrigido, é
bit-exato vs o caminho convertido (diff 0 em todos os shapes/M) e
**1,35–3,32× mais rápido em M=512**; E2E **+3,0% prefill** (33,87 vs
32,87), trajetória 0,000, paridade CM 63/0.  Default = tile64; kill
`DS4_VK_Q8_CM_TILE=0` (convertido) e `=16` (ilha C16×16).

**D3 FECHADO NEGATIVO (2026-10-11):** dot cru 2,79× a favor do INT8 WMMA,
mas a ilha integral (mesmo decode/epílogo) deu **0,89×** (0,165 vs 0,147
ms) — o epílogo por grupo32 come o ganho; critério do §6 aplicado.
Artefato `deepseek-d3-int8wmma-20261010/` (probe + ilha integral).
**Todas as campanhas do audit (Q1–Q4, D1–D4) estão fechadas**; nada
commitado.

# HISTÓRICO: RETOMADA 2026-10-11 (manhã)

**Estado**: máquinas drenadas; Xorg vivo (um device lost de bancada às
23:4x recuperou com ring reset).  Binário final **`2b591910032ba04f`** L+W
(backup `ds4.pre-d4int` = `72e467745d7fed34`, que tem o tile D4 default
ON — NÃO usar; o final é o opt-in).  Nada commitado.

**Feito no dia**: Q1, D1, D2, Q2, Q3 (todas promovidas; ver abaixo) e as
condicionais D4/Q4/D3:
- **D4**: ilha positiva em M≤64 (bit-exata, 1,2–2,2× sobre conv+CM) mas a
  **integração regride 10,3% em M=512** (28,83 vs 32,13 t/s; trajetória
  0,000).  Ficou **opt-in** (`DS4_VK_Q8_CM_TILE=1`); o default é o caminho
  convertido.  Próximo: variante **C16×64** (dequant do A compartilhado
  por 64 tokens/WG) antes de qualquer promoção.  Paridade CM 63/63.
- **Q4**: ilha medida e **fechada negativa** (CM f16 empata/perde nos
  shapes grandes e tem drift ~2,5% vs o contrato F32 direto; só o output
  compacto ganha 1,28×).
- **D3**: coopmat INT8 confirmado (UINT8×SINT8→SINT32); probe cru
  `vk_mb_d3_int8.comp` + `DS4_MB_D3_ONLY=1` escritos, **run pendente**.

**ATUALIZAÇÃO 2026-10-11 (sessão da manhã):**
- **D3**: probe executado — coopmat INT8 0,440 ms (304,9 GOP/s) vs DP4
  com reuso 1,227 ms (109,4 GOP/s) = **2,79×, diff 0**.  Folga confirma o
  protótipo; próximo: down com gather Q8_K 16×K + decode LDS + epílogo
  por grupo32 + oráculo Q4_K×Q8_K.
- **D4**: cruzamento medido (M=64..512): o tile só vence no `out_b`
  (1,44× em M512); a integração full regrediu 10,3% e o seletor por shape
  ainda regrediu ~2,8% (32,17 vs 33,10) com 1 FAIL `leader-ring-reset` no
  3º run OFF.  Revertido para **opt-in**; binário final
  `deeb1f6408b2151b` L+W.  Próximo: variante **C16×64** antes de qualquer
  nova tentativa.
- Máquinas drenadas; Xorg vivo; nada commitado.

**C16×64 (2026-10-11, tarde):** shader `vk_matvec_q8_0_coopmat_tile64.comp`
+ braço `t64` no bench D4: timing 2,0–5,2× sobre conv+CM em M=512 (o ganho
esperado), mas **saída zerada** (todos os elementos divergem do CM, mesmo
com acumulador constante).  SPIR-V válido, PC conferido, array/indexação já
descartados; suspeitos: push constant do pipeline `pt64` (early-return com
out_dim=0) ou 4 acumuladores coopmat com stores múltiplos no mesmo
`c_tile`.  Fica como ilha; produção segue com tile16 opt-in + caminho
convertido.  Artefato `deepseek-d4-q8cm-20261010/RESULTADO.txt` §C16×64.

**PRIMEIRAS TAREFAS (revisadas):**
1. `make -j16 tests/test_vk_microbench` e rodar
   `DS4_MB_D3_ONLY=1 tests/test_vk_microbench` (probe cru WMMA vs DP4;
   buffers do D4 já corrigidos para 512 tokens).  Se dp4/wmma < ~1,5× no
   dot cru → D3 encerra negativo; senão seguir o protótipo do §6.
2. Rodar `DS4_MB_D4_ONLY=1 tests/test_vk_microbench` (agora com
   M=16..512) para medir o cruzamento real do tile vs conv+CM e decidir se
   a variante C16×64 vale.
3. Se C16×64 for adiante: escrever a variante (4 fragmentos B + 4
   acumuladores por WG, A dequantizado 1× por K-tile), bench em M=64..512,
   paridade e E2E no par DS.
4. Atualizar os artefatos/§§ do audit ao fechar cada item.

**Binários/backups**: `ds4.pre-q1hoist` (Q1), `ds4.pre-d1f16` (D1),
`ds4.pre-d2cm` (D2), `ds4.pre-q2frag`/`ds4.pre-q2q3-promo` (Q2/Q3),
`ds4.pre-d4int` (D4 tile ON).  Filas todas DONE/0 FAIL; a única com
pendência é o bench (não-fila).

# OBJETIVO DO DIA: IMPLEMENTAR O PRÓXIMO LOTE — Q1/D1/D2/Q2/Q3 FEITAS (2026-10-10)

Pedido vigente: implementar o
[AUDIT-2026-10-10-finais-proximo-lote-readonly.md](../audits/AUDIT-2026-10-10-finais-proximo-lote-readonly.md)
§5.  Ordem: **R0 → Q1 → D1 → D2 → Q2 → Q3** (D3/Q4/D4 condicionais).

**FEITAS E PROMOVIDAS:**
- **Q1** (MoE Qwen Q8×F32 T4): ISA provou que o ACO não hoista
  `float(qs[i])`; shaders `_t4_hoist` com `PK=8`/`RROWS=2` bit-exatos,
  microbench 1,288× no corpo, **+7,9% prefill E2E**; kill
  `DS4_QWEN_MOE_Q8_T4_R2=0`.  Handoff `HANDOFF-2026-10-10-qwen-q1-hoist.md`.
- **D1** (F16 batched DS): `vk_matvec_f16_tiled_rr.comp` com tile
  `RR×TR`; seletor contração 3×16 / expansão 3×32; agregado elegível
  23,68→17,13 ms (−27,7%), **+5,2% prefill E2E**, bit-exato; kill
  `DS4_VK_F16_TILED_RT=0`.  Handoff `HANDOFF-2026-10-10-deepseek-d1-f16.md`.
- **D2** (poda compressed no CM DS): união de `comp_hi` por workgroup no
  shader + trim da conversão F32→F16 ao prefixo visível; fixture
  NC512/vis64 CM+conv **11,462 → 3,61 ms (−69%)**, paridade CM 254/0;
  E2E 32,81 vs 32,66 t/s (+0,5%, ruído) e trajetória bit-exata (0,000),
  como a auditoria previu; kill `DS4_VK_ATTN_PREFILL_CM_PRUNE=0`.  Um bug de `subgroupMax` em fluxo
  divergente foi encontrado e corrigido no processo (ON×OFF agora
  bit-exato).  Artefato `docs/audits/artifacts/deepseek-d2-cm-20261010/`.

Binários: Q1 `7f30046fa73c9f08`, D1 `8838d43fe1ff6885`, D2
`e5ef0ba595161065` (L+W; backups `ds4.pre-q1hoist`, `ds4.pre-d1f16`,
`ds4.pre-d2cm`).  **Nada commitado.**

**Q2 CONCLUÍDA E PROMOVIDA (2026-10-10):** fast gate com 2 mensagens/gate
(fragmento 0 = 64 linhas, fragmento 1 = resto; `msg_base = seq*2`, ring em
mensagens, hello negocia `qwen_fast_frags`), auto-cap TP **128**; kill
`DS4_QWEN_RDMA_FAST_FRAG=0` (1 mensagem/cap 64).  A/B 3 runs/braço: M64
18,66 → **M128 20,26 t/s (+8,6%)**, zero regressão no M64, md5 `8287c62a…`
idêntico nos 9 runs; pós-promoção 20,61/20,63 vs 18,75/18,74; trajetória
M128×M128 e M128×M64 bit-exatas (0,000).  Handoff
`HANDOFF-2026-10-10-qwen-q2-frag.md`.

**Q3 CONCLUÍDA E PROMOVIDA (2026-10-10):** o grafo QSA batched aceita M
não múltiplo de 16 (16..128); kill `DS4_QWEN_QSA_TAIL_M=0`.  Cauda M19:
ON×ON/OFF×OFF bit-exatos, ON×OFF 32/32 tokens (drift 0,155), o controle
tudo-token-wise diverge no token 19; throughput neutro e md5 idêntico.
Handoff `HANDOFF-2026-10-10-qwen-q3-qsa-tails.md`.

**D4 (ilha) MEDIDA — candidata positiva (2026-10-10):** o tile Q8 CM
(dequant por K128 em LDS + WMMA) é **bit-idêntico** ao caminho atual
(q8→f16 global + CM) em varredura completa e **1,24–2,2× mais rápido** que
conversão+GEMM em M=64 (1,3–4,9× em M=16/32), vencendo o SIMD; integração
fica como próximo passo.  Artefato
`docs/audits/artifacts/deepseek-d4-q8cm-20261010/`, audit §16.

**CONDICIONAIS — estado final do dia:** **D4** ilha positiva em M≤64,
integração testada e revertida para opt-in (regride 10,3% em M512; tile
bit-exato); **Q4** fechada negativa; **D3** pré-check OK e probe cru
escrito (run pendente).  Audit §§16–17 e blocos no topo deste arquivo.

**PRÓXIMO (condicionais do §5):** D3 (INT8-WMMA Q4_K híbrido em experts
grandes: preservar escala/min por grupo32, protótipo só down, bit-exatidão
contra DP4 a provar, encerrar se economia <10%), Q4 (CM nas projeções
regulares Q8 do Qwen — ilha com pesos/ativações reais, flag por
shape/window) e D4 (CM Q8 do DS com decode por tile K128 em LDS, sem
matriz F16 completa por chamada).  O texto antigo de Q2/Q3 fica como
histórico abaixo.

# HISTÓRICO: escopo de Q2/Q3 levantado (2026-10-10) — escopo levantado e registrado no audit §13.
Q2: o bloqueio é o protocolo do fast gate (`tp_rdma_qwen_fast_gate_exchange`
usa 1 mensagem/gate; fragmentar exige header com frag_index/offset/rows,
2 recvs por gate e contabilidade de seq/sync nos dois ranks) — a infra
`fragments_for_rows` já existe.  Q3: o gate real é
`qwen_vulkan_qsa_batched_enabled` (desvia o grafo QSA inteiro fora do
alinhamento) e há **drift determinístico documentado em M=127** nas
projeções row-reduction; kernels de seletor/atenção já têm guards.
Ambos exigem validação E2E dedicada (≥4 runs/braço, ring_delta 0/0).  Depois D3/Q4/D4 condicionais.
Rodar modelo só via `vk-queue.sh --detach`; X vivo 82GiB/5000MiB e
ctx≤2048.  RAM do líder a 7800 MT/s.  Máquinas drenadas ao final de cada
fila.

# HISTÓRICO: AUDITORIA DO PRÓXIMO LOTE — ENTREGUE (2026-10-10, read-only)

Pedido anterior concluído: auditoria pós-primeiro lote de Qwen Q8_0 + PLE e
DeepSeek0731 Q4_K no cluster, com plano para implementação futura,
**sem implementar código**. Documento:
[AUDIT-2026-10-10-finais-proximo-lote-readonly.md](../audits/AUDIT-2026-10-10-finais-proximo-lote-readonly.md).
Handoff:
[HANDOFF-2026-10-10-finais-proximo-lote-readonly.md](HANDOFF-2026-10-10-finais-proximo-lote-readonly.md).

**Evidência da auditoria:** M17 existente via fila destacada,3/3 DONE, sem
modelos; fixture CM início NC512/só64 visíveis11,462 ms vs NC64
**3,146 ms** (−72,6%, mecanismo, não ganho E2E). Perfis corretos Qwen
pós-front-end: 45 chunks M64/rank; output GDN/QSA inclui espera do peer.
Rotas DS M512:78–80% dos assignments em experts≥16, suporte a CM híbrido.
Artefatos: `docs/audits/artifacts/final-performance-next-20261010/`.
319 hashes fontes/shaders/binários preservados; `ds4=ba35171820dae879`
(depois substituído pela Q1).  Fechamento: ambos drenados.

# HISTÓRICO CONCLUÍDO: COMPLETAR O AUDIT-2026-10-07 — 2026-10-09/10

**Ordem expressa**: executar TODAS as campanhas restantes do
[AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8 **sem parar entre tarefas**; ao terminar cada uma, documentar
(handoff/artefato + §10 do audit + RESUME + AGENT) e **partir direto
para a próxima**; ao final, deixar o **resumo consolidado** no §10 e no
RESUME.  Prompt completo:
[PROMPT-2026-10-09-audit-completo.md](PROMPT-2026-10-09-audit-completo.md).

Fila de tarefas: **T1** #3-etapa2 (QKV/control/conv row-split por heads,
decode+prefill; maior ganho, alvo ~10–13 ms/token), **T2** #3-etapa3 (QSA
12/24 + KV 1/2), **T3** qualificação/promoção do split, **T4** #6 router
F32 token-tile (50–90 ms/M64), **T5** #4 restante (metadata words,
NR4/T4, T8 condicional), **T6** #5 condicional (reader bounded p/ par
homogêneo), **T7** consolidação final.

**Status atual (2026-10-10)**: §10 do audit — #1, #2, #4 (escala +
metadata words), #6 (router F32), **#3 etapa 2 decode** e **T3
(etapas 3: prefill GDN+QSA) PROMOVIDOS a default** (QSA +2,36%, GDN
+1,98%, combo +4,88% prefill; kill switches
`DS4_QWEN_DENSE_QSA_SPLIT=0` e `DS4_QWEN_DENSE_GDN_SPLIT_PREFILL=0`);
**QSA decode M=1 (etapa 4) PROMOVIDO** (+6,6% geração, trajetória
32/32, kill `DS4_QWEN_DENSE_QSA_SPLIT_DECODE=0`); #7 e #5
medidos/fechados; **T7 CONCLUÍDA** (resumo final consolidado no §10.12
do audit); kslice toktile da output QSA e front-end batch do GDN ficam
como próximas otimizações.  Binário `ba35171820dae879` L+W,
**nada commitado**.  Flake de route-digest fechada como RAM do líder
(ver abaixo).

# PRÓXIMA SESSÃO (2026-10-10)

**Estado salvo para retomada** (máquinas drenadas, nada rodando; pode
desligar):
- Flake de route-digest **FECHADA** = RAM do líder; rodar sempre com a
  RAM a **7800 MT/s** (a 8000 volta a corromper 1 bit).  Worker limpo.
- **T3 DONE**: prefill GDN+QSA splits promovidos a default (combo
  +4,88% prefill; kill switches `DS4_QWEN_DENSE_QSA_SPLIT=0` e
  `DS4_QWEN_DENSE_GDN_SPLIT_PREFILL=0`).  Binário final
  `ce3818e96353a3c1` (T3; final vigente `ba35171820dae879`).  Aceitação
  24/24 e pós-promoção 8/8.
- **Próximos**: (1) kslice toktile da output QSA (~25 ms/M64 W,
  gargalo restante do QSA split); (2) front-end batch do GDN row-split
  (layout compacto por rank).  **T7 concluída**: resumo final no §10.12
  do audit; QSA decode M=1 promovido em 2026-10-10 (+6,6%, artefato
  `docs/audits/artifacts/qwen-qsa-decode-20261010/RESULTADO.txt`).
- **Pós-T7**: kslice toktile da output QSA **promovido** (2026-10-10,
  +1,00% prefill, bit-exato; kill
  `DS4_QWEN_EXPERIMENTAL_Q8_KSLICE_TOKTILE=0`; artefato
  `docs/audits/artifacts/qwen-kslice-toktile-20261010/RESULTADO.txt`) e
  **front-end batch do GDN row-split PROMOVIDO** (2026-10-10,
  **+9,3% prefill**, trajetória bit-exata 32/32; kill
  `DS4_QWEN_DENSE_GDN_SPLIT_FRONTEND=0`; artefato
  `docs/audits/artifacts/qwen-gdn-fe-20261010/RESULTADO.txt`).
  Binário vigente `ba35171820dae879` L+W.  Resta: T8 do Q4_K.
- Artefatos: `docs/audits/artifacts/qwen-accept-20261009/ACCEPT.txt`,
  `docs/audits/artifacts/qwen-routeflake-20261009/memtest/RESULTADO.txt`,
  `docs/audits/artifacts/qwen-qsa-decode-20261010/RESULTADO.txt`,
  `docs/audits/artifacts/qwen-kslice-toktile-20261010/RESULTADO.txt`,
  `docs/audits/artifacts/qwen-gdn-fe-20261010/RESULTADO.txt`,
  audit §10.10/§10.12.  **Nada commitado.**

# ROOT CAUSE DA FLAKE DE ROUTE-DIGEST = RAM DO LÍDER (2026-10-09)

A flake COMMON-RISK do fast-RDMA/route-digest **não é software**: o
`memtest_stress.sh` reproduziu corrupção transiente de 1 bit na RAM do
líder (`ai-terminator`, 8700G/EXPO).  Evidência e logs em
`docs/audits/artifacts/qwen-routeflake-20261009/memtest/`
(`RESULTADO.txt`):
- pré-ajuste: 2 erros / 12 GiB × 6 t × 1 h (~128 TiB), bit 30;
- pós-ajuste do usuário (12/10 12:13): **9 erros** na mesma config
  (~129 TiB), bits 29/61/47 — piorou ~4,5×;
- worker 8500G: 0 erros em ~172 TiB (48 GiB ocioso + 12 GiB/1 h);
- sem MCE/EDAC; bits mudam de posição ⇒ sinalização marginal, não
  célula fixa.

Isso explica a assinatura da flake (diferença local minúscula com entrada
bit-exata, IDs de rota idênticos, posição aleatória, digests espelhados,
merge do MoE byte-exato) e inocenta transport/QSA batched/HC mix.  O
orçamento de 46 TiB que "limpou" em 14/09 era insuficiente.  **FECHADO
em 2026-10-09 22:06**: RAM baixada de 8000 para **7800 MT/s** e o gate de
12 GiB × 6 t passou **~326 TiB sem 1 erro** (a 8000 a mesma config dava
1 erro a cada 14–129 TiB).  Worker 8500G limpo em ~172+ TiB.  **Bateria
de aceitação RODADA em 2026-10-09 22:06–23:11** (binário
`69b02a890ab51666` L+W, prompt 979 tok, admissão real): **2 baterias** de
4× base + 4× `DS4_QWEN_DENSE_GDN_SPLIT_PREFILL=1` +
4× `DS4_QWEN_DENSE_QSA_SPLIT=1` intercalados: **24/24 rc=0, 0
header-guard/desync/timeout, ring_delta 0/0 em todos, dmesg sem reset**;
md5 por braço determinístico (base `34ce421f…` = baseline oficial;
gdn e qsa `8287c62a…`).  Evidência em
`docs/audits/artifacts/qwen-accept-20261009/ACCEPT.txt`; a série de
memtest em `docs/audits/artifacts/qwen-routeflake-20261009/memtest/`.
Com o guard ligado e o fast-RDMA default, a flake **não reproduziu**;
transport/QSA batched/HC mix/nobarriers inocentados.  Ver também
`HANDOFF-2026-09-14-single-node-flake-hardware.md` para o precedente.
Follow-up de higiene: `DS4_QWEN_DENSE_QSA_SPLIT` não está na allowlist
do scanner de flags (só warning; a flag atua).


# Qwen #3 etapa 3 — split QSA por heads (prefill) DONE/opt-in (2026-10-09)

Handoff: [HANDOFF-2026-10-09-qwen-qsa-split-etapa3.md](HANDOFF-2026-10-09-qwen-qsa-split-etapa3.md).
Artefato: [qsa.txt](../audits/artifacts/qwen-qsa-split-20261009/qsa.txt).
Partição contígua 12/12 (rank 0 = heads 0–11/KV 0; rank 1 = 12–23/KV 1)
com **KV cache full e replicado** (K/V/indexer inalterados); shaders de
atenção batched ganharam `q_head_offset`/`kv_group`; `attn_q` em
row-window de 6144 linhas, atenção com 12 heads + `kv_group=12`,
f16_round/sigmoid na janela, output em **K-slice Q8_0 compacto**
(k_off 0/3072) + gate ATTN por camada/chunk.

**Oráculo novo `tests/test_qsa_head_window`**: janela vs replicado
**bit-exato (0,000e+00)** nos kernels H4 e scalar; a ilha
`test_qsa_head_ownership` (decode 12Q+1KV local) segue PASS.

**E2E no par**: prefill **14,63 → 15,12 t/s (+3,7%)**, geração neutra;
perfil W: `qsa_proj_attn_q` 200→81 ms/M64 (−60%), QSA total 295→167
(−43%).  **Trajetória**: prompt curto OFF×ON **16/16 drift 0,000**;
longo ON×ON e OFF×OFF 16/16, OFF×ON 1ª divergência no step 1 em
near-tie (m=0,14).  **Opt-in** `DS4_QWEN_DENSE_QSA_SPLIT=1` (flake de
transporte ~50% nos dois braços).  **Decode M=1 fica para a próxima
etapa** (mecanismo já provado pela ilha).  Binário
`42cc1b9e18636036` L+W.  **Nada commitado.**


# Qwen #6 (T4) — router F32 token-tile no bridge TP-EP PROMOVIDO (2026-10-09)

Handoff:
[HANDOFF-2026-10-09-qwen-router-t4-tp.md](HANDOFF-2026-10-09-qwen-router-t4-tp.md).
Artefato: [t4.txt](../audits/artifacts/qwen-router-t4-20261009/t4.txt).
O `qwen_vulkan_moe_batch_tp` passou a projetar o router `ffn_gate_inp`
[2560→512] com `ds4_gpu_matmul_f32_rows4_tensor` (toktile TM=8/16 R=4
para `n_tok>=16`; rows4 abaixo), **bit-exato** vs o rows4 e com a
fronteira host (readback/top-k/remap/digest/gate) intacta.  **Prefill no
par: 14,22 → 14,63 t/s (+2,9%, 2 runs/braço)**; estágio `batch_moe` do
líder −180 ms/chunk M64 (3923 → 3744).  Kill switch
`DS4_QWEN_EXPERIMENTAL_ROUTER_F32_TOKTILE=0`.  A flake do §6 derrubou 3
de 6 runs (caveat registrado).

# DeepSeek #4 restante — metadata words Q4_K PROMOVIDAS (2026-10-09)

Quinta campanha do audit §8.  Handoff:
[HANDOFF-2026-10-09-deepseek-q4k-metadata-words.md](HANDOFF-2026-10-09-deepseek-q4k-metadata-words.md);
artefato [words.txt](../audits/artifacts/deepseek-q4k-words-20261009/words.txt).

A extração `q4ksm` dos 4 shaders Q4_K (pair/down batch T4 + pair/sum6
M1) passou a ler os 12 bytes de `scales[]` como **três u32 alinhados**
(`q4ksm_words`) em vez de 2–3 loads `u8` + shifts.  **Bit-exato**.

**Bench Q4_K 256 tok (21 reps): 62,8 → 55,9 ms (−11,0%)**; **M31 M=1**:
par Q8K 0,946→**0,728 ms (−23%)**, sum6 0,725→**0,441 (−39%)**,
expert 1,672→**1,169 (−30%)**; paridade 122/0 e erros do oráculo
idênticos.  **E2E no par 50/50 (3 runs/braço): prefill 29,25 → 30,97 t/s
(+5,9%)**, geração neutra, `stdout md5` `fcc8bca2…` idêntico nos 6 runs.

**NR4/T4 (medido e descartado)**: NR0 8→4 dá 60,0 ms no bench e
112/80 VGPRs, mas **não é bit-exato no batch** (E2E mudou de atrator,
md5 `e024bae9…` 2/2) e não soma ganho com as words (55,9 ms nos dois).
**T8**: condição de ocupação não atendida (dobraria os acumuladores por
tile).  Binário `8f14011e7f4f419a` (L+W).  **Nada commitado.**


# Qwen #3 etapa 2 — row-split QKV/control/conv: decode PROMOVIDO (+8,8%), prefill opt-in (2026-10-09)

Segunda etapa do [PLAN-2026-10-08-qwen-heads-split.md](PLAN-2026-10-08-qwen-heads-split.md)
(campanha #3 do audit §8).  Handoff:
[HANDOFF-2026-10-09-qwen-gdn-split-etapa2.md](HANDOFF-2026-10-09-qwen-gdn-split-etapa2.md).
Artefato completo:
[stage2.txt](../audits/artifacts/qwen-gdn-split2-20261009/stage2.txt);
runs em `docs/audits/artifacts/qwen-gdn-split2-20261009/`.

**Decode (PROMOVIDO a default)**: cada rank computa só a janela contígua
dos seus 24/48 value heads nas projeções QKV (V; Q/K replicados), z
alpha/beta e no conv (`ds4_gpu_qwen_gdn_conv_window_tensor`), com o
row-window `qwen_vulkan_gdn_project_rows` (matvec por linha bit-idêntico).
A/B no par (gen 32, 2 runs/braço, binário `e4bd0af31ff2f9eb`): **5,665 →
6,175 t/s (+8,8%)**, prefill neutro; `stdout md5` `146a0663…` idêntico
nos 4 runs; ON×ON drift 0,000 e OFF×ON 16/16 tokens top8 8/8 drift 0,174.
Perfil longo: geração 6,79 vs 6,00 t/s (+13,2%).  Kill switch
`DS4_QWEN_DENSE_GDN_SPLIT=0`; aceite pós-promoção 6,08/6,12 vs 5,70/5,65
e 6,15 vs 5,61 no binário final `16adcf4fe0f4a745`.  Gates novos:
conv window 44/0, split window (persistente+col4 vs full) 36/0.

**Prefill (opt-in `DS4_QWEN_DENSE_GDN_SPLIT_PREFILL=1`)**: recorrência
batch com janela (`head_base`/`head_stride`/`qk_head_base` nos shaders
decode/prefill/col4 + RMS) e ssm_out K-slice Q8_0 batched + gate por
camada/chunk; validado por paridade, mas o A/B E2E deu **0/3 OK com o
split vs 2/2 OFF**, todas as falhas na flake COMMON-RISK do fast-RDMA
(digest de rota MoE divergente, audit §6) que o split agrava (36
exchanges/chunk extras).  O front-end batch segue replicado (row-split lá
exige layout compacto por rank).  MTP `direct_banks` falha alto com o
split.

**Binários**: A/B `e4bd0af31ff2f9eb`; promoção decode `2755648da75c6f44`;
final com prefill opt-in `16adcf4fe0f4a745` (L+W).  Backups
`ds4.pre-gdn-split2`=`db491c703bfa409c`, `ds4.pre-gdn2`,
`ds4.pre-gdn2pf`.  **Nada commitado.**

**Próximo**: T2 (#3 etapa 3, QSA 12/24 + 1/2 KV) e depois T3/T4/T5.


# Qwen do audit §8 — #2 T4 expert-major **PROMOVIDO a default** (2026-10-08)

Campanha #2 do [AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8 entregue: o batch/prefill do selected Q8_0×F32 ganhou o bridge
**expert-major T4** (gather + tiles + pair fundido + down tiled +
weighted sum), **default ON** com kill switch `DS4_QWEN_MOE_Q8_T4=0`.
Handoff completo:
[HANDOFF-2026-10-08-qwen-moe-t4.md](HANDOFF-2026-10-08-qwen-moe-t4.md).
Artefatos: `docs/audits/artifacts/qwen-moe-t4-20261008/`.

**Binário `ds4`=`f4ae51b903974bc8` (L+W)**; backup do default anterior
`ds4.pre-q8t4`=`afbf4e6308cf4a9c`.  **Nada commitado.**

**Resultados**: bench M64 32.94 → **20.79 ms (1.585×)**; paridade Qwen
batch-only **15509/0** com **bit-exatidão T4 vs selected (`diff=0`)**;
E2E no par **prefill 11.93–12.15 → 14.33 t/s (~+19–20%)**, geração
inalterada e **stdout md5 `34ce421f…` idêntico ao baseline do audit**
(bit-exato E2E).  Aceite pós-promoção: default 14.33 t/s, kill switch
11.93 t/s.  Variante down row-per-lane (não bit-exata) dava +31% mas
divergia em near-tie (step 1, m=0.15) e foi descartada.

**Caveat**: a flake COMMON-RISK do fast-RDMA Qwen (header guard/timeout)
atingiu ~40–50% dos runs hoje nos dois braços (`ring_delta=0`, sem fault);
varios runs foram repetidos.  Causa segue não resolvida (audit §6).

**Próximo** na fila do audit §8: #3 (GDN/QSA por heads 50/50), #5 (PLE
reader/staging) ou #6 (router F32 token-tile) — escolher com o usuário.
Ver [PROMPT-2026-10-08-qwen.md](PROMPT-2026-10-08-qwen.md).

# Qwen #3 etapa 1 — split GDN ssm_out Q8_0: 4 bugs corrigidos, +1,7% decode, opt-in (2026-10-08)

Evidência: `artifacts/qwen-gdn-split-20261008/stage1.txt`; plano
[PLAN-2026-10-08-qwen-heads-split.md](PLAN-2026-10-08-qwen-heads-split.md).
Implementado o braço **Q8_0×F32** do ssm_out split e corrigidos **quatro
bugs de geometria** do split legado (que só funcionava com `owned <=
qk_heads`): `heads_per_block` min→gcd (16→8, 3 blocos), q/k com o mesmo
ponteiro no frontend→janelas separadas, `z` sem janela por bloco, e
v/decay/beta com offset local em buffers globais→offset global (rank 1
lia os heads errados).  Resultado: **ON×ON determinístico; OFF×ON 16/16
tokens, top8 8/8, drift 0,174**; decode **+1,69%** (5,625→5,72 t/s).  O
+5,7% anterior era do caminho errado.  **Opt-in** (default off): ganho
pequeno + contrato de decode não bit-exato.  Próxima etapa: row-split de
QKV/control/conv por heads (teto ~12% decode).  Binário
`db491c703bfa409c` L+W; default inalterado (split off, T4 ON).

# Qwen #5 (PLE) — medido e fechado; #3 (GDN/QSA por heads) é o próximo (2026-10-08)

**#5 PLE reader**: A/B controlado (default vs `DS4_QWEN_PLE_FADVISE=0` vs
`_GROUP=1`, 2 runs/braço, prompt curto, `READ_PROFILE=2`): geração 5,86 /
5,885 / 5,86 t/s — **≤0,5%, sem ganho E2E**.  O fadvise por linha custa
~9,5–12,5 ms/call, mas removê-lo só desloca o I/O para o pread
(9,1/2,3 ms de wait; total 9,3 líder / 2,6 worker) e o stage está
escondido atrás do worker no líder e atrás do GPU no worker; PLE é 0,08%
do coarse PF.  Artefato:
`artifacts/qwen-ple-20261008/perf-ab.txt`.

**Perfil pós-T4** (re-ranking): leader MoE 3914 ms/M64 (87,5% inclui
espera), GDN 298, QSA 75, HC 169; worker MoE 2651 (59,9%), **GDN 1122
(25,3%), QSA 288 (6,5%)**, HC 335.  Artefato:
`artifacts/qwen-ple-20261008/qwen-post-t4-profile.txt`.

**Próximo: #3 GDN/QSA por heads 50/50** — plano executável em
[PLAN-2026-10-08-qwen-heads-split.md](PLAN-2026-10-08-qwen-heads-split.md)
com a infra existente, as etapas (contrato Q8_0, GDN 36 camadas, QSA 12,
gate ATTENTION por camada) e os riscos (estado/ordenação + flake de
digest ~40%).  Teto medido: ~705 ms/M64 W + ~186 ms/M64 L.  #6 (router
F32 token-tile) fica atrás.

# Qwen #2 — histórico do protótipo (2026-10-08)

O protótipo de mecanismo (2,0× no bench isolado, oráculo Q8_0×F32) está em
[HANDOFF-2026-10-08-qwen-moe-t4-prototype.md](HANDOFF-2026-10-08-qwen-moe-t4-prototype.md);
a campanha foi integrada e promovida — ver a seção acima.

# DeepSeek do audit §8 — #1 e #4 PROMOVIDOS, #7 diagnosticado; Qwen a seguir (2026-10-08)

Campanhas da lista DeepSeek do
[AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md) §8:

- **#1 decode M=1 Q4_K×Q8_K packed/DP4 — PROMOVIDO** (handoff
  [HANDOFF-2026-10-08-deepseek-q4k-m1-q8k.md](HANDOFF-2026-10-08-deepseek-q4k-m1-q8k.md)):
  geração 1.51 → 6.29 t/s (4.17×, +316.6%).
- **#4 batch Q4_K: escala inteira — PROMOVIDO** (handoff
  [HANDOFF-2026-10-08-deepseek-batch-scale.md](HANDOFF-2026-10-08-deepseek-batch-scale.md)):
  bench 256 tok 72.0 → 63.2 ms (−12.2%), **prefill E2E 26.43 → 29.50 t/s
  (+11.6%)**, stdout md5 `fcc8bca2…` igual ao baseline (bit-exato).
- **#7 gates: diagnosticado, sem campanha** (mesmo handoff): residual
  16.09 ms/token L (era 23.7), `GATE_SERIALIZE` não reduz (15.17) e não
  muda o wall — mesmo veredito da Campanha 3.

**Binário atual `ds4`=`afbf4e6308cf4a9c` (líder+worker)**, com o M1 Q8_K
promovido (kill switch `DS4_VK_MOE_Q4K_M1_Q8K=0`) e os 4 shaders Q4_K com
uma multiplicação de escala por 32-group.  Backups no líder/worker:
`ds4.pre-scale4`=`f4e15a68a04d4ec4` (M1 default), `ds4.pre-m1q8k`
=`f2198e9540fe39c5` (F32 original) e `ds4.scale-before/after` (A/B).
Nada commitado.

**Perfil novo do decode** (TS, 15 avaliações): L 69.6 / W 134.2 ms/token;
no worker o dense Q8 (matvec+kslice+groups = 61 ms) domina; MoE M1 = 24.6
L / 32.9 W.  Tabela em `artifacts/deepseek-batch-gate-20261008/perf-scale4.txt`.

**Próximo**: Qwen, na ordem do audit §8 — #2 (Q8 batch expert-major T4 no
selected Q8_0×F32; protótipo de mecanismo primeiro), depois #3 (GDN/QSA por
heads).  Ver [PROMPT-2026-10-08-qwen.md](PROMPT-2026-10-08-qwen.md).
**Estado**: nada rodando; líder e worker drenados; Xorg vivo.  WIP
anterior do repositório permanece (não limpar).

# DeepSeek Q4_K decode M=1 — Q4_K×Q8_K packed/DP4 **PROMOVIDO a default** (2026-10-08)

Campanha 1 do [AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8. Handoff completo:
[HANDOFF-2026-10-08-deepseek-q4k-m1-q8k.md](HANDOFF-2026-10-08-deepseek-q4k-m1-q8k.md).
Binário promovido `ds4`=`f4e15a68a04d4ec4` (líder+worker; kill switch
`DS4_VK_MOE_Q4K_M1_Q8K=0`).  Backups: `ds4.pre-m1q8k`=`f2198e9540fe39c5`
(F32 default anterior) e `ds4.optin-m1q8k`=`a1b9f3b531545a05` (opt-in da
qualificação, só no worker).  **Nada commitado.**

**Resultado E2E ABBA no par 50/50** (6 runs, `queue-perf.queue`,
prompt `chat-long-1016.txt`, gen 16, ctx 2048, admissão real): geração
**1.51 → 6.29 t/s (4.17×, +316.6%)**, wall por avaliação 706.4 → 169.6 ms,
prefill neutro (26.38 → 26.22 t/s), 6/6 `verdict=OK`, zero ring resets,
M1 ativo 1/1 nos dois ranks.  Aceite pós-promoção (`queue-def.queue`,
2/2 OK): sem env 26.41/6.27 t/s com M1; com `=0` 26.43/1.50 t/s sem M1.
Paridade pós-promoção: **62/0 líder e worker** (M1) e **37/0** com `=0`
(F32).  Trajetória (3 runs/braço, logprobs): ON determinístico 3/3;
**ON×OFF 16/16 tokens, top8 8/8, drift 0.254-0.349** (limite 1.5).
M31: par FP32 2.94 → 0.75 ms (3.93×), sum6 1.61 → 0.47 ms (3.41×),
expert 4.55 → 1.22 ms (3.72×) no estado rápido.  Artefatos:
`docs/audits/artifacts/deepseek-q4k-m1-q8k-20261007/`
(`perf-abba.txt`, `traj-compare.txt`, `m31-output.txt`, filas/estados).

**Estado**: nada rodando; líder e worker drenados; Xorg vivo.  WIP
anterior do repositório permanece (não limpar).  Campanha seguinte: Qwen
#2 — ver [PROMPT-2026-10-08-qwen.md](PROMPT-2026-10-08-qwen.md).

# Auditoria de performance dos finais — CONCLUÍDA (2026-10-07)

Read-only DeepSeek0731 Q4_K e Qwen3.8 Flash Next Q8_0 + PLE, split50/50.
Relatório: [AUDIT-2026-10-07-finais-performance-readonly.md](../audits/AUDIT-2026-10-07-finais-performance-readonly.md).
Handoff: [HANDOFF-2026-10-07-finais-performance-readonly.md](HANDOFF-2026-10-07-finais-performance-readonly.md).
Prompt vigente: [PROMPT-2026-10-07-finais-performance-readonly.md](PROMPT-2026-10-07-finais-performance-readonly.md).

Artefatos `docs/audits/artifacts/final-performance-20261007/`:
principal state-profile19 OK/4 FAIL + complemento state-decode2/2 OK;
**25 labels,21 OK/4 FAIL**, terminou23:23:31. Nenhum run/fila nova pendente.
Líder8700G/DDR5-8000 é referência; worker8500G/7200 TEMP-HW-IMBALANCE;
nenhuma proposta específica para o worker nem split assimétrico.
Sem implementação/build/commit; binário final f2198e9540fe39c5 igual L+W,
hashes de fontes monitoradas iguais antes/depois; ambos drenados.

Resultados: DS Q4M1 pair+down99,4ms/token L/19,1GB/s é principal alvo;
Qwen batch selected precisa reuso, M1 já~94GB/s; GDN/QSA replicados~30,4ms
L/token. Q4batch jáNR8/T4/DP4/word-load/rowlists: não refazer esses wins.
Alvo adicional concreto: fatorar escala inteira após8DP4/grupo, até448/224
mul_lo estáticos a menos (ISA516/260), semoverflow int32.
Complemento Qwen decode: gates GPU14 avaliações completas;PLE reader15;
fadvise97,27% do reader L (8,991ms), stage9,260ms/token. Contexto39 tokens
separado do longo. Percentuais E2E no relatório são sensibilidade, não wins.

Risco: três digest Qwen (inclui baseline default) + timeout do diagnóstico
merge síncrono; todos ring_delta0L/W. Não atribuir digest ao8500G/DDR7200
sem prova. TS Qwen async perde kernels: usar coarse completo; chunk parcial
excluído. CLI gen16 faz15 avaliaçõesdecode: wall=(16/15)*1000/TPS.
Não implementar campanhas nesta etapa nem retomar filas antigas PENDING.

# RESUME — ponto de retomada (atualizar a cada etapa)

## ✅ Audit completo — etapas 4/5, C11 DeepSeek/Qwen e caveat do fast gate no binário final `f2198e9540fe39c5` — 2026-10-07 21:45

Handoff da sessão: [HANDOFF-2026-10-07-etapa4-corpus-chat.md](
HANDOFF-2026-10-07-etapa4-corpus-chat.md).  **Prompt de retomada:**
[PROMPT-2026-10-07-audit-continuacao.md](
PROMPT-2026-10-07-audit-continuacao.md).  Binário E2E **`ds4`=
`d12e732bf485380c`** (inalterado; os hooks novos de teste ficam sob
`#ifdef DS4_TEST_HOOKS`).  **Nada commitado.**

**Feito**: harness de chat no `scripts/tp-final-run.sh` (`RAW=0`,
`THINK_ARGS`, `SYSTEM`, `TEMP/SEED`, `TOPK/TOPP/MINP`,
`DUMP_LOGPROBS=1` → `logprobs.json`, `PERPLEXITY_FILE`, status de
parada/logprobs; `RAW=1` preservado).  Gate PLE Q8 novo
`make test-qwen-ple-q8` (**33/0**: decode 160 dim row Q8_0 bit-exato em
bases 0/1/2/6 mod 4, escalas FP16 extremas, dtype, geometria 170 B/linha
e última linha da tabela >4 GiB).  Corpus chat 50/50 (Xorg, admissão
real): DeepSeek Q4_K e Qwen Q8_0, capital greedy ×2 determinístico
(md5 `86711773…` L+W, EOG), código com EOG interior (77 tok), não-greedy
(temp 0,7/seed 42) e longos de 1016 tok com dump de logprobs.

**ACHADO DE CHUNK CARACTERIZADO (2026-10-07, DDR5 6000 MT/s)**: o
probe `state-chunk-probe` fechou **4/4 OK** com o worker estável.  Mesmo
braço é determinístico (p512→EOG logit 16,19; p640→`I` 23,48) e
robusto à troca de RAM; chunk 256 dá um **terceiro** atrator
(` lu` 13,22), então não é "a" fronteira: é sensibilidade caótica do
frontier aos kernels selecionados pelo tamanho do chunk, amplificada
pelas camadas.  No prompt que gera (`q512` vs `q640`) a trajetória
converge 8/8 tokens (top8 8/8; drift de logit 2,0).  Achados colaterais
no handoff §4.2: chunk **ímpar** (513/341) falha no layer 0 no par
(row gate da atenção; precisa chunk par) e o kill switch F32 do MoE
com n_tok=640 dá `VK_ERROR_DEVICE_LOST` (sem reboot do worker).

**Ferramenta**: `scripts/tp-chunk-probe.sh` roda a matriz (p512×2,
p640×2, q512, q640) via `vk-queue.sh` e avalia sozinho os logprobs
(same-arm determinístico + q cross-chunk), gerando `report.txt` com
veredito.  Junto veio `DS4_RUN_TIMEOUT` no `tp-final-run.sh` (default
3600 preservado; a bateria exporta 300) para não deixar o líder
pendurado 1 h quando o worker cai.

**Etapa 4 fechada (2026-10-07 18:23)**: fila `state-stage4-close` **5/5
OK** — PLE verify Qwen `mismatches=0` (L+W) e teacher forcing nos dois
modelos com 2 chunkings (DeepSeek ppl 2,4507/2,4472; Qwen ppl
9,4991/9,5397; o Δ é ruído run-a-run: o TF só chunka o prefixo de 32
tok).  Etapa 5 rodando (`state-stage5-bench`: chat longo/curto + raw
longo, 2 reps por modelo).

**Incidente 2026-10-07 (worker 8500G)**: dois crashes com reset reason
de hardware, não reboot de software.  `journalctl -b -8/-0 -k` (boots
seguintes aos crashes) reportam `x86/amd: Previous system reset reason
[0x00800800]: internal CPU shutdown event occurred` — boot -9 terminou
abrupto em 12:33:49 (durante o 1º `p512r`) e boot -1 em 15:36:18
(durante a 2ª tentativa, ~1 min após o run começar no layer 9); a 3ª
tentativa (15:45:56) caiu em 15:46:52 com o líder já no 1º chunk e o
boot seguinte reportou **CF9** (`0x00080800`) — compatível com reset
externo/power-cycle do usuário (`kernel.panic=0`, sem auto-reboot;
pstore vazio), não com o shutdown interno.  Todos
os demais reboots do dia (13:38, 13:51, 14:15, 14:24, 15:31, …) foram
`0x00080800` (CF9, reboot limpo do usuário enquanto ajustava a
máquina).  Sem MCE/EDAC/panic/pstore; o journal simplesmente para.  Os
USB no fim do log são do **KVM** (esclarecimento do usuário), não do
crash.  Worker ocioso está normal (Tctl ~32 °C, DDR5 8000 MT/s, TTM 88
GiB), mas o primeiro TP sob carga o derruba em minutos — instabilidade
de hardware sob o padrão `ds4`, classe do
[AUDIT-2026-08-26](../audits/AUDIT-2026-08-26-worker-reset-mem-instability.md).
**Com a DDR5 a 6000 MT/s (mudança do usuário, boot 15:49) o worker
parou de resetar**: a fila original fechou 4/4 OK (125–134 s cada, zero
ring resets) e a fila de discriminadores rodou em cima; o único
incidente posterior foi um `VK_ERROR_DEVICE_LOST` local, sem reboot,
forçando o kill switch F32 do MoE com n_tok=640 (handoff §4.2).
De volta aos 8000 MT/s com timings novos (boots 16:25/17:39/17:45) o
worker **voltou a cair**: 16:36:34 e 17:38:37 (bateria `cp8k`) e
**17:44:38** (bateria `cp8k2`, ~37 s de run), todas com `0x00800800
internal CPU shutdown`; o `cp8k-p512a` ainda deixou o líder 61 min
pendurado com 80 GiB de GTT (timeout 3600 s do harness) — daí o
`DS4_RUN_TIMEOUT`.
**A 7200 MT/s (boot 17:49) a bateria `cp7k2` passou 6/6, VERDICT OK** —
zero resets, worker de pé a bateria toda; same-arm p512 1/1, p640
**8/8** e q512×q640 **8/8** idênticos.  O worker provisório fica
utilizável a 7200; 8000 segue proibido para TP.

**Falta**: nada obrigatório do audit — etapas 4/5, C11 e o caveat do
fast gate fechados; as pendências opcionais também foram feitas:
**dump por camada 512 vs 256** (divergência já no layer 0 via
`hc_attn_pre` 25,8 — sem camada isolada) e **q32** (trajetória 32/32
idêntica, drift 0,505), com o bench revalidado no binário final (Qwen
chat longo 11,92/5,56; raw 12,08/5,63; DeepSeek 26,10/1,39).  Resta
apenas a **decisão de commits** (o usuário não pediu) e as extensões
condicionais (DSpark/MTP).  O worker provisório 8500G roda a 7200; 8000
derruba sob carga.

## ✅ Fix do MoE Q4_K×Q8_K agrupado (DeepSeek final) + promoção — 2026-10-06

Handoff completo: [HANDOFF-2026-10-06-q4k-grouped-fix.md](
HANDOFF-2026-10-06-q4k-grouped-fix.md).  Executa o
[PROMPT-2026-10-06-q4k-grouped-fix.md](PROMPT-2026-10-06-q4k-grouped-fix.md)
(§9/D02 do audit dos modelos finais).

**Binário final `ds4`=`d12e732bf485380c`** (líder + worker sincronizados;
backup `ds4.pre-q4kgrp` no worker).  Fontes:
`vk_moe_pair_swiglu_q4k_q8k_t4.comp`=`c8a779a8c054ac8c`,
`vk_moe_down_tile_q4k_q8k.comp`=`2d9abcb936ed5c97`,
`ds4_vulkan.c`=`1f73ab4af059ad54`, `test_vulkan_parity`=`7610d7ec41dd376d`.
**Nada commitado.**

**Causa raiz (a suspeita de miscompile do RADV era falsa)**: os
acumuladores inteiros do tile eram **escalares únicos** (`isg`/`isu` no
pair, `isum` no down) somados sobre todos os `TILE_M` tokens e
reutilizados para cada token no writeback — todo token do tile recebia a
soma dos 4 (com `m=1` o resultado é certo, por isso NT=1 enganava).
Probe de leitura crua + dump NIR/ACO provaram que os loads (peso
`+16/+20/+24/+28`, `d/dmin/scales`, `xd`, `bsums`) sempre estiveram
corretos.  Fix: `isg[TILE_M]`/`isu[TILE_M]`/`isum[TILE_M]` por token,
como nos shaders IQ2/Q2_K de referência.

**Gates**: agrupado **43/0 em NT=2/4/8/16** (NT=1 cai no F32 por
contrato); F32 37/0; `MOE_ONLY` 126/0; Q8_K 31/0; Qwen Q4_K×Q8_K 10/0.
Bench de 256 tokens: **71,8 ms agrupado vs 1094,7 ms F32 (15,3×)**.

**E2E no par 50/50 (worker 8500G, Xorg ativo, admissão real, chunk 512)**:
smoke 7,41/8,12 t/s e **prompt de 1016 tok a 28,85/28,89 t/s** (o F32
estourava o watchdog de 60 s e não completava o longo), `verdict=OK`,
exits 0, zero ring resets, `grouped Q8_K path active` nos dois ranks,
stdout md5 idêntico 2/2 (smoke `cd343197…` igual ao F32; longo
`dfb003cd…`), GTT pico 80,4 GiB/MemAvail mín 7,7 GiB.  **Promovido a
default** com kill switch `DS4_VK_MOE_Q4K_GROUPED=0` (F32 fallback) e
re-confirmado sem env (`ds4k-default-smoke/long`).  Filas/estados:
`queue-ds4k-grouped-fix`/`state-ds4k-grp` e `queue-ds4k-default`/
`state-ds4k-default` em `docs/audits/artifacts/final-models-tp-ep-20261006/`.

**Aberto**: NT=1 segue no F32 (por design); desempenho no 8700G/780M
quando o worker voltar; GPUVM pré-existente da suíte full (gates isolados
passam); DSpark/MTP e corpus formais inalterados.

## ✅ Implementação e smokes dos modelos finais Q4_K/Q8_0 no par 50/50 — 2026-10-06

Documento completo: [HANDOFF-2026-10-06-modelos-finais-implementacao.md](
HANDOFF-2026-10-06-modelos-finais-implementacao.md).  Implementa o
[AUDIT-2026-10-06-modelos-finais-tp-ep.md](../audits/AUDIT-2026-10-06-modelos-finais-tp-ep.md)
com **testes E2E reais** no par, split fixo 50/50, Xorg ativo e admissão
real (sem `DS4_VK_SKIP_MEM_GATE`).

**Binário `ds4`=`84f025408a692069`** (líder e worker sincronizados);
`ds4.c`=`28cd060fc8bf01f2`, `ds4_vulkan.c`=`02d531bd92782dd3`,
`ds4_gpu.h`=`dfb7d86cf6bd8683`, `test_vulkan_parity`=`348e2ac02d608ce9`,
`vk_moe_sum6_q4k.comp`=`0fdbdcfc8dcfec13`,
`vk_moe_pair_swiglu_q4k_q8k_t4.comp`=`885a9921316fb72a`,
`vk_moe_down_tile_q4k_q8k.comp`=`30dd4234191c536b`,
`vk_matvec_q8_0_f32_selected.comp`=`756ab80f30b65818`,
`scripts/tp-final-run.sh`=`d49888b705f8cc18`.  **Nada commitado.**

**Implementado**: DeepSeek MoE Q4_K gate/up/down no Vulkan (pair+sum6 com
ownership EP; `glm_graph_layer_uses_generic_routed_moe` roteia Q4_K; contador
`moe_q4k` real); Qwen: prewarm `ssm_out` por dtype, experts Q8_0 selected
(decode+prefill EP) com shader/wrapper novos Q8_0×F32, PLE Q8_0 em todos os
leitores (170 B/linha) com staging host, token embedding Q8_0, HC inject Q8_0
e Q8_0 como dtype de produção no bridge denso; recusa antecipada de dtype
(C03); admissão com piso medido de 5 GiB no desktop com chunk físico
limitado (C02).

**Smokes OK (veredito, exits 0, zero ring resets, kernels reais nos dois
ranks)**: DeepSeek Q4_K ctx 512/2048 (arena 80,76 GiB/rank, planejado
81,42 GiB, GTT pico 80,4 GiB, MemAvail mín 6,6 GiB, `moe_q4k` L+W) e
Qwen Q8_0 ctx 512/2048 (arena 64,54 GiB/rank, GTT pico 68,2 GiB,
`Q8_0 selected` L+W), ambos **sem SKIP_MEM_GATE**.  Determinismo: stdout e
logits finais bit-idênticos 2/2 por modelo.  Gates isolados: MoE DeepSeek
131/0 (126/0 antes do bench), Qwen selected batch 15501/0, Q8_0 selected
23/0, Q4_K-only 37/0 no worker, Q8_K-only 31/0 no worker.  Prompt longo
(~800 tok): Qwen OK (12,86 t/s) e controle IQ2 OK (22,42 t/s).

**Limitação conhecida** (RESOLVIDA na seção do topo, 2026-10-06): o
prefill DeepSeek Q4_K usava o par/sum6 simples F32 (validado) a ~4,3
ms/token/camada no 780M; no worker 8500G isso estourava o watchdog
`gfx_0.0.0` (60 s) em chunks ≥ 256 e o prompt longo de 1016 tokens não
completava.  O caminho agrupado Q4_K×Q8_K (audit §9/D02) estava opt-in com
paridade NT≥2 quebrada por um **acumulador escalar compartilhado entre os
tokens do tile** (não era leitura errada no RADV; ver seção do topo e
[HANDOFF-2026-10-06-q4k-grouped-fix.md](
HANDOFF-2026-10-06-q4k-grouped-fix.md)).  Os congelamentos do worker nesta
sessão (2×, power cycle manual) foram sob carga sustentada de GPU, não do
código F32 validado.

**Aberto**: desempenho Q4_K no 8700G/780M quando o worker voltar,
DSpark/MTP condicionais, corpus/benchmark formais, e o GPUVM fault
pré-existente da suíte full (gates isolados passam).  Worker 8500G
temporário: smokes qualificam suporte, não desempenho.

## ✅ Auditoria dos modelos finais e novas diretrizes TP-EP — 2026-10-06

Pedido do usuário concluído em
[AUDIT-2026-10-06-modelos-finais-tp-ep.md](../audits/AUDIT-2026-10-06-modelos-finais-tp-ep.md):
inventários dos GGUFs reais, comparação de tipos/shapes/tokenizer com os
modelos anteriores, orçamento por rank, bloqueios no código e lista
explícita de implementação/qualificação. Evidências e scripts header-only
em `docs/audits/artifacts/final-models-tp-ep-20261006/`.

**Diretrizes vigentes confirmadas pelo usuário nesta sessão:** cluster
obrigatório para os modelos finais, **split 50/50 para tudo daqui em diante**,
**Qwen com PLE ativo por padrão**, **testes com Xorg ativo** e servidor final
headless. Retirada a recomendação de headless para testes DeepSeek.
As recomendações assimétricas das campanhas antigas abaixo são históricas;
não usar 65/35 ou 70/30 como referência dos modelos finais. Preservar os
guards desktop 82 GiB/5000 MiB e ctx ≤2048, fila destacada e drenagem
dos dois nós. O envelope headless é do servidor final, não solução de fit
para os testes.

**Conclusões estáticas:** DeepSeek final 153,32690 GiB de arquivo, routed
Q4_K gate/up/down; dispatcher Vulkan atual só aceita IQ2_XXS/Q2_K.
Pesos em 50/50: **80,759 GiB/rank**, sem runtime. É obrigatório fechar fit
desktop e rever admissão/placement; margem mínima atual de 8 GiB já impede
admissão no snapshot, antes dos buffers. Qwen final 175,29822 GiB, seis
partes; routed Q8_0 ainda ausente nos executores EP one/batch, prewarm
`ssm_out` exige Q6_K e caminhos PLE produtivos exigem IQ4_NL. Pesos locais
sem preload integral PLE: **64,544 GiB/rank**; tabela PLE Q8_0 **50,664 GiB**.
Manter PLE ativo via leitura das linhas selecionadas, staging/cache
limitado; `PLE_RESIDENT=0` evita preload integral e **não desliga PLE**.
DSpark/MTP continuam condicionais, com orçamento próprio.

**Não implementado nem qualificado E2E nesta etapa:** nenhuma inferência,
build, fila GPU ou cópia ao worker. Só headers e análise estática; hashes
do código/binário permanecem iguais. Não alterado código de produção,
não houve commit e não retomada a bateria DSpark arquivada. Próxima etapa:
executar o trabalho do documento, começando por cobertura dtype e plano
de memória desktop 50/50, sem carregar os modelos antes da admissão segura.

## ✅ Infra: link direto 25GbE restaurado (troca de slot da Mellanox) — 2026-10-06

Cluster remontado: no líder a Mellanox saiu do slot PCI `01` para o `0b`
(netdev `enp11s0f0np0`, RDMA `rocep11s0f0`).  O worker ficou um tempo com
um **8500G** temporário (o 8700G antigo foi para a garantia) e em
**2026-10-22** recebeu o **8700G novo**, com o mesmo perfil de BIOS do
líder: 2×48 GB Kingston `KF564C32-48` a **7800 MT/s**, TTM 88 GiB, NIC em
x8.  O perfil NetworkManager do líder (`Mellanox-Port1`, `10.10.10.1/24`)
tinha ficado preso ao nome antigo `enp1s0f0np0` e o DAC estava mal
encaixado; o worker seguiu intacto (`enp1s0f0np0`, `Mellanox-RDMA`,
`10.10.10.2/24`, `rocep1s0f0`).

**Estado agora**: DAC reencaixado → link 25 Gb/s `Link detected: yes`;
perfil do líder religado ao MAC e `10.10.10.1/24` no ar; ping 0,5 ms nos
dois sentidos e SSH root líder<->worker OK.

**Tool**: `scripts/cluster-net-fix.sh` (idempotente; `--dry-run`,
`--role leader|worker`, `--reboot`).  Em cada nó ele grava
`/etc/systemd/network/10-mlx0.link` casando o MAC da porta f0 e fixando o
nome `enp1s0f0np0` (o nome do RDMA deriva dele), garante o perfil com IP
fixo e desliga autoconnect de perfis DHCP concorrentes dessa porta.  Já
rodado **no worker** (só gravou o `.link`) e **no líder** (pelo usuário):
`rocep1s0f0` ACTIVE, ping 0,5 ms.

**TTM do worker equalizado (agora 96 GB, igual ao líder)**:
`/etc/default/limine` passou de `amdttm/ttm.pages_limit=11010048` (42 GiB)
para `amdttm.pages_limit=23068672 ttm.pages_limit=23068672
ttm.page_pool_size=23068672` (88 GiB; backup `/etc/default/limine.bak-*`),
`limine-update` OK, reboot; `mem_info_gtt_total=94489280512` (88 GiB),
rede/RDMA/ping OK no boot com o `.link`.

**Estabilidade da RAM do worker (8500G + 2×48 GB Kingston 8000 MT/s)**:
`memtest_stress.sh` restaurado da lixeira para `~/ds4/` (fonte
`memtest_stress.c`; hashes `cfb12ce4785452a8`/`7357f25159306f71`),
executado no worker (`-g 76 -t 12 -s 1800 -k`, log
`/root/memtest-stress-20261006-122239.log`): **0 erros em 590 passadas
por thread (~1 PiB de tráfego)** — contraste com a falha de 14/09 (1 bit
em 1–3 min).

**Memtest do 8700G novo (2026-10-22)**: mesmo `memtest_stress.sh`,
`-g 76 -t 16 -s 1800 -k` (16 threads), 2×48 GB a **7800 MT/s** (perfil do
líder): **0 erros em 590 passadas/thread (~1,4 PiB)**; worker sem reboot,
`journalctl` sem MCE/EDAC de erro (só a linha de boot "MCE decoding
enabled") e GTT 88 GiB ocioso de volta.  Log
`/root/memtest-stress-20261022-114248.log`.  A condição para desarquivar
a bateria de código (8700G de volta) foi satisfeita; a decisão de retomar
(e se re-rodar os 9 primeiros, que rodaram a 8000 MT/s no 8700G antigo)
fica pendente.

**Smoke TP de split (2026-10-06, mesma carga: base Pong ctx 2048 gen 64,
3 runs cada; `state-smoke-5050`, `state-smoke-6535` e
`state-smoke-7030`)**: 3/3 `verdict=OK` nos três,
`leader_exit=worker_exit=0`, zero ring resets/faults e worker sem reboot
(`journalctl --list-boots` estável); **stdout md5 idêntico em todos**
(`36b6ecb99aaa320e85143e71a07910d7`), inclusive entre splits.
Fit/desempenho (modelo 80,76 GiB; guard 82 GiB com Xorg; TTM 88 GiB nos
dois):

| split | arena rank0/rank1 | GTT pico líder | mem_avail_min | prefill | geração |
|---|---|---|---|---|---|
| 50/50 | 44,48 / 44,48 GiB | 45 GiB | 43,5 GiB | 18,8 t/s | 6,06 t/s |
| 65/35 | 55,25 / 33,71 GiB | 56 GiB | 32,4 GiB | 22,9 t/s | 7,07 t/s |
| 70/30 | 58,93 / 30,02 GiB | 59 GiB | 28,7 GiB | 24,6 t/s | 7,37 t/s |

Ganhos: 50→65 +21,6% prefill / +16,7% geração; 65→70 +7,3% / +4,2%
(knee perto de 70/30).  O 740M do 8500G (4 CU) é o gargalo; com o
8700G/780M no 65/35 era ~50/13 t/s.  75/25 renderia pouco mais e come
margem de GTT (no ctx 3072 da bateria o KV cresce); 70/30 é o split
recomendado para a volta.  **A bateria de código em si está ARQUIVADA
até o 8700G voltar** (ver §📦 abaixo) — estes smokes ficam como
referência de infra.  Nenhum modelo além dos smokes; nada commitado.

**Bench RDMA pós-mudança de slot (2026-10-06, sem modelo)**: mesma
bancada de 14/08 no fio direto — `ib_write_bw -R` @16 KB q=8:
**24,47 Gb/s** (antes **24,48**); `ib_write_bw -x 4` (GID IPv4/RoCEv1,
o do ds4) 24,41; **bidirecional 48,68 Gb/s** (line rate nos dois
sentidos, sem teto do PCIe x4 — ~80% do x4 Gen3 a line rate);
`ib_send_bw -R` 24,48.  Latência `ib_write_lat`: 2 B **1,49 µs**
(min 1,46) e 7 KB **8,3 µs**; `ib_send_lat` 1,47/8,1 µs.
`sc_rdma_ping` (tool antigo, eco CPU no worker) p50 27 µs / min 21 µs
vs 21/12 de 14/08, com ~10 stalls de RNR do próprio tool (contadores do
port zerados; perftest sem stall) — o delta é CPU/tool, não fio.
Conclusão: o slot `0b` (x4 no chipset) **não degradou banda nem
latência** do link.  UFW do worker: liberados 9400/18515 do líder para
os testes (scoped).

## 📦 Bateria de geração de código DSpark — ARQUIVADA até o 8700G voltar (RMA) — 2026-10-06

**Arquivada em 2026-10-06** (decisão do usuário): o worker está com o
**8500G** temporário; os smokes de split deram ~7,4 t/s de geração no
70/30 contra 12,96 t/s do `code-ini-parser-base-r1` com o 8700G — os 9
runs já feitos ficariam incomparáveis e os 54 restantes levariam horas a
mais.  **Não retomar com o 8500G.**  Estado congelado e roteiro de
retomada em [ARCHIVE-2026-10-06-pausada-ate-8700G.md](
../audits/artifacts/dspark-code-battery-20260930/ARCHIVE-2026-10-06-pausada-ate-8700G.md).

**Causa da pausa**: queda do `mlx5_core` (NIC ConnectX `enp1s0f0np0`) do
worker às ~11:35 — RX timeouts, NETDEV WATCHDOG/TX timeout e
`Failed to start OpenSSH Daemon`; OS/desktop seguiram vivos (worker não
travou).  Reboot manual; worker de volta às 11:54 com hash
`767ccbafbbccabec` e GTT limpa.  Fault:
[FAULT-2026-09-30-worker-drop-bateria-codigo.md](
../audits/artifacts/dspark-code-battery-20260930/FAULT-2026-09-30-worker-drop-bateria-codigo.md)
(evidência `mlx5_core` + recomendação de firmware/cabo da NIC).
A run interrompida era o braço **base** (sem DSpark).

**Estado**: **9/36 `.done`** (Pong e csvtool r1 nos 4 braços +
`code-ini-parser-base-r1`); próximo na ordem da fila:
`code-ini-parser-safe-c0-r1`.  Sem nenhum `.fail`.  Fase 2
(`safe-def`, `direct-def`, `direct-def-guard`, confiança default 0.7) em
`queue-code-phase2.queue` (27 runs, nenhum iniciado).  Retomada só com o
8700G de volta.

**Worker 10.10.10.2 caiu da rede às ~11:34** durante
`code-ini-parser-base-r1` (braço **base**, sem DSpark) — `ping` 100% de
perda, ARP INCOMPLETE, `ssh` sem rota; **precisa de power cycle manual**
(mesma assinatura do fault de 2026-09-29).  Líder saudável (preso no gate
TP, zero ring resets, GTT pico 58 GiB/mem_min 30 GiB); fila parada e líder
encerrado; nada pendurado.  Fault:
[FAULT-2026-09-30-worker-drop-bateria-codigo.md](
../audits/artifacts/dspark-code-battery-20260930/FAULT-2026-09-30-worker-drop-bateria-codigo.md).

**Bateria**: recomendação §5 do review — modo **chat** (sem `--raw`),
template oficial DeepSeek-V4, `--nothink` explícito, greedy
(`--temp 0 --seed 42`), TP 65/35, **ctx 3072 / -n 2560** (calibrado: em
ctx 2048 o Pong e o parser C não fechavam; pico 58 GiB, limite 82);
3 tarefas (`pong-chat-lean`, `csvtool`, `ini-parser`) × 4 braços × 3 reps.
Artefatos/ferramentas: `docs/audits/artifacts/dspark-code-battery-20260930/`
(`dspark-code-run.sh`, `aggregate_code.py`, `check_code.py`, `diff_traj.py`).
Calibração base com EOS e sintaxe OK: Pong 1833 tok (JS), csvtool 1334
(Python), ini-parser 2143 (C).

**Parcial (9/36 da fase 1, todos `verdict=OK`, zero resets)**: base Pong
13,11 / csvtool 13,20 t/s (`code-ini-parser-base-r1` 12,96 t/s);
**safe-c0** 12,91 / 13,03 (saída byte-idêntica
à base); **direct-c0 sem guard** 9,25 / 10,15 (verify 189/93 ms por
chamada, aceitação 42,7%/56,0%, net_saved −47,9/−23,1 s — perde);
**direct-c0-guard** 12,99 / 12,90 (auto-bypass após ~1 janela, saída
divergente).  Saídas completas com EOS e sintaxe OK (JS/Python).  Ainda
**sem ganho do DSpark** em código; aceitação real é alta na taxa
(75,7% no guard do Pong) mas o verify não se paga.  Detalhes e
ferramentas: `docs/audits/artifacts/dspark-code-battery-20260930/`
(`aggregate_code.py`, `check_code.py`, `diff_traj.py`).

## ✅ Revisão do handoff 4A/4B/4C e recomendação de teste de código — 2026-09-30

Documento: **[REVIEW-2026-09-30-dspark-campanha-4a-4b.md](
../audits/REVIEW-2026-09-30-dspark-campanha-4a-4b.md)**.
Evidências: `docs/audits/artifacts/dspark-review-4ab-20260930/review-evidence.json`.
Binário local `767ccbafbbccabec` conferido, intacto.

**Ganhos U01 e rejeição do protótipo M30 sustentados**, mas 4B ainda
não demonstra causa exclusiva de redução: a fronteira hc_attn_post inclui
projeções/HC e faltam Q/KV finais, atenção e output intermediários.
Pos=10 verificou **5 linhas**, comparou **2 aceitas**, não verify B=2.
TOPS GPU==CPU valida argmax dos mesmos logits batch, não forward.

**Correções restantes:** parse_ts conta dispatches por fase com totais
globais do kernel; líder correto verify/replay/seed/propose/unspecified =
18027/35671/13593/1268/2463. Tempos corretos. Worker faz replay, mas
fica sem tag. Perfil 4A e direct 11,20/11,35 usam `0d138fd5c1b85689`,
omitido na linhagem; net_saved=-150 ms é antigo (smoke final **−713 ms**).
Scheduler ainda reseta nível por lucro parcial antes de fechar janela;
defaults econômicos direct seguem desligados; cold-skip logit/sigmoid
continua pendente. −3,8% em 1024 tok não foi revalidado no scheduler final.

**Próximo teste recomendado:** geração de código 512–1024 tok com
template chat correto e modo explícito, base/safe/direct sem e com guard,
três tarefas/repetições. Pong já pede código, mas o harness fixa --raw;
as saídas são continuação de arquivos, não um Pong funcional por instrução.
Conferir saída da base antes de concluir sobre ganho/qualidade do DSpark.
Roteiro e critérios completos no documento. Não promover direct sem
concluir estado/alinhamento. Bateria não iniciada nesta revisão.

**Somente leitura de código/logs e documentos/evidências; nenhum modelo,
teste ou build executado, nenhuma mensagem a outro agente, sem commit.**

## ✅ Atualização da auditoria DSpark pós-etapas 0–3 / coopmat — 2026-09-29

Documento: **[AUDIT-2026-09-29-dspark-pos-etapas0-3-coopmat.md](
../audits/AUDIT-2026-09-29-dspark-pos-etapas0-3-coopmat.md)**.
Artefatos: `docs/audits/artifacts/dspark-coopmat-audit-20260929/`
(recortes/hashes, parser de logs, perfil corrigido e economia).

**Correções ao handoff anterior:** o perfil TS somou médias por dispatch,
não totais: **727,58 → 4377,38 ms**. A atenção prefill é **1,25% desse
run misto**, não 0,6% do verify final. V(B) está correto como média,
mas as amostras são **20/17/15/12/13**, e FORCE_B é limite, não lote
constante. Direct 9,83 t/s pertence a **`921275412f8541e5`**, anterior ao
final `d4d558c1a9f7427e`; não há medição direct final equivalente à curva
safe de 265,8 ms. Determinismo direct não prova paridade com decode.

**Coopmat é viável como protótipo B=2–5/TP**, mas baixar `n_tok>=64`
não resolve: `n_cm=B&~15` zera e stores exigem 16 linhas físicas.
Prototipar padding apenas no operador, com Q8 dequantizado por tile
ou cache seletivo e acumulador FP32; comparar com SIMD small-n final
contando conversão/epílogo. Ganho de geração ainda não demonstrado.

**Prioridades novas:** perfil isolado por fase/rank; paridade batch/decode;
cópias de prefixo ordenadas na GPU (hoje tensor_copy força submit+wait
e memmove host); RR/TR SIMD; scheduler reseta backoff por aceitação,
mesmo sem lucro; cold-skip compara logit bruto a limiar de probabilidade.
Depois alinhamento/seed fusion TP. Reuso MoE uniforme B=5 é ~1,048×;
medir correlação real de experts antes de declarar teto.

**Somente auditoria estática/reanálise de logs; nenhum modelo, teste,
build ou fila executado. Binário local conferido e intacto, sem commit.**

## ✅ Execução da campanha 4A/4B (+U01/U02/U03) — 2026-09-29

Handoff: **[HANDOFF-2026-09-29-dspark-campanha-4a-4b.md](
HANDOFF-2026-09-29-dspark-campanha-4a-4b.md)**; artefatos em
`docs/audits/artifacts/dspark-rework-20260929/` (`parse_ts.py`,
`ts-phases-{leader,worker}.{txt,tsv}`, logs `tp/`, filas `queue-*`).
Binário **`ds4`=`767ccbafbbccabec`** (líder + worker sincronizados;
vs. `c23f5dff6c984f79` só muda o dump taggeado de 4B, inerte sem
`DS4_DSPARK_AB_DUMP`); smoke final: safe 7,05 t/s (traj idêntica à base) e
direct 11,08 t/s, sem regressão; `test-tp-verify-protocol` ALL OK.
Nada commitado.

**Feito**: 4A (parser que soma a coluna de total — reproduz 4377,38 ms do
audit; marcadores de fase no TS sem fechar CB; perfil final por fase/rank:
verify 36,9%, replay 34,5%, seed 13,4%, propose 4,8%); **U01** (cópias de
prefixo/snapshot/restore/commit via `vkCmdCopyBuffer`: direct **9,83 →
11,20/11,35 t/s**, V/verify 323 → 263 ms); **4B** (dumps taggeados
`batch`/`seq` + `ab_dump_diff.py`: a primeira diferença batch×decode é a
**saída da atenção no layer 0** (~1e-5), com `attn_norm`/`q_lora`
**bit-idênticos** no layer 0; cresce ~exponencial até ~1 no hidden do
layer 42 — é ordem de redução, sem defeito estrutural); A/B batch×decode
(MATCH nos full-match, maxdiff 0,36–0,44; TOPS 26/26 GPU==CPU); **U02**
(RR 2–8: platô de ±1,5% — SIMD small-n sem folga); **U03** (backoff pelo
lucro medido da janela + margem, bypass 1 janela no safe e 3 no direct,
`saved` pelo menor target eval do run).

**Decisão 4C**: o SIMD atual é a referência forte (262 ms/verify); a
**ilha coopmat foi executada e rejeitada** — o shader novo de dequant Q8
por tile em LDS + WMMA 16×16×16 fica **1,2–1,85× mais lento** que o SIMD
small-n em todas as matrizes reais e B=2..6 (incluindo output_a strided e
head shard); precisão f16 ~1e-3, sem layout fail.  Artefato
`m30-island.txt`; 4D não se aplica.

**Números**: base 13,69–13,84 t/s; safe com bypass 11,15 (64 tok) e −3,8%
em 1024 tok com trajetória idêntica; direct 11,20–11,35 t/s.  Break-even
do direct: V ≤ ~187 ms/verify (estamos em 263; +29% de aceitação também
fecharia).

**Próximo**: 4E-U04/U05 (drafter/seed) e a decisão sobre o direct
(promover com divergência documentada vs atenção por linha no verify) —
os caminhos que restam para o break-even.

## ✅ Retrabalho DSpark DeepSeek/TP — Etapas 0–3 implementadas — 2026-09-29

Handoff: **[HANDOFF-2026-09-29-dspark-rework-etapas0-3.md](
HANDOFF-2026-09-29-dspark-rework-etapas0-3.md)**; artefatos em
`docs/audits/artifacts/dspark-rework-20260929/` (logs `tp/`, filas
`queue-*.queue`/`state-*`, `resolved-matrix.txt`, `validation.txt`,
`ts-verify-kernels.txt`).

**Binário final `ds4`=`d4d558c1a9f7427e`** (líder + worker 10.10.10.2
sincronizados; produção anterior em `ds4.028e002e9edbdb8a.bak` nos dois
nós).  Nada commitado.  Worker de volta (CachyOS, mesa 26.2.3 alinhado).

**Feito e qualificado no par** (Pong, ctx 2048, 65/35 RDMA, zero resets):
A01 (gate DSpark no líder TP + `DSpark resolved` por rank); **A03**
(protocolo v13 com FULL/PREFIX/ROLLBACK, capability e flag de captura —
direct c0: `direct_partial=9`, `replay_fallbacks=0`, trajetória
determinística 4/4); A04 (MoE agrupado no verify TP, ~4%); **A05 dense**
(Q8 toktile TR=n_tok, output_a groups small-n, f16 smalln: **V(B=5)
563 → 266 ms, −53%**; curva completa 2/3/4 = 195/225/251 ms); A07 (Markov
GPU, ganho marginal, parity isolada 9/0); **A09** (break-even medido +
auto-bypass: GEN=1024 base 13,24 vs bypass 12,74 t/s = **−3,8% com
trajetória byte-idêntica**); A11 (EOS interior); A12 (fixture por
contrato, README); Etapa 0 (`DS4_DSPARK_VERIFY_STAGE_PROFILE`,
`DS4_DSPARK_FORCE_B`, perfil TS por kernel).

**Leitura principal**: o verify ainda custa ~266 ms para B=5 (~53 ms por
linha) contra 72 ms de um decode; a aceitação no Pong (~0,4/linha) não
paga o drafter, então o safe fica em 6,8 t/s e o direct em 9,8 t/s contra
13,8 da base.  O auto-bypass torna o `--dspark` seguro (converge para o
decode comum com saída idêntica nos runs citados). O perfil TS deste
handoff teve a agregação corrigida na auditoria acima; seus percentuais
não representam o verify isolado do binário final.

**Pendente**: A05-attention/custo por linha (tile maior/coopmat M=16,
MoE com reuso limitado por colisão de experts, fusão seed A10), A06
(paridade batch×decode; o safe ainda pode divergir em near-ties — 1/3
runs com capture ligado, 0/2 desligado), A08 (alinhamento/confiança).

**Incidente registrado**: a suíte completa `test_vulkan_parity` perdeu o
contexto RADV (GPUVM fault na arena) no meio de um run após o A07; os
gates isolados passam (output split 30/0, HC Q8 38/0, Markov 9/0) e a
suíte já havia passado 2354/0 no mesmo dia com o binário A05.  Repetir a
suíte completa num contexto fresco.

## ✅ Auditoria de retrabalho DSpark DeepSeek/TP — 2026-09-29

Documento: **[AUDIT-2026-09-29-dspark-deepseek-tp-rework.md](
../audits/AUDIT-2026-09-29-dspark-deepseek-tp-rework.md)**. Auditoria do
código atual, logs do baseline e antirez/ds4 fixado em
`0aaea5a238fb41a35106a551e73c8409dfb751ac` (20/09). Evidências e cálculo
em `docs/audits/artifacts/dspark-rework-audit-20260929/`.

**Resultado:** reabrir TP/ligar direct/baixar confiança isoladamente não
resolve. Retrabalho necessário: verificador B=2–5 com reuso de pesos,
paridade do estado e commit de prefixo em ambos os ranks, seguido de
Markov GPU e scheduler por custo. Achados adicionais: MoE verify TP faz
experts por row (não passa pelo batch otimizado), direct parcial TP não
existe localmente (upstream já tem), Markov Vulkan é stub apesar do
shader, EOS interior pode instalar estado além da saída no direct.
Eliminar todo replay do trace seguro ainda daria só 10,59 t/s no Pong
vs base 13,73; verify precisa de redução material antes de tuning.

**Nenhum modelo/teste/build/fila executado nesta auditoria; produção e
defaults intactos, sem commit.** Pendência do worker/F32K é a do handoff
baseline abaixo, sem nova qualificação física nesta sessão. Próxima
implementação: etapas 0–2 do audit (contrato/perfil, estado/transação,
verificador pequeno); requisitos e metas propostas no §7.

## ⏸️ DSPARK TP/EP BASELINE 2026-09-29 — **worker 10.10.10.2 CAIU (fora da rede)**

**Binário de produção `ds4`=`028e002e9edbdb8a` intacto no líder e no
worker** (conferido byte-idêntico; o `ds4` local foi restaurado após a
build diagnóstica).  Líder: nada rodando, GTT 0,2 GiB, Xorg vivo.  Nada
commitado.  Handoff: **[HANDOFF-2026-09-29-dspark-tp-baseline.md](
HANDOFF-2026-09-29-dspark-tp-baseline.md)**; artefatos em
`docs/audits/artifacts/dspark-tp-baseline-20260929/`.

**Veredito**: com o binário atual, `--mtp … --dspark` é **ignorado em
silêncio no líder TP** (gate `support_tp_allowed`, ds4.c:88740,
snapshot `c7f80f7`).  Com um patch diagnóstico de 1 linha
(`ds4-dspark-tp-diag`=`2a92a06be3fde395`, em
`PATCH-dspark-tp-diag.diff`) o runtime DSpark completo roda no par:
**28/28 runs `verdict=OK`, zero ring resets**, trajetória replay-safe
byte-idêntica ao decode comum (12/12; 4/4 dumps).  DSpark default é
**+16% a +213% mais lento** (pong 2048: 13,73→9,90 t/s; promessi 8192:
11,85→5,31 t/s; blocos fixos de 5: 4,05–4,93 t/s); gargalo dominante é
o **verifier batch** (300–704 ms/bloco), seguido do drafter e do replay;
no modo replay-safe `saved=0` por construção — **não há cenário em que o
default atual ganhe**.

**Pendência operacional**: o worker saiu da rede no meio do run F32K
DSpark (layer 5 do prefill; líder sem fault).  `ping`/`ssh` = sem rota
(ARP INCOMPLETE).  Precisa de **power cycle manual**; ver
`FAULT-2026-09-29-worker-drop-f32k-dspark.md`.  Runs pendentes quando
voltar: `dc-prom32768-dspark` (repetir), `dc-pong2048-strict`,
`dc-pong2048-dspark-r2` (fila `queue-dc-final.queue`, state
`state-dc-final`; retomar com `VK_QUEUE_FORCE=1` ou apagando os `.fail`).
O binário diagnóstico também está em
`/root/ds4-cluster/ds4-dspark-tp-diag` no worker.

## ✅ C1 Q2 ENCERRADO 2026-09-29 — campanha final COMMON-Q2-Q4

**Binário atual: `ds4`=`028e002e9edbdb8a` (líder + worker sincronizados;
vs. `026e75a38ddd0fa8` da promoção 5b muda só o contador diagnóstico
`ds4-tp-prof-logits`, inerte sem `DS4_TP_PROFILE=1`).**  Nada rodando;
GTT drenado; Xorg vivo; nada commitado.
Handoff final: **[HANDOFF-2026-09-29-deepseek-decode-c1-final.md](
HANDOFF-2026-09-29-deepseek-decode-c1-final.md)** (custo residual por
bloco, audit do final do token, pipeline indexado, o que foi
tentado/rejeitado e a lista do que só volta no Q4/96+96).

**Decisão**: a campanha final auditou (1) o final do token, (2) o
pipeline indexado e (3) o reprofile completo, e **não achou nenhum
candidato COMMON-Q2-Q4 com teto E2E ≥ 1 ms/token**.  Destaques:
fim do token = 0,12 ms (readback 0,011 + exchange 0,061 + CPU ~0,05) e
output head na roofline (113 GB/s); indexer R=8 ótimo (R=16 pior);
MoE M=1 em 85–93% do teto do padrão (92 GB/s); gates TP com teto
removível ≈ 0.  Nada promovido nesta campanha.

### PROMOVIDO hoje (default ON, validado) — `DS4_VK_ATTN_IDX_M1`

No decode indexado (ctx ≥ 8K) as 21 camadas ratio-4 chamavam o kernel de
**prefill** com n_q=1: 1,59 ms/chamada = 33,4 ms/token (31% do wall em 8K,
idêntico em 32K).  O caminho novo faz o gather das linhas comprimidas
selecionadas para um scratch contíguo (`vk_gather_rows_f32`, bit-exato) e
roda o decode rápido (`flash_attn_split_mh` + reduce) sobre raw+comp.
Kill switch `DS4_VK_ATTN_IDX_M1=0`.

- **E2E F8192 (par 65/35, gen 16, ABBA sem dump): produção 9,11/9,18 t/s
  → novo 12,20/12,27 t/s (+33,8%)**; wall 109,3 → 81,7 ms/token.
  **E2E F32K (ABBA): produção 9,66/9,68 → novo 11,76/11,77 t/s (+21,8%)**
  (wall 103,5 → 85,0 ms/token; kernels de atenção 36,9 → 9,0 ms/token);
  com o default promovido sem env, F8192 12,09 t/s.
- **Qualificação numérica (5b-1)**
  - Origem causal no 1º decode (dumps por camada, pos 8028): camadas 0–1 e
    os inputs (Qcur/KVnorm) da camada 2 bit-idênticos; a camada 2 (1ª
    indexada) difere 4,29e-06 (pura ordem de redução; gather bit-exato;
    paridade kernel×denso 3,65e-07).
  - Drift E2E F8192: OFF×OFF (mesmo braço, 2 runs) = 1,324; ON×ON = **0,000
    (bit-idêntico, 2/2)**; OFF×ON = 1,026–1,551, ou seja o caminho novo
    cai num atrator estável **dentro da dispersão do próprio par**.
  - F32K (4 runs): OFF×OFF = **2,865**, ON×ON = **2,067**, OFF×ON =
    2,218–3,016 — todas as diferenças caem dentro da dispersão do próprio
    par (que varia mesmo com o mesmo braço), sempre com trajetória 16/16.
    Ou seja, no F8192 e no F32K o caminho novo difere da produção **menos
    (ou igual) ao que a produção difere de si mesma**.
  - Corpus F4211 (4396 tok): 15/16, 1ª divergência no step 15 com margem
    0,05 (near-tie exato), drift pré-divergência 0,333.
  - Paridade full: **2348 checks, 0 falhas** (o teste novo
    `test_attn_idx_m1_production` cobre a geometria real com comp f32).
- **Instrumentação/debug**: `DS4_METAL_GRAPH_DUMP_NAME` aceita lista por
  vírgula e `..._POS` lista de posições; dump agora é **recusado no rank
  worker** (opt-in `DS4_METAL_GRAPH_DUMP_WORKER=1`).  `tp-cm-run.sh` tem
  `LEADER_EXTRA_ENV`/`WORKER_EXTRA_ENV` (env por rank).  Lição registrada:
  dump de grafo no worker encheu o `/tmp` tmpfs (16 GB) → zram → OOM do
  par; nunca usar dump sem POS nem no worker.

### Hashes do binário promovido (líder e worker)

| arquivo | SHA-256 (16) |
|---|---|
| `ds4` | `028e002e9edbdb8a` |
| `ds4.c` | `761cd0ac0f5e033e` |
| `ds4_vulkan.c` | `771118bc64932dad` |
| `tests/test_vulkan_parity` | `9edece8dea8f799a` |
| `tests/test_vk_microbench` | `353b66b5c02050f0` |
| `vk_gather_rows_f32.comp` | `cc439fbaa57412ac` |
| `vk_gather_rows_f32.spv` | `84c0c04a90bebf91` |
| `vk_flash_attn_split.comp` | `d9e0c960fbe2fe12` |
| `vk_flash_attn_split_mh.spv` | `7e99c425f11f4a05` |
| `tp-cm-run.sh` (harness) | `8b9dd07c8fac6b41` |

Reconstruir: `make -j16 vulkan-incremental` + `make -j16
tests/test_vulkan_parity tests/test_vk_microbench`; sincronizar o worker com
`scp ds4 root@10.10.10.2:/root/ds4-cluster/ds4` (backup `ds4.pre-5b-dump`).

### Ainda PROMOVIDO de antes (presente neste binário)

| item | kill switch |
|---|---|
| RMSNorm wide (256 lanes/row, DeepSeek) | `DS4_VK_RMS_WIDE=0` |
| matvec f16 wide (HC/router M=1) | `DS4_VK_F16_WIDE=0` |
| atenção MH=2 (2 heads/WG) | `DS4_VK_ATTN_DECODE_MH=0` |
| indexer score multi-linha (R adaptativo 4/8) | `DS4_VK_INDEXER_ROWS=0` |
| **atenção indexada M=1 (novo)** | **`DS4_VK_ATTN_IDX_M1=0`** |

### Próximos passos

1. **Nada pendente no C1/C2.**  Retomar somente no Q4/96+96, pela lista
   do handoff final (§6): MoE M=1 Q4_K×Q8_K, dense Q4_K, indexer com cache
   comprimido (com re-qualificação semântica), rowlists M=1 com batching
   contínuo, vocab-split argmax-only, placement 96+96/doorbell.
2. Promovido no dia (para referência): `DS4_VK_ATTN_IDX_M1` default ON —
   F8192 +33,8% (9,11/9,18 → 12,20/12,27 t/s), F32K +21,8% (9,66/9,68 →
   11,76/11,77), parity 2348/0, trajetória 16/16 e drift dentro do flake
   do próprio par; kill switch `=0`.
3. Nada commitado — commitar só se o usuário pedir.

### Comandos/estados da campanha 5b

- Filas: `queue-c5d/c5e/c5f/c5g/c5h/c5i/c5j.queue` + `state-c5*` em
  `docs/audits/artifacts/deepseek-decode-opt-20260928/`.
- Dumps por camada de exemplo: `dumps/h-off-a`, `dumps/i-on-a` (+
  `dump_diff.py`).
- Reproduzir: `VK_QUEUE_ALLOW_DESKTOP=1 scripts/vk-queue.sh --detach ...`.
- Gates: `DS4_VK_ATTN_IDX_M1_ONLY=1 tests/test_vulkan_parity` e o full com
  `DS4_VK_ALLOW_FULL_PARITY=1 tests/test_vulkan_parity` (2348/0).

## Campanha 4 — atenção decode M=1 (2026-09-28, kernel MH PROMOVIDO)

Handoff: [HANDOFF-2026-09-28-deepseek-decode-optimization.md](HANDOFF-2026-09-28-deepseek-decode-optimization.md) §Campanha 4.
Artefatos: `docs/audits/artifacts/deepseek-decode-opt-20260928/` (`queue-c4*.queue`,
`state-c4*`, dumps `c4*.json`).  Binário `ds4`=`7729f9e9719b2ca6` (líder+worker),
parity **2330/0**, 15 runs `verdict=OK`, zero ring resets.

- **Diagnóstico (M23/M24)**: o split de produção é limitado por **banda de L2**
  (~280 GB/s), não DRAM: 64 heads relêem as mesmas linhas de K/V (49 MB por
  chamada para 768 KB únicos).  Head sweep (n_keys=384): 64h 179 us, 32h 71 us,
  16h 57 us.  Reduce = custo fixo ~46–51 us/chamada.  Shapes: n_keys=136 →
  123 us, 384 → 216 us, 1024 → 467–484 us (split+reduce, cadeia amortizada).
- **Bug latente corrigido**: o laço de blocos do split tinha passo fixo 32;
  com `grid_y < ceil(n_keys/32)` os blocos sem dono eram descartados
  (media 90 us processando só 32 chaves e falhava a parity em 2,2e-2).
  Agora o passo é `gl_NumWorkGroups.y` (idêntico na grade de produção).
- **Kernel novo `vk_flash_attn_split_mh.comp` PROMOVIDO (default MH=2, kill
  `DS4_VK_ATTN_DECODE_MH=0`)**: MH heads/WG com K/V carregado 1× e reusado.
  M24: n_keys=384 216,9 → **178,0 us (−18%)**; n_keys=1024 387,3 → **269,0 us
  (−30,5%)**; MH=4 −16%/−24%; MH=8 sem ganho (VGPR/spill).
- **Validação**: parity 2330/0 com braços novos (`DS4_VK_ATTN_DECODE_SPLITS=1`
  e `DS4_VK_ATTN_DECODE_MH=2`) contra o mesmo oráculo CPU; microbench 1 ULP
  (6,7e-08); **trajetória E2E byte-idêntica** (md5 igual nos 3 braços).
- **E2E (par 65/35)**: F1024 produção 13,08 vs MH 13,31 t/s (**+1,7%**);
  F4096 c1024 12,36 vs 12,66 (**+2,5%**).  A atenção é ~7,7% do wall no
  curto, então o ganho E2E é limitado pela fatia.
- **Split-count**: `DS4_VK_ATTN_DECODE_SPLITS` ficou como diagnóstico
  (splits=4 dá −12% em n_keys=1024; a grade de produção é ótima em 384).
- **Indexer não foi tocado** (seleção/top-k/máscaras/threshold inalterados).

## Campanha 3 — bolhas/submission entre gates TP (2026-09-28, DECOMPOSTA; sem promoção)

Handoff: [HANDOFF-2026-09-28-deepseek-decode-optimization.md](HANDOFF-2026-09-28-deepseek-decode-optimization.md) §Campanha 3.
Artefatos: `docs/audits/artifacts/deepseek-decode-opt-20260928/` (`queue-g3*.queue`,
`g3_analyze.py`, `state-g3*`, CSVs em `/tmp/ds4-g3*-*.csv`).  Binário final
`ds4`=`a4e877522ff9d627` (líder+worker), parity **2324/0**, 21 runs
`verdict=OK` e zero ring resets.

- **Instrumentação**: os dois `ds4_gpu_tp_gate_encode` do decode DeepSeek
  (ATTN/FFN) foram ligados ao audit T0..T20 do caminho Qwen via
  `metal_graph_tp_decode_row_gate()` (ds4.c), com
  `ds4_gpu_tp_audit_arm_merge_begin` + MERGE_BEGIN adiado no primeiro CB do
  consumidor (o merge divide o CB com o produtor seguinte) e leitor de GPU
  TS relaxado (PRODUCER_END+MERGE_BEGIN).  Inerte sem
  `DS4_QWEN_GATE_AUDIT`/`DS4_QWEN_GATE_GPU_TS`.
- **Baixa perturbação**: `DS4_QWEN_GATE_AUDIT_QUIET=1` +
  `DS4_QWEN_GATE_AUDIT_CSV=<path>` (linha compacta por gate, escrita
  adiada).  Perturbação medida ~0,15%.  Parque de records 64→256 (o engine
  grava o token inteiro antes do service; com 64 os ~22 últimos gates/token
  eram descartados) → cobertura 2582/2582.
- **Decomposição (líder, 30 tokens, F1024)**: token ~75,5 ms; **GPU idle
  (exposed) = 13,24 ms/token (17%)** = ATTN 6,47 + FFN 6,77; dentro dele,
  serviço (transporte+release) 1,86 e **release→GPU start 11,38 ms/token**
  (p50 126 us/gate).  O service thread passa ~72 ms/token esperando os
  batches (não é gargalo); o worker tem 30,3 ms/token de idle.
- **Candidato testado (diagnóstico, REVERTIDO)**: `DS4_VK_GATE_SERIALIZE=1`
  no kick (host espera o release antes de submeter).  O idle de GPU some
  mas o wall não melhora: com audit 13,16 base vs 13,22/13,12; sem audit
  13,31/13,19 base vs 13,37/13,36 → +0,4–0,9%, dentro do ruído.  A latência
  de observação do release só muda de lado (wakeup host 4,5 us + submit
  64 us); trajetória byte-idêntica (16/16).  Revertido por risco de
  protocolo/visibilidade sem ganho material.
- **Veredito**: teto removível por reorganização de CB/submission ≈ **0**.
  Os ~13 ms/token de idle são 86 × ~126 us de latência wait/wake do
  timeline semaphore (driver/kernel), não de batching.  Campanha encerrada
  sem promover otimização; a instrumentação fica para re-medição.

## Campanha de decode M=1 DeepSeek (AUDIT-2026-09-28) — 2026-09-28 (FEITA)

Handoff: [HANDOFF-2026-09-28-deepseek-decode-optimization.md](HANDOFF-2026-09-28-deepseek-decode-optimization.md).
Artefatos: `docs/audits/artifacts/deepseek-decode-opt-20260928/`.  Binário
final `ds4`=`7b737acbb0be9290` (líder e worker 10.10.10.2 sincronizados),
parity **2324/0**, zero ring resets nos runs aceitos, split 65/35.

- **RMSNorm wide (256 lanes/row) PROMOVIDO para a família DeepSeek V4**
  (default ON, kill `DS4_VK_RMS_WIDE=0`): `rms_norm_common` usa
  `vk_rms_norm_wide` para `n>=256`.  M18: n=4096 rows=1 61,1 → 8,7 us por
  dispatch (7×); o kernel narrow era latency-bound (n/32 somas seriais).
  TS single: 12,62 → 1,67 ms/token.
- **matvec f16 wide (HC/router/output head M=1) PROMOVIDO** (default ON
  só DeepSeek, kill `DS4_VK_F16_WIDE=0`): `vk_matvec_f16_wide.comp` com
  256 lanes/row em `ds4_gpu_matmul_f16_tensor` quando `n_tok==1`.  M19:
  16384→24 33,1 → 12,3 us; TS 10,64 → 6,79 ms/token.  Trajetória 16/16.
- **Resultado E2E (ABBA)**: par TP 65/35 F1024 decode 11,08 → **13,34 t/s
  (+20,4%)**; F4096 c1024 10,30 → **12,24 (+18,8%)**; single F1024
  8,54 → 9,85 (+15,3% com as duas).  Prefill neutro em todos.
- Qualificação: parity 2324/0 (testes wide explícitos), determinismo 2/2,
  frontier single top32 30/32 rms 0,56 (classe aceita do P0-2).  Trajetória
  single 12/16 (1ª div. step 12, margem ~1) e no par 11/16 com 1ª div. no
  step 0 (frontier 0,35) e reconvergência em 3 tokens; piso same-arm
  OFF×OFF = 16/16.  Corpus de 3 prompts no par: corA 8/16, corB 15/16,
  corC 3/16 (1ª div. em empate exato 0,01); o corC é flaky nos DOIS braços
  (OFF r1×r2 = 13/16, ON r1×r2 = 3/16), então a divergência não é
  atribuível de forma limpa — classe aceita de knife-edge (P0-2/Q8K).
- Campanhas 2/5 medidas e fechadas sem mudança: dense Q8 M=1 já roda a
  **112 GB/s** (roofline medida 109,2 GB/s) — sem teto removível; Q8_K de
  experts com tiles T=8 não é seguro em M=1 (M14 NT=1 core dump) e
  desperdiça 7/8 das lanes.  `DS4_VK_Q8_LOAD_MODE=1` é sempre mais lento.
- Campanhas 3/4 medidas: gate row do líder 3,02 ms/token (worker espera
  10,06); atenção split+reduce 9,3 ms single / ~5,8 par.  Próximo passo
  único de cada: ligar os hooks `ds4_gpu_tp_audit_begin/finish` nos gates
  DeepSeek (26706/28205 de ds4.c) e um kernel flash-attention M=1.

## Implementação P0-1/P0-2 TP/EP DeepSeek — 2026-09-28 (AMBOS PROMOVIDOS)

Relatório: [AUDIT-2026-09-28-deepseek-tp-p01-p02-implementation.md](../audits/AUDIT-2026-09-28-deepseek-tp-p01-p02-implementation.md).
Artefatos: `docs/audits/artifacts/deepseek-tp-p01-p02-20260928/`.  Split
**65/35** em toda a campanha; Xorg vivo; runs via `vk-queue --detach`;
zero ring resets em todos os runs aceitos.

- **P0-1 PROMOVIDO (default ON, kill `DS4_TP_BIG_STAGE_STREAM=0`)**
  `ds4_tp.c`: o SEND do big gate usa `tp_stage_copy_tx` (MOVNTDQA).  ABBA
  6+6 no F1024: OFF média 71,55 t/s com 1 run lento em 65,24 (staging
  send 1743,8 ms); ON média **72,86 t/s** com send **34–35 ms** (sem modo
  lento, ~31 GB/s).  Rebaseline: F1024 73,08/73,02; F4096 c2048 64,82
  (send 130 ms para 3,55 GB); c1024 63,28; decode64 10,58 t/s.  Binário
  promovido `14ef2695964b0652`.
- **P0-2 PROMOVIDO (default ON, kill `DS4_TP_ATTN_SPLIT_CONT=0`)** — corpus
  de 5 prompts (F4096 c1024, small c512, corA 4005, corB 4396, corC 2727;
  fatias distintas do promessi, 65/35, P0-1 ON): trajetória 16/16 em 3;
  small 12/16 (1ª div. 0,66); corC 9/16 e 15/16 com 1ª div. em empate
  exato (0,00) — mas **o braço OFF do corC divergiu 9/16 de outro run OFF
  idêntico** ⇒ flake pré-existente, não P0-2 (ON determinístico 2/2).
  Frontier: argmax idêntico em 4/5 (flip de margem 0,15 no corA cuja
  âncora single-node dá o argmax do ON), top32 28–32/32, rms 0,34–0,64.
  Âncoras single-node concordam com o par exceto em knife-edges.
  Performance no default: F1024 72,72; F4096 c2048 **73,28**; c1024
  **72,17**; F8192 c1024 **68,00**; decode 10,61 t/s; zero rese ts.
  A/B do flag: F1024 c512 62,61→67,71 (+8,1%), F4096 c1024 63,16→71,87
  (+13,8%), c2048 64,79→73,27 (+13,1%), F8192 57,9→67,7 (+16,8%);
  atenção agregada de continuação ~2×→0,49–0,51× (TS por chunk).
  Um refinamento da janela raw foi tentado e **revertido** (commit
  `834f1f0`): movia o frontier para outro atrator e no F4096 caía para
  2/16.  Binário final `f9f55f10917d9072`.
- **FLAKE PRÉ-EXISTENTE DO PAR**: o par tem atratores múltiplos (o
  binário pré-P0 `c3ec602a` também varia; a classe OU o argmax mudam com
  reboot/ambiente).  Braços individuais são determinísticos run-a-run,
  mas comparações de 1 run entre braços não bastam: usar frontier
  argmax/top8/top32 + trajetória + repetições por braço.
- **WORKER RECUPERADO** (reboot pelo usuário às 14:55); binário
  `14ef2695964b0652` sincronizado.  Nada pendente de execução para o
  estado atual; a promoção do P0-2 é a única decisão aberta.

Comandos/estados: `queue-baseline`/`state-base`, `queue-p01-ab`/`state-p01`,
`queue-rebaseline`/`state-rb`, `queue-p02-ab`/`state-p02`,
`queue-f8192`/`state-f8192`, `queue-num2`/`state-num2`,
`queue-qual`/`state-qual`, `queue-traj2`/`state-traj2`,
`queue-p02b`/`state-p02b`, `queue-b2`/`state-b2`, `queue-pre-ref`/`state-pre-ref`,
`queue-rev`/`state-rev`.

## Auditoria TP/EP DeepSeek V4 — 2026-09-28 (concluída, read-only)

Relatório: [AUDIT-2026-09-28-deepseek-tp-ep-performance.md](../audits/AUDIT-2026-09-28-deepseek-tp-ep-performance.md).
Artefatos: `docs/audits/artifacts/deepseek-tp-audit-20260928/` (13 runs,
`verdict=OK`, zero ring resets). Binário `ds4`=`c3ec602a16224c36` nos dois
ranks — o worker estava com `90446358600a1961` no início da sessão e foi
sincronizado (backup `ds4.pre-audit-20260928` no worker). Split 65/35,
Mesa 26.2.3 nos dois nós.

Números-chave (prompt promessi 1016 tok, ctx 2048; F4096 c1024/2048):

- Prefill F1024: par 64,9–73,0 t/s (a variância é o staging WC do gate,
  39 ms vs 1,7 s por chunk no líder); sem transporte 77,0 t/s; single
  52,3 t/s.  F4096 c1024: par 63,4 vs single 52,0 (1,22×); F4096 c2048:
  63,1–64,8 t/s.
- Decode F1024: par 10,7–11,0 t/s (91–94 ms/token; líder GPU 77,3,
  worker 65,2); single 8,5 t/s (117 ms/token); sem transporte não melhora
  (97–104 ms/token).  F4096: 9,99 t/s (100 ms/token).
- O caminho crítico é o **compute do líder** (65% dos experts); o worker
  fica 4,4–6,0 s ocioso no F1024 e 19,6 s no F4096 c2048 (16,1 s de
  header esperando o líder).  A rede não limita: wire RDMA ~0,57 s de
  15,5 s no F1024 e 17 µs/gate no decode.
- Maiores oportunidades: (P0-1) staging do big gate (memcpy WC; usar
  buffer registrado/`tp_stage_copy_tx`), 1,6 s/chunk F1024; (P0-2)
  row-split de atenção em chunks de continuação (atenção replicada 2×:
  1,97× medido no F4096 c1024), +5,4%; (P0-3) split 60/40 (já medido
  +3,5% no F1024).

Nenhum código de produção foi modificado; sem P0 implementado (decisão do
usuário).

## Correções da auditoria A01–A13 — 2026-09-23 (implementadas e requalificadas)

Handoff: [HANDOFF-2026-09-23-deepseek-prefill-audit-fixes.md](HANDOFF-2026-09-23-deepseek-prefill-audit-fixes.md).
Etapas 1 e 2 do [audit](../audits/AUDIT-2026-09-23-deepseek-prefill-pos-implementacao.md)
implementadas: harness de braços explícitos + veredito estruturado
(A01/A02/A10, `tp-cm-run.sh`/`tp-cm-verify.sh`, `tests/test_tp_harness.sh`
16/16), gates com contadores reais de dispatch (A11: parity CM A/B 222/0,
ATTN 411/0, M17 com rc e padding envenenado, Q8 CM tail 63/0), padding de
K/V zerado (A05), caudas de queries sem leitura fora do limite (A06), bias
no máximo do softmax (A07), cleanup do scratch CM (A08), retire-on-grow no
MoE (A09), capturador de ring reset (A12), logging/contrato do cap de
continuação (A13). A03 (raw de ring no CM) e A04 (cauda dense M%16)
nasceram atrás de flags opt-in e foram **promovidos** depois do corpus/A/B
(kill switches `DS4_VK_ATTN_PREFILL_CM_RING=0` e
`DS4_VK_Q8_COOPMAT_TAIL=0`).

**Promoções desta sessão (todas com kill switch):** atenção CM no par TP
(`DS4_VK_ATTN_PREFILL_CM_TP`), cauda dense M%16 (`DS4_VK_Q8_COOPMAT_TAIL`),
raw de ring no CM (`DS4_VK_ATTN_PREFILL_CM_RING`) e dense Q8 CM no par TP
(`DS4_VK_Q8_COOPMAT_TP`) — as quatro default ON. A03 validado por corpus
de 4 prompts (divergências só em near-ties) e pós-promoção: par F4096
c2048 **54,65 t/s** (86 coopmat/rank, +45% sobre 37,70). O dense CM no TP
dá **+10,8%** no F1024 (66,2 → 73,3) e +15,8% com chunk 512 (output_a CM
incluso), com frontier top8 8/8. A12 **resolvido**: o ring timeout é tempo
de GPU por submissão vs watchdog de 60 s (chunk de ring com atenção dense
~59 s; com A03 ~37 s). Etapa 3 implementada (`DS4_TP_PROFILE=1` +
`DS4_VK_ATTN_SHAPE_LOG=1`): no par F1024 o worker acumula 4,58 s de espera
de gate vs 0,65 s do líder. **Split ótimo 60/40** (ABBA 75,92 vs 73,37 do
65/35, +3,5%); 50/50 estoura a RAM do worker (shard 44,48 > TTM 42 GiB) e
55/45 dá device lost — usar `--tp-expert-percent 60`. A13: cap de
continuação negociado no hello (versão 12), mismatch aborta com mensagem
clara. F8192 c2048 roda no desktop (Xorg vivo, pico 81,78 GiB) mas com 1
ring reset/run; **F8192 c1024 = 49,34/49,35 t/s, 0 resets**, Xorg vivo.
TTM 88→92 GiB não ajuda (92 > MemTotal 91,94; o gargalo é watchdog de
tempo, não memória).

**Binário desta sessão (líder e worker sincronizados, pós-promoções):**
`ds4`=`c3ec602a16224c36`, `ds4-bench`=`5cc5c116498b10ea`,
`ds4_vulkan.c`=`9e52b3cf0f485a32`, `ds4.c`=`96887f2f9b44c147`,
`ds4_tp.c`=`0682b812d14d9d0a`, `ds4_cli.c`=`3e7e95e3585f31f1`,
`test_vulkan_parity`=`7bf41de55851dca3`,
`test_vk_microbench`=`0442db3b7167bffe`,
`vk_attn_prefill_cm.comp`=`434b073c48694b05`,
`vk_qwen_f32_to_f16.comp`=`5d23a82ce51d279c`.

**Resultados do A/B corrigido (12/12 OK, zero ring resets):** par TP Q8K
tiled 54,25 → coopmat 66,17 t/s no F1024 (**+22,0%**, ABBA) e 36,50 →
37,70 no F4096 c2048 (+3,3%); com A03 (ring) o par F4096 vai a **53,49**
(+41,9% sobre 37,70). Single Q8K 34,99 → 44,19 (+26,3%). Q8_K vs FP32 no
par (tiled): 54,25 vs 39,59 (+37%). O “ganho zero no par” era artefato do
harness.

**A/B Etapa 1 executado:** fila `queue-tp-ab-audit.queue` (state
`state-ab-audit`); gates pós-correções em `state-post-audit`,
`state-post-a04` e `state-post-tpcm`; qualificação em
`state-ring-tail-qual`, `state-ring-tail-traj` e `state-tp-qual`. Verificar com:
```sh
A=docs/handoffs/artifacts/deepseek-prefill-coopmat-20260923
scripts/vk-queue.sh --status --state "$A/state-ab-audit" "$A/queue-tp-ab-audit.queue"
```

## Auditoria de revisão — 2026-09-23 (concluída, superada pelas correções acima)

Documento: [AUDIT-2026-09-23-deepseek-prefill-pos-implementacao.md](../audits/AUDIT-2026-09-23-deepseek-prefill-pos-implementacao.md).
Contém inventário das campanhas, 13 achados com evidências, correções e
plano de requalificação. Próximo trabalho: corrigir harness/cobertura e
os defeitos de padding/caudas/cmask/cleanup antes de novos A/B e expansão
do CM para indexed/ring e dense TP. As instruções antigas de “integrar
o protótipo” abaixo estão superadas; não repetir a integração existente.

**Correção das conclusões TP abaixo:** a leitura dos logs provou que os
oito runs `tp-mesa-*` (incluindo `off`) executaram atenção COOPMAT nos
dois ranks; os dois `app-tp-*` executaram sem COOPMAT. Todos esses runs
estão sem a linha `MoE Q8_K experts`; o harness novo omitiu
`DS4_VK_MOE_Q8K=1`, necessário no shard TP. Portanto, **ganho zero,
regressão de driver de ~11% e comparação entre caminhos equivalentes
não estão demonstrados** por essas tabelas. O A/B antigo com drivers
mistos executou caminhos diferentes, mas com experts FP32.
Evidência reproduzível: `docs/audits/artifacts/deepseek-prefill-20260923-audit/`
(`extract_evidence.py`, CSV com 14 pares de logs e hashes).
Auditoria documental; nenhum modelo/GPU executado e nenhum gate alterado.
Fonte atual do shader confirmada: `b3fdfadd178b45fc`; o hash `dd7b...`
na tabela histórica abaixo não corresponde ao arquivo atual.

## Registro anterior (algumas conclusões superadas pela auditoria acima)

Atualizado: 2026-09-23 16:55 (-03).  Sessão de ataque à **atenção coopmat**
(qualificada e **PROMOVIDA single-node**; no par TP o gate ficou, ganho
E2E ~0).  Máquina líder atualizada no fim da sessão (Mesa 26.2.3, kernel
7.2.7) — drivers agora alinhados com o worker.

## Onde a sessão de 2026-09-23 parou (leia primeiro)

- **Atenção coopmat (WMMA) — QUALIFICADA E PROMOVIDA single-node**:
  `vk_attn_prefill_cm.comp` roda o shape real em **94,1 ms vs 780 ms** do
  tiled na config real do Vulkan (comp cache f32) = **8,2×** no microbench;
  E2E single-node **F1024 44,8 → 59,8 t/s (+33%)** e **F4096 c2048
  35,9 → 41,5–42,5 t/s (+15–18%)**; argmax idêntico, top8 7/8, drift médio
  0,39–0,63, **trajetória greedy 16/16**, determinístico (2 dumps idênticos).
  Integração: default ON com kill switch `DS4_VK_ATTN_PREFILL_CM=0`,
  conversão raw/comp f32→f16 por camada em scratch, **gateada fora do TP**
  (gate do TP intocado).  Handoff:
  `HANDOFF-2026-09-23-deepseek-prefill-coopmat-attn.md`; artefatos em
  `artifacts/deepseek-prefill-coopmat-20260923/`.
- **Lição de engenharia**: o caminho coopmat estava **não-determinístico**
  por uma barreira faltando entre a passada 1 (max) e a passada 2
  (exp+PV) quando `nblk` é ímpar (o primeiro `coopMatStore` da passada 2
  sobrescrevia `s_tile[0]` que outra wave ainda lia).  O microbench não
  pegava (nblk par nos modos testados); o gate de determinismo E2E pegou.
  Corrigido com `memoryBarrierShared(); barrier();` entre as passadas.
  **Sempre rodar o dump 2× ao promover um kernel novo.**
- **Binário promovido (single-node; gate no TP)**: `ds4` =
  `33da9ae97685804b`, `ds4-bench` = `2d0f01bb8af0e2bf`, `ds4_vulkan.c` =
  `9aa558d6ccce02cc`, `vk_attn_prefill_cm.comp` = `b3fdfadd178b45fc`,
  `test_vulkan_parity` = `7d16cd59f455f959`, `test_vk_microbench` =
  `3c16983640de4ccf`.  Parity 2002/0 com o default.  Worker sincronizado
  (mesmo hash).  Qwen não foi tocado.
- **Atualização da máquina líder (2026-09-23 16:13, reboot 16:17)**: mesa/
  vulkan-radeon **26.1.3 → 26.2.3** e kernel 7.1.2 → 7.2.7; o worker já
  estava em 26.2.3/7.2.6 → **drivers alinhados**.  **TTM não mudou**:
  `/etc/default/limine` intacto, `ttm.pages_limit=23068672` (88 GiB) no
  líder e `11010048` (42 GiB) no worker; MemTotal 91,94 GiB ⇒ 3,94 GiB
  para o SO = o "92 de 96" (nada a mudar).  Efeitos: o WMMA segue emitido
  (48×, mesmos VGPR/LDS, rms idêntico no M17: coopmat 96,1 ms vs tiled
  839,5 = 8,74×); os **dumps mudam com o driver** (tiled `ce626fbf…` →
  `6dcb6e88…`, coopmat `e8dcef3a…` → `74e0df22…`; novos baselines);
  ~3% mais lento single-node e ~11% no par (regressão de driver).
- **Single-node com 26.2.3**: F1024 **43,40 → 58,38 t/s (+34,5%)**;
  F4096 c2048 42,88 t/s (coopmat); determinismo 2/2 idênticos.
- **Single vs par (apples-to-apples, ctx 2048, prompt 1016 tok, mesma
  ferramenta)**: coopmat single **44,35** vs par **42,18 t/s (0,95×)**;
  tiled single 35,11 vs par 42,10 (**1,20×**).  O par não regrediu (a
  vantagem relativa é a mesma dos 1,23× históricos); o que virou o ranking
  foi o coopmat dar +26% single e ~0% no par ⇒ **com o default promovido o
  par deixou de ser a opção mais rápida** nesta máquina.
- **F4096 c2048 single-node dispara ring timeout (pré-existente)**: pico
  81,7 GiB de GTT → `ring gfx_0.0.0 timeout` no líder, com recuperação do
  driver, wall/dump normais; reproduzido 2/2 com coopmat **e** 2/2 com
  tiled, e presente em runs anteriores à atualização (13:17–15:14).  Não é
  do kernel coopmat; é o envelope de memória do config (F1024 a 80,9 GiB
  não dispara).  Item de sistema em aberto.
- **TP-EP: coopmat NÃO compensa (re-validado com drivers alinhados)**: o
  "+20,8%/+13,7%" anterior era artefato do desalinhamento.  F1024 tiled
  48,89/47,19/48,81 vs coopmat 48,92/45,26/48,86; F4096 c2048 32,81 vs
  32,84 — tudo no ruído de ±2-4%, enquanto o mesmo binário ganha +34,5%
  single-node ⇒ o wall do par é limitado por outro estágio (gates/
  experts).  Zero ring resets em todos os runs, mas **sem ganho E2E o gate
  volta**: default OFF no par, `DS4_VK_ATTN_PREFILL_CM_TP=1` força.
  Harness: `artifacts/deepseek-prefill-coopmat-20260923/tp-cm-run.sh`.
- **Próximo passo recomendado (único, SUPERADO em 2026-09-23 pela sessão de correções)**:
  a integração foi feita e o gate do TP foi reaberto para teste; a
  conclusão de “ganho zero no par” caiu com o harness corrigido (ver topo).
- `tests/test_vk_microbench` mudou de hash (bloco M17 novo):
  `cfe0ba0ec831c362`.

## COMO COMEÇAR AMANHÃ (nesta ordem)

1. **Ligue a máquina e NÃO rode `pi` direto.**  Primeiro proteja a sessão
   do Xorg (a sessão de login cai quando o GTT passa de ~82 GiB e leva o pi
   junto):
   ```sh
   cd /home/terminator/ds4
   scripts/pi-safe.sh -c          # tmux local (~/.local/bin/tmux)
   ```
   Confirme dentro do pi: `env | grep TMUX` (tem que aparecer).
   Se o X morrer no meio do dia: `tmux attach -t pi` e a conversa continua.
2. Estado vivo: `scripts/pi-resume.sh` (filas, runs, GTT/mem, Xorg, git).
3. Ler **este arquivo** e os dois handoffs da sessão de 2026-09-23:
   - `docs/handoffs/HANDOFF-2026-09-23-deepseek-tp-f4096-bisect.md` (§4.1);
   - `docs/handoffs/HANDOFF-2026-09-23-deepseek-prefill-final.md` (§4.2–§4.5).
   O histórico acumulado de engenharia está em `docs/AGENT.md` (bullets no fim).
4. A árvore tem WIP grande e **nada foi commitado** — não commitar sem o
   usuário pedir.

## Estado do binário (a confiar)

**Atualizado 2026-09-23 (sessão de correções do audit):**

| Arquivo | SHA-256 (16) |
|---|---|
| `ds4` | `c3ec602a16224c36` |
| `ds4-bench` | `5cc5c116498b10ea` |
| `ds4.c` | `96887f2f9b44c147` |
| `ds4_tp.c` | `0682b812d14d9d0a` |
| `ds4_cli.c` | `3e7e95e3585f31f1` |
| `ds4_vulkan.c` | `9e52b3cf0f485a32` |
| `tests/test_vulkan_parity` | `7bf41de55851dca3` |
| `tests/test_vk_microbench` | `0442db3b7167bffe` |
| `vulkan/shaders/vk_attn_prefill_cm.comp` | `434b073c48694b05` |
| `vulkan/shaders/vk_qwen_f32_to_f16.comp` | `5d23a82ce51d279c` |

Worker (10.10.10.2) sincronizado e verificado (`scp ds4
root@10.10.10.2:/root/ds4-cluster/ds4`; hash igual ao do líder).
Reconstruir: `make -j16 vulkan-incremental` + `make -j16
tests/test_vulkan_parity tests/test_vk_microbench`.

Tabela histórica (binário pré-correções, preservada): `ds4`=
`33da9ae97685804b`, `ds4-bench`=`2d0f01bb8af0e2bf`, `ds4.c`=
`c3cf42a9d32c6268`, `ds4_vulkan.c`=`9aa558d6ccce02cc`,
`test_vulkan_parity`=`7d16cd59f455f959`, `test_vk_microbench`=
`3c16983640de4ccf`, `vk_attn_prefill_cm.comp`=`b3fdfadd178b45fc` (o valor
`dd7b...` que circulou não corresponde ao arquivo).

Única mudança de código desde a campanha J: gate TP do fill
(`ds4_vk_fill_in_cb_enabled` devolve 0 com `ds4_vk_tp_world_is_two()`).
Single-node numericamente idêntico (dumps F1024 `ce626fbf…` e F4096 c1024
`63fc638f…` byte-idênticos aos baselines).

## Agenda sugerida para amanhã (prioridade)

1. **F8192 chunk 2048 headless** (pendência §4.4 — a fila já está pronta):
   ```sh
   sudo systemctl stop lightdm
   cd /home/terminator/ds4
   A=docs/handoffs/artifacts/deepseek-prefill-compressor-20260922
   scripts/vk-queue.sh --detach --state "$A/state-z4" \
       --log "$A/state-z4/queue.log" "$A/queue-z-f8192-headless.queue"
   scripts/vk-queue.sh --status --state "$A/state-z4" \
       "$A/queue-z-f8192-headless.queue"
   ```
   (o runner sem Xorg usa 85 GiB/3000 MiB sozinho).  Depois `sudo systemctl
   start lightdm` ou reboot.  Reporte t/s e pico de GTT.
2. **Atenção coopmat f16 — FEITA a fase de protótipo (ver o topo).**  Falta
   a integração atrás de flag (próximo passo recomendado) e, depois, a
   validação de logits/trajetória e o E2E F1024/F4096.
3. **Revalidar o gate do fill no TP** quando o worker for reinstalado
   (decisão do usuário de 2026-09-21).  Se o hang sumir com o hardware novo,
   remover o gate e re-rodar o F4096 do par.
4. Dequant no load: adiado (ganho 0,5%, +5,62 GiB não cabe) — só reabrir em
   host com GTT sobrando.

## Números a confiar (binário final)

- Single-node F1024 (default coopmat + output_a + **atenção coopmat**):
  **58,4 t/s com Mesa 26.2.3** (43,4 com `DS4_VK_ATTN_PREFILL_CM=0`);
  era 59,7/44,8 com 26.1.3.
- Long-context single-node: F4096 chunk 2048 **42,9** com Mesa 26.2.3
  (pico 81,7 GiB);
  F4096 chunk 1024 31,9; F4096 single-chunk 26,6; **F8192 chunk 1024 32,05 t/s**
  (pico 80,95 GiB, Xorg vivo; +32% vs 24,23 da qualificação); **F8192 chunk 2048
  pendente (headless)**.
- **TP-EP 65/35 Q8K (histórico, Mesa 26.1.3 nos dois nós)**: F1024
  **55,09 t/s**; F4096 chunk 2048 **37,59 t/s**; F4096 single-chunk
  (default 4096) **45,53 t/s**.  Com Mesa 26.2.3 nos dois: F1024
  **48,9** e F4096 c2048 **32,8** (tiled) — a atenção coopmat não muda o
  E2E do par (ver o topo).
- Gates do binário final: parity **2002/0**, MOE **96/0**, M14 T=8 124,4 ms (1,89×).
- Atenção coopmat (M16, teto): QK^T 14,46 ms + PV 13,04 ms = 27,5 ms vs
  318,8/324,8 ms da produção no mesmo shape → teto **11,6×**.
- **Atenção coopmat (M17, protótipo real)**: 94,8 ms vs **780,0 ms** (tiled,
  comp cache f32 = produção Vulkan) no shape 2048q × 64h × (128 raw + 512
  comp) = **8,23×**; variantes: comp-only 10,65×, janela 256 7,71×, cauda
  8,26×, topk 7,56×, cmask 11,71×.  (Com o comp cache f16 do microbench
  antigo o tiled é 333,7 ms e o ganho 3,55× — não é a config de produção.)
  ISA: 256 VGPR, 26624 B LDS, 0 spills, 48× WMMA f16.

## Regras de segurança (não negociáveis)

- Runs longos só via `scripts/vk-queue.sh --detach`; nunca comando longo num
  tool call (a sessão pode cair; a fila retoma por label).
- Com Xorg vivo: guard 82 GiB/5000 MiB e labels com `--ctx-max`/`--ctx-start`
  > 2048 são **pulados**.  Para rodá-los com o X vivo use
  `MEM_FLOOR_MIB=3300 GTT_LIMIT_GIB=85 VK_QUEUE_ALLOW_DESKTOP_BIGCTX=1`
  (o X pode cair — o pi sobrevive no tmux); sem X, o runner sobe sozinho.
- Um run de modelo por vez; espere o GTT drenar (< 8 GiB) antes do próximo.
- TUI do pi em `scripts/pi-safe.sh` (tmux); reattach: `tmux attach -t pi`.
