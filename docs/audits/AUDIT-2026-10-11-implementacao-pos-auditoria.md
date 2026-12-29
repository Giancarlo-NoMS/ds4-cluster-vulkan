# Audit de execução pós-auditoria — 2026-10-11

**Veredito: correções locais implementadas e verificadas; qualificação distribuída ainda parcial.** Corrigi os defeitos de protocolo e de gates que podiam ser resolvidos sem campanha de modelo, integrei as duas oportunidades com evidência mais forte e preservei caminhos de rollback. O worker continua sendo um 8500G temporário; não medi desempenho TP no par assimétrico e não atualizei seu binário. A campanha 4+4 fica preparada para o par 8700G/8700G.

O escopo de implementação deste lote fecha A01, A04 e A05, fecha a parte unitária de A02, e implementa N1/N2. A03 e A06 permanecem como pendências de cobertura completa: precisam de testes do grafo/estado QSA e de rotas reais/T4 completo. N3/N4 continuam condicionais, sem promoção especulativa.

## 1. Ambiente e integridade da execução

- Líder: Ryzen 7 8700G / Radeon 780M, Vulkan RADV. Worker: 8500G / Radeon 740M conforme última verificação; não foi acessado nem atualizado nesta execução.
- Meta mantida: **8700G/8700G e split 50/50**. Nenhum A/B de modelo foi executado no par desbalanceado.
- O `ds4` Vulkan local foi reconstruído em v14, SHA256 `bc3ef1503806400dfcac2fec423ee69f5be2fa0f9a86a97de8990493f20eb011`; esse binário não foi enviado ao worker.
- `scripts/pi-resume.sh` antes das bancadas: sem processos DS4, Xorg vivo, GTT usado 0,20 GiB/88 GiB e MemAvailable 88,6 GiB.
- Todos os testes GPU novos rodaram em filas destacadas sequenciais com `vk-test-guard`; pico observado abaixo de 1 GiB, MemAvailable mínimo acima de 90 GiB. A fila terminou sem falha.
- Uma tentativa anterior de paridade completa sofreu device-lost e contaminou as etapas seguintes. Não repeti a suíte completa; usei gates isolados.
- O checkout já continha WIP amplo. Preservei alterações não relacionadas e não fiz commit.

## 2. Correções e implementações

### A01 — versão do hello TP: corrigido

O campo de capacidade de fragmentos Qwen alterou a interpretação do hello de 144 bytes. `DS4_TP_PROTOCOL_VERSION` agora é 14 em `ds4_tp.h`; o teste TCP simula um peer v13 de **144 bytes** e exige rejeição por versão antes de qualquer gate. `make test-tp-verify-protocol` terminou `verify-protocol: ALL OK`.

A mudança é incompatível por intenção: os dois executáveis de uma campanha TP precisam ser reconstruídos com o protocolo v14. O binário remoto não foi atualizado, portanto nenhum E2E distribuído foi iniciado.

### A02 — fragmentos Qwen: matriz unitária adicionada, integração RDMA pendente

`ds4_tp_wire.h` agora contém o planner e o validador compartilhados pela produção e pelos testes. A suíte cobre M1/64/65/127/128, uma ou duas mensagens, segundo fragmento header-only, tags/ordem, comprimento curto/longo, magic, layer, sequência, session/epoch/op/proposal/digest, fallback single-fragment e wrap do ring.

Isso fecha a lógica pura de framing/validação, não uma injeção de pacote RDMA real, nem a continuação/REPL fragmentada sob uma sessão completa. Essa parte fica explícita como pendência, sem alegar conformidade fim a fim.

### A04 — reprodução QSA: corrigida sem sobrescrever evidência histórica

Preservei a fila histórica. Criei `docs/audits/artifacts/qwen-qsa-tail-8700g-20261011/queue-4x4.queue` com quatro execuções por braço em ordem ABBA repetida, `DS4_QWEN_QSA_TAIL_M=0/1` explícito, chunk físico `DS4_QWEN_VULKAN_PREFILL_CHUNK=128`, admissão real, contexto 2048 e split50. A fila é para executar depois de os dois nós estarem no mesmo binário v14 e o worker ser substituído pelo 8700G.

Também deixei `queue-repl.queue` para verificar continuação/cache/REPL em ambos os braços. A fila separada não substitui a cobertura do grafo completo nem o 4+4 de cauda longa.

### A05 — gates numéricos: corrigidos

- O microbench Qwen T4 agora reprova erro de oráculo acima de `1e-3`, valor não finito ou diferença byte a byte entre os braços hoist e referência. Também imprime um veredito final explícito.
- O D4 compara os resultados por bytes e exige valores finitos, retornando erro em divergência. O gate D3D deixa `bad>0` falhar em vez de terminar com rc0.
- Corrigi `sp[96]` para `sp[104]` no microbench DS4: o push constant enviado tinha 104 bytes.
- A validação ainda não transforma a bancada sintética em prova de roteamento real; esse limite está descrito em A06.

### N1 — tile64 em `output_a` Q8 agrupado: integrado e medido

`ds4_gpu_attention_output_q8_batch_tensor` usa por padrão o tile64 direto para os pesos Q8, sob as mesmas condições de coopmat e elegibilidade anteriores. O caminho evita scratch/conversão de pesos Q8→F16. `DS4_VK_Q8_OUTA_TILE64=0` restaura conversão+CM; desativar coopmat continua preservando o fallback existente. `out_b`, offsets, strides e conversão compartilhada das ativações seguem no caminho existente.

No teste isolado `DS4_VK_ATTN_OUTA_Q8_ONLY=1`, M256, 8 grupos, dimensão 4096/rank1024, os tensores `low` e `out` passaram memcmp integral: **86 checks, 0 falhas**. O microbench integrado inclui conversão comum de ativação e a cadeia seguinte `out_b`, com duas aquecidas e sete pares alternados:

| Caminho | Mediana M256 |
|---|---:|
| tile64 direto | 6,603 ms |
| Q8→F16 + CM (rollback) | 8,535 ms |

Resultado local: **1,292×** para o candidato, medido com `CLOCK_MONOTONIC` após substituir o relógio de parede do harness. É tempo de uma cadeia Vulkan local sintética, não ganho E2E no TP. O resultado anterior da ilha, que excluía conversão comum de ativação, era 5,278 vs 7,568 ms; não misturei essa medida com a integrada.

### N2 — bound de `grid.y` no T4 Qwen: integrado

Pair e down usam agora `B = floor((P + 3 × min(E,P))/4)`, com P=n_tokens×n_slots, E=experts locais e aritmética em 64 bits. O `tile_count` publicado continua sendo a fonte exata do trabalho; só a grade deixa de lançar linhas que o shader descartaria. `n_owned=0` continua rejeitado antes do dispatch.

`tests/test_qwen_t4_grid_bound.c` enumerou **296.003 distribuições** com E=1..6/P=1..20 e verificou limites de escala até UINT32_MAX. O gate isolado da cadeia Q8-T4 de produção passou **31/0** (`n_tok=2`, 12 experts locais), inclusive gather/tiles. Isso valida integração de produção em pequena geometria; a prova combinatória valida o bound para distribuições concentradas/vazias. Não rodei uma campanha de modelo após a mudança. Os resultados antigos de microbench — −3,64% para E64 e −2,45% para E256, fixture M128 uniforme — seguem como evidência de decisão, não como medição nova do binário atual.

## 3. Novas bancadas e resultado numérico

A fila `docs/audits/artifacts/implementation-execute-20261011/microbench.queue` concluiu os três labels com rc0; a fila `qwen-t4-numeric.queue` foi repetida depois de acrescentar o gate de oráculo e também passou.

No Qwen T4 sintético M64, com 64 experts e distribuição uniforme, a referência CPU teve erro relativo máximo 4,522e-6 (gate), 2,527e-6 (up) e 1,709e-6 (down), todos abaixo de 1e-3. As quatro combinações PK/RROWS tiveram `gate_diff=up_diff=down_diff=0`; o retorno foi `QWEN_T4_BENCH numeric gates: PASS`. A mediana única desta execução foi 33,239 ms para os três selected matvecs, 20,694 ms para T4 de referência e 16,139 ms para hoist PK8/RROWS2. Esse fixture não inclui gather, tile-build, SwiGLU, redução ou rotas de 512 experts no tempo total.

No D4 microbench isolado, os resultados diretos tile64 permaneceram byte-exatos contra conversão+CM em todos os shapes/M executados e o processo retornou rc0. D3 continua DP4 em produção; o gate agora impede que o resultado anterior `bad=2` seja confundido com aprovação.

## 4. Achados que permanecem abertos

### A03 — cobertura QSA de grafo/estado ainda parcial

O audit anterior já tinha 34/34 comparações de seletor batch contra token-wise para caudas M1..128 em posições 0/37. Isso não cobre o grafo de produção, cache/Q/KV, estado GDN, GDN→QSA, troca de batch, continuação longa, REPL e reset. A fila de cauda longa e a fila REPL estão preparadas para o par homogêneo; continuam exigindo leitura de logits/trajectory e verificação do M físico/tail efetivo.

### A06 — Qwen T4 ainda sem distribuição e cadeia de produção completas

A bancada recente é sintética/uniforme. Falta histograma de rotas dos 48 layers e timing isolado de gather, tile-build, pair, SwiGLU, down, redução, troca e espera. Corrigi no logger de skew um `%u` usado para `valid_rows` (`uint64_t`); agora ele imprime com `%llu`, para que a instrumentação futura reporte corretamente. Não selecionei T8 híbrido nem outra fusão com base nessa bancada.

### A07 — documentos e comentário D4 atualizados

Atualizei o topo de `docs/AGENT.md` e `docs/handoffs/RESUME.md` para refletir o código atual, o protocolo v14, as otimizações integradas e o worker temporário. Removi o comentário contraditório de seletor por shape no wrapper D4 e corrigi o comentário do teste N1 que dizia M64 apesar de executar M256.

## 5. Build e verificação

- `make vulkan-incremental`: **passou**, reconstruindo os binários locais Vulkan `ds4`, `ds4-server`, `ds4-bench`, `ds4-eval` e `ds4-agent`.
- `make test-tp-verify-protocol test-qwen-t4-grid-bound`: **passou**. Saídas finais: `verify-protocol: ALL OK` e `PASS (296003 exhaustive distributions)`.
- `make tests/test_vk_microbench tests/test_qwen_vk_microbench`: passou.
- `make tests/test_qwen_vk_microbench tests/test_vulkan_parity`: passou.
- `DS4_VK_ATTN_OUTA_Q8_ONLY=1 ./tests/test_vulkan_parity`: 86 checks, 0 failures; M256 integrado 1,292× usando `CLOCK_MONOTONIC`.
- `DS4_VK_QWEN_Q8_SELECTED_ONLY=1 ./tests/test_vulkan_parity`: 31 checks, 0 failures; log confirmou T4 grouped batch ativo.
- A compilação simples `make ds4` sem flags Vulkan falhou no ramo não-Vulkan deste checkout, com membros/símbolos Qwen ausentes em `ds4.c`. O backend alvo foi reconstruído com `make vulkan-incremental`; não escondi a falha do modo não-Vulkan.
- Não executei `make test` nem a paridade GPU completa: elas incluem carga ampla após o device-lost anterior.

## 6. Condicionais e próximos passos

N3 (Q1 com cargas compactas/híbrido por rotas) e N4 (contexto longo) permanecem pesquisa condicional: instrumentar e medir no 8700G/8700G antes de qualquer código. D3 segue não promovido, Q4 segue bloqueado pelo contrato numérico.

Após a troca do worker: verificar que ambos são 8700G, copiar/reconstruir a mesma fonte v14 nos dois lados, confirmar SHA256 dos executáveis e estado drenado, então executar `queue-4x4.queue` e `queue-repl.queue` via `scripts/vk-queue.sh --detach`. Aceitar resultados só com 4 runs válidos por braço, flags e M físico confirmados nos logs, zero reset/fallback indevido, logits/trajectory comparados e continuação/REPL concluídos. Não ajustar o split por causa do 8500G temporário.

## 7. Artefatos

- Audit de evidências anterior: [read-only 2026-10-11](AUDIT-2026-10-11-pos-lote-implementacoes-proximas-otimizacoes-readonly.md).
- Logs, snapshots e estados desta execução: [implementation-execute-20261011](artifacts/implementation-execute-20261011/).
- Filas futuras 8700G/8700G: [qwen-qsa-tail-8700g-20261011](artifacts/qwen-qsa-tail-8700g-20261011/).
- Handoff: [HANDOFF-2026-10-11-implementacao-pos-auditoria.md](../handoffs/HANDOFF-2026-10-11-implementacao-pos-auditoria.md).
