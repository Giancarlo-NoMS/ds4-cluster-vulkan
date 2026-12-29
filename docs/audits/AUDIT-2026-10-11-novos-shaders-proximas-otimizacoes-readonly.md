# Audit — novos espaços nos shaders: descoberta e execução — 2026-10-11

**A descoberta original foi readonly; a execução implementou e promoveu automaticamente os três seletores que passaram paridade e ganharam nas formas medidas.** No 8700G/780M, as oportunidades foram: cargas Q8 adiadas no Qwen T4, grupos `output_a` em `grid.z` e RR4/TR12 em duas caudas K-slice. O A/B integrado parcial no par 8700G/8500G terminou: o prefill Qwen ganhou 10,29% e o DeepSeek 0,30%; trajetórias passaram o contrato. A campanha registrou duas tentativas baseline com erro amdgpu de submissão durante dumps DeepSeek, detalhadas na seção 10. Isso não ocorreu nos braços ON, mas impede declarar esta campanha inteira sem faults. A qualificação final permanece no par 8700G/8700G.

Os dados nas seções abaixo documentam a descoberta inicial. A decisão de execução e as novas validações estão na [seção 10](#10-execução-e-promoção-2026-10-11). As afirmações de preservação/hash e ausência de build/acesso remoto da seção 1 referem-se ao checkpoint readonly anterior à implementação.

O [audit parcial](AUDIT-2026-10-11-validacao-parcial-8700g-8500g.md) permanece a referência dos números integrados anteriores. Esta campanha investiga espaço adicional sobre os shaders atuais, sem requalificar aquele E2E.

## 1. Ambiente e preservação

Alvo: Ryzen 7 8700G/Radeon 780M e futuro par 8700G/8700G, split 50/50. O worker temporário 8500G/740M não orientou seletores ou divisão de trabalho e não foi acessado/modificado nesta campanha.

Bancada local: RADV PHOENIX, pipelines subgroup32, timestampPeriod 10,019 ns, Linux 7.2.7-1-cachyos, Xorg vivo. [Ambiente e versões](artifacts/shader-next-readonly-20261011/environment.txt). Binário ds4 TP v14 SHA256 **304029cf8aa2233dac024cf405482818c020023f54d925765a7d76087accd5b2**.

Não se executou make nem recompilação de objetos de produção. Variantes, harnesses, executáveis, SPIR-V e pipeline cache de pesquisa ficam exclusivamente em [artifacts/shader-next-readonly-20261011](artifacts/shader-next-readonly-20261011/README.md). Atualizada a documentação de retomada; nenhum commit.

**1.259 arquivos inventariados, zero diferenças de SHA256**, incluindo fontes, scripts, shaders, SPIR-V/headers, objetos e executáveis. [Comprovação](artifacts/shader-next-readonly-20261011/hash-comparison.json). O status git fora de docs permaneceu igual: [comparação](artifacts/shader-next-readonly-20261011/git-production-comparison.json). O WIP anterior foi preservado.

## 2. Método e cobertura

**69/69 labels rc0**, em seis filas destacadas sequenciais. Seis labels de captura ISA/IR foram excluídos da performance. Preservadas 752 medianas de variante/fixture, 8.272 amostras e **1.504 verificações de paridade sem diferenças, não finitos ou corrupção do padding**. Performance: 699 medianas e 7.689 amostras. [Verificação agregada](artifacts/shader-next-readonly-20261011/verification.json).

Cada mediana interna tem 11 amostras após três aquecimentos; a ordem dos braços gira por iteração. Casos positivos e negativos relevantes foram repetidos em processos separados. Tabelas: mediana dessas medianas; “redução” é a mediana do percentual contra o baseline de cada processo. Pode diferir ligeiramente do percentual obtido dividindo as colunas. Faixas são mínimo/máximo entre processos, sem pretensão de intervalo de confiança.

Tempo GPU: queries Vulkan envolvendo dispatches. Tempo wall: CLOCK_MONOTONIC, begin/record/submit/wait, sem criação de pipelines, preenchimento ou comparação. Ambos no [CSV](artifacts/shader-next-readonly-20261011/summary.csv). Todos os SPIR-V novos passaram spirv-val; tile64, pair hoist e down hoist baselines recompilados correspondem aos SPIR-V de produção.

Fixtures sintéticas determinísticas: Q8 assinado, escalas não nulas, F16/F32. Oráculo: caminho GPU vigente, comparação de todos os elementos nos checkpoints inicial/final e canários além da saída. Não é nova validação CPU ou com pesos GGUF. Slots remotos Qwen começam zerados; sua igualdade não testa scratch reutilizado com dados antigos.

Segurança: vk-queue --detach + vk-test-guard, um run por vez, sem modelos residentes ou contexto longo. GTT máxima amostrada **0,229 GiB**, MemAvailable mínima **90.843 MiB**. Contador ampliado do wrapper **4→4** nos labels que o registram; pi-resume manteve três erros históricos de command submission. Nenhum fault/reset novo detectado; sem hardware-stop. [Estado final](artifacts/shader-next-readonly-20261011/resume-after.txt). Amostragem do guard não é máximo contínuo.

| Família | Shapes e condições |
|---|---|
| Qwen T4 | pair 2560→640, down 640→2560, E256, slots10, M17/65/83/128; uniforme, metade remota, skew em 16 experts e todos remotos |
| Q8 CM tile64 | 4096→1024 groups8; 4096→512, 8192→4096, 1024→16384, 1024→32768, 4096→1024 groups1; M16/64/80/83/128/256/512 conforme fila |
| QSA K-slice | peso completo 6144→2560, janela3072, F32; M17/64/83/128; entrada compacta e segunda metade com stride6144 |
| Revisão de fonte | F16 tiled RR/TR e atenção CM D2; sem nova medição dessas famílias |

## 3. S01 — prioridade principal: cargas adiadas no Qwen T4

Nos [pair hoist](../../vulkan/shaders/vk_qwen_moe_pair_q8_0_f32_t4_hoist.comp) e [down hoist](../../vulkan/shaders/vk_qwen_moe_down_q8_0_f32_t4_hoist.comp), o hoist converte pesos por pacote e os reutiliza entre quatro tokens. Contudo, gblk/ublk/wblk são **cópias completas de block_q8_0** antes desse loop, com muitos valores vivos.

A variante **lazy_u8** guarda referências aos blocos, lê a escala e carrega/converte bytes somente ao usar o pacote PK8. Preserva Q8 original, F32, RROWS2, TILE_M4, ordem i=0..31, epílogo escala×dot e árvore subgroupAdd. Sem cache F16 global, scratch maior ou mudança de quantização.

Cronômetro: **pair → SwiGLU → down**. Exclui gather/scan/scatter, tile-build, merge ponderado, comunicação e resto da camada.

| M / rotas | Processos | Baseline GPU ms | lazy_both GPU ms | Redução GPU | Faixa |
|---|---:|---:|---:|---:|---:|
| 128 / uniforme, 1.280 pares locais | 3 | 36,364253 | 33,811162 | **7,12%** | 6,96–7,14% |
| 128 / metade remota, 640 locais | 3 | 18,647070 | 16,651839 | **10,53%** | 10,46–10,80% |
| 128 / skew em 16 experts | 3 | 28,671516 | 25,931470 | **9,61%** | 9,56–9,65% |
| 83 / metade remota | 3 | 15,462138 | 14,681495 | **5,03%** | 4,78–5,18% |
| 65 / metade remota | 3 | 14,277006 | 13,938563 | **2,44%** | 2,30–2,51% |
| 17 / metade remota | 4 | 4,515399 | 4,662579 | **−3,22%** | −3,63 a −2,62% |

Wall M128: misto 18,966881→17,116956 ms; uniforme 36,840913→34,242347; skew 29,142150→26,406073. M17 regride também no wall: 4,693893→4,831622.

Separar pair/down importa. M128 misto: lazy_pair reduz 6,21%, lazy_down 4,38%; skew 6,79%/2,91%; uniforme 7,12%/~0,08%. M65: pair reduz 2,29%, down sozinho perde ~0,35%. Down não agrega o mesmo ganho em todas as rotas.

### ISA e controle da causa

| Pipeline | VGPRs | Máximo subgroups/SIMD | Código bytes | VMEM estáticas | Spill / LDS |
|---|---:|---:|---:|---:|---:|
| pair original | 256 | 4 | 18.528 | 212 | 0 / 0 |
| pair lazy_u8 | 112 | 9 | 7.704 | 84 | 0 / 0 |
| pair u16 por pacote | 112 | 9 | 8.328 | 84 | 0 / 0 |
| down original | 112 | 9 | 13.568 | 170 | 0 / 0 |
| down lazy_u8 | 64 | 16 | 5.408 | 58 | 0 / 0 |
| down u16 por pacote | 64 | 16 | 5.852 | 58 | 0 / 0 |

U16 pareceu bom inicialmente: redução M128 de 5,96% uniforme, 8,36% misto e 5,98% skew. **Manter bytes originais e adiar a carga ficou melhor:** 7,12%/10,53%/9,61%. Mesmas classes de VGPR/ocupação máxima e código menor apontam para o tempo de vida das cargas como proposta principal.

Assembly lazy usa global_load_i8; u16 usa global_load_u16 e extrações assinadas. VMEM é contagem estática: o loop novo executa instruções repetidamente. **Não significa queda equivalente de bytes lidos em runtime.** Ocupação máxima é limite do compilador, não ocupação medida. A atribuição à pressão de registradores/forma do código é interpretação sustentada pelos controles.

### Recomendação e limites

A descoberta recomendava medir pair e down separadamente, sem corte universal. A execução mediu M20/32/48/64: pair perde em M20/32, M48 ficou inconclusivo e M64 ganhou nos dois processos. Down perde em M20/32/48/64 e M65, e ganha primeiro em M83. O seletor agora promove pair desde M64 e down desde M83, somente para 2560→640/640→2560 com 10 slots. M17 e formas não medidas mantêm o hoist. `DS4_QWEN_MOE_Q8_T4_LAZY=0` desliga apenas a carga lazy para comparação/rollback; o default é automático.

Referências não inicializadas não podem ser dereferenciadas para linhas descartadas. RROWS2 e dimensões 640/2560 da bancada são divisíveis por oito; a API exige múltiplos de 32. Generalizando RROWS/dimensões, adicionar row-valid antes de **cada carga pelo ponteiro**. A variante genérica testada fez isso.

## 4. S02 — output_a: grupos independentes e dispatch único

Em ds4_vulkan.c, região 17044–17154, heads é convertido para F16 uma vez; oito dispatches tile64 recebem barreiras globais. Entradas/pesos somente leitura e grupos escrevendo fatias distintas de low permitem investigar sete barreiras internas ou **grid.z = n_groups**.

Groupz adiciona offsets de grupo a pesos/x/saída, preservando strides intercalados por token. Sem aumento de acumuladores/LDS: 96 VGPRs, LDS 5.120 bytes, máximo 6 subgroups/SIMD, como baseline.

| M | Processos | Baseline GPU ms | groupz GPU ms | Redução GPU | Faixa |
|---|---:|---:|---:|---:|---:|
| 64 | 3 | 1,590422 | 1,349684 | **15,07%** | 13,87–15,69% |
| 128 | 4 | 2,490913 | 2,600240 | **−4,43%** | −5,52 a −4,03% |
| 256 | 4 | 5,019778 | 4,843923 | **3,44%** | 2,95–3,87% |
| 512 | 3 | 10,082236 | 9,488428 | **5,86%** | 5,68–6,73% |

Wall M64: 1,685917→1,442604 ms; M256: 5,187547→5,136226; M512: 10,350523→9,825682. Em M256 melhora ~1% no wall, menor que GPU. M128 regride também: 2,586502→2,733695.

Nobarrier com oito dispatches: redução 14,07%/−7,40%/2,54%/6,53% em M64/128/256/512 nesta série. Outra série M256 confirmou ~2,86%. **Groupz não domina nobarrier em todo lote.** O escalonamento/cache muda; a causa da regressão M128 não foi isolada com contadores.

**Limite do controle:** nobarrier da bancada retira também a barreira inicial, pois x já vem do host e a referência terminou com wait. Produção deve preservar **conversão F32→F16 → primeiro grupo** e **último grupo → out_b**, retirando apenas sete barreiras internas. Não aplicar nobarrier indiscriminadamente; o controle inclui custo de uma barreira adicional à proposta segura.

Decisão de execução: `grid.z` é default automático em groups8, dimensão4096/rank1024 para M64 e M≥256; M128 continua no loop tile64 por regredir 4,43%. O teste integrado inclui conversão F32→F16, `output_a`, `out_b`, canários e paridade. M16/M83 seguem fora do seletor; o caminho CM exige M≥64 e múltiplo16.

## 5. S03 — K-slice F32: 4×12 em caudas medidas

Dez variantes RR/TR contra **3×16** vigente: 2×32,4×8,4×12,4×16,5×8,6×8,2×16,3×8 e controle u16, com contrato F32 preservado.

| M / entrada | Processos | 3×16 GPU ms | 4×12 GPU ms | Redução GPU |
|---|---:|---:|---:|---:|
| 17 / compacta | 3 | 0,304138 | 0,282617 | **7,08%**, faixa 7,03–7,15% |
| 83 / compacta | 4 | 1,134296 | 1,108988 | **2,23%**, faixa 2,05–2,52% |
| 64 / compacta | 1 | 0,851658 | 0,894780 | **−5,06%** |
| 128 / compacta | 1 | 1,645607 | 1,695742 | **−3,05%** |
| 128 / stride6144, offset3072 | 1 | 1,642841 | 1,701914 | **−3,60%** |

Positivos repetiram saída bit-exata, incluindo bloco parcial por token. Economia **~0,022 ms em M17 e ~0,025 ms em M83 por matvec**: pesar chamadas/camadas antes de priorizar sobre S01.

Decisão de execução: RR4/TR12 promovido automaticamente apenas na shape compacta QSA 6144→2560, janela3072, M17/M83 e offset zero. O restante mantém a geometria anterior. O ganho M83 é pequeno (~1,4–2,6% no wrapper, conforme offset/série); no M17 a promoção troca o caminho escalar anterior por token-tiled e mede ~4×. Ambas as janelas foram comparadas bit a bit. U16 regrediu e não foi promovido.

## 6. Hipóteses negativas ou secundárias

### Tile64: janela K e epílogo global

Grouped4096→1024, groups8, M256, quatro processos da primeira série:

| Variante | GPU ms | Variação de tempo |
|---|---:|---:|
| KT128 / epílogo LDS atual | 5,007956 | referência |
| Store direto, prefixos completos16 | 5,054584 | **+0,98%** |
| KT64 | 5,629196 | **+12,30%** |
| KT256 | 7,581425 | **+51,28%** |
| KT512 | 11,725519 | **+133,92%** |
| Store direto + KT256 | 7,570765 | **+51,03%** |

KT64: LDS 3.072 bytes, 80 VGPRs; KT256: LDS 9.216; KT512: LDS 17.408. Aumentar K reduz sincronização por bloco, mas limite de subgroups/SIMD cai de 6 para 4 e 2 e o custo medido cresce. Store direto mantém LDS 5.120 pelo fallback de cauda e 96 VGPRs. Menos barreiras no fonte não bastou.

Outros shapes no CSV. Pequenas vantagens pontuais de KT64/store direto, como KT64 ~2,6% no grouped M512 da primeira passagem, não sustentam novo default. Manter KT128/epílogo no shape principal; não declarar todos os shapes equivalentes.

### Qwen: linhas/pacotes maiores

Sweep RROWS2/3/4 e PK4/8/16 com arrays para quatro linhas e row-valid em cada acesso. Nenhuma geometria ampliada superou lazy R2/PK8 nas três fixtures M128 principais. Misto: lazy 16,604188 ms; R2/PK16 16,755997; R3/PK8 20,126761; R4/PK16 17,942210.

Guard_r2p8 genérico ficou 17,426551 ms, mas também muda limites dos arrays: **não isola só o guard**. Não recomendar remover guard. Manter variante simples para dimensões elegíveis, com validade explícita quando necessária.

### Fusão pair→SwiGLU

Mid/down bit-exatos nas fixtures, alpha1/limit0 e expressão vigente. Fundir pair original reduziu em M128 somente ~0,39% uniforme /0,74% misto /0,45% skew. Com lazy, uma passagem deu ~0,41–0,47% incremental GPU sobre lazy_both; wall misto não melhorou.

Secundária: elimina dispatch/tráfego gate/up, mas muda buffers materializados. Preservar dumps/diagnósticos/consumidores de gate/up, slots remotos/scratch reutilizado e medir cadeia completa. Não juntar à primeira experiência S01.

### Grid exato após bound implementado

Exact_grid: ~1,52% menos tempo M128 misto, ~0% uniforme, ~0,78% skew. Count preparado no host fora do timer: **limite experimental**, não ganho de despacho indireto integrado.

Possível integração: count do tile-build, dispatch indireto, visibilidade COMPUTE_SHADER write→DRAW_INDIRECT command read e uso adequado dos buffers. Readback síncrono pode apagar ganho. Prioridade abaixo das cargas adiadas; manter bound atual até medir preparação completa.

## 7. Revisão sem novo ganho demonstrado

- **F16 tiled RR/TR:** manter seletores/contratos atuais. Histórico já mostrou outliers de geometria não sustentados; sem nova medição para trocá-los.
- **Atenção CM D2:** comp_hi/subgroupMax uniforme permanecem essenciais. Top-k/cmask podem deixar blocos sem elemento visível nas duas passagens. União/bitmap por tile pode evitar trabalho, mas inclui custo de construção. Hipótese de contexto longo/indexado: faltam histograma e perfil headless. Preservar máscaras, ordem e barreiras uniformes; sem prioridade demonstrada em ctx2048.
- **D3 INT8 WMMA/Q4 F16 Qwen:** não reabertos. Resultados negativos/condicionais anteriores seguem válidos; sem contrato/evidência nova para promoção.
- **Gather/tile-build/merge:** fora do timer Qwen. All-remote sintético não é latência de camada real; variou bastante entre harnesses. Ranking usa trabalho local e repetições.

## 8. Hipóteses ainda fora de promoção

S01/S02/S03 foram implementados com seletores automáticos depois de funcionarem e vencerem nos shapes indicados; as restrições acima fazem parte da decisão. Fusão SwiGLU, grid indireto, atenção esparsa, F16, D3 e Q4 ficam fora: não houve medição integrada suficiente que prove ganho, ou os controles foram neutros/regrediram. Não ampliar os seletores por extrapolação.

Gates para implementação futura:

- Uma mudança por braço; build/rollback, flags e batch explícitos.
- Paridade com pesos reais, saída completa, não finitos/canários e contrato CPU vigente; sem conversões/reduções algébricas inadvertidas.
- Qwen: gather→tile-build→pair→SwiGLU→down→merge, remotos/skew, caudas, reutilização e dumps. DeepSeek: conversão→output_a→out_b, cache/estado/trajetória. K-slice: ambas as janelas, TP/QSA, continuação/REPL.
- E2E A/B alternado de pelo menos 4+4, gate de faults local/remoto, GTT drenada e nenhum evento de kernel aceito como amostra limpa.
- Números finais no **8700G/8700G**, split 50. Par 8500G pode validar funcionamento e fornecer números parciais rotulados, sem orientar balanceamento futuro. Não extrapolar bancada para prefill.

## 9. Evidências

[README](artifacts/shader-next-readonly-20261011/README.md), [resultados por label](artifacts/shader-next-readonly-20261011/results.csv), [resumo](artifacts/shader-next-readonly-20261011/summary.csv), [amostras](artifacts/shader-next-readonly-20261011/samples.json), [ISA](artifacts/shader-next-readonly-20261011/isa-summary.json), [verificações](artifacts/shader-next-readonly-20261011/verification.json), [preservação](artifacts/shader-next-readonly-20261011/hash-comparison.json).

Filas: queue-tile, queue-qwen, queue-kslice, queue-followup, queue-geometry, queue-tail-confirm, com estados/logs correspondentes. Nenhuma ficou viva ou pendente. Artefatos de pesquisa isolada, não implementação do próximo lote.

## 10. Execução e promoção — 2026-10-11

Após o pedido de execução, os três candidatos vencedores foram integrados em `ds4_vulkan.c` e promovidos como seletores automáticos. Os shaders novos são `vk_qwen_moe_pair_q8_0_f32_t4_lazy_u8.comp`, `vk_qwen_moe_down_q8_0_f32_t4_lazy_u8.comp` e `vk_matvec_q8_0_coopmat_tile64_groups.comp`; Makefile e headers/SPIR-V foram atualizados. `make -j16 vulkan-incremental tests/test_vulkan_parity tests/test_kslice` terminou com rc0; os três SPIR-V passaram `spirv-val --target-env vulkan1.3`.

| Caminho promovido | Seletor automático | Prova e tempo no wrapper local 8700G |
|---|---|---|
| Qwen T4 lazy Q8 | Forma 2560→640→2560, 10 slots; pair M≥64, down M≥83. `DS4_QWEN_MOE_Q8_T4_LAZY=0` desliga somente a carga lazy. | 121 checks, 0 falhas; bit-exato nos tensores completos/canários em M64/M83. Logs confirmam pair M64 e pair+down M83. Cutoff medido: pair perde em M20/32, M48 inconclusivo, ganha 2,29% em M64; down perde até M65 e ganha desde M83 (1,30% em M83; 4,38% em M128 misto). |
| `output_a` groupz | groups8, group_dim4096, rank1024, M64 ou M≥256; M128 fica no loop tile64. `DS4_VK_Q8_OUTA_GROUPZ=0` restaura o loop. | 226 checks, 0 falhas, memcmp/canários; wrapper completo inclui packing F32→F16 e `out_b`. Quatro processos A/B: speedup mediano por processo 1,1248× em M64 (10,8–16,2%) e 1,0199× em M256 (0,27–3,10%); candidato venceu nos quatro processos para ambos. |
| QSA K-slice RR4/TR12 | Shape compacta 6144→2560, janela3072, M17/M83, `x_stride=3072`, offset zero. Outras formas mantêm o seletor vigente. | Saída bit-exata nas duas janelas. M17 sai do antigo escalar para token-tiled: 4,01×/4,01× nos offsets 0/3072. M83 contra RR3/TR16: 1,020×/1,014× nos dois offsets na repetição final; série original deu 1,026×/1,024×. |

A comparação Qwen foi corrigida para usar o **R2 hoisted anterior** como baseline e desligar apenas lazy; o controle anterior R2=0 misturava geometrias. O kill switch não é necessário para obter o caminho novo. Logs de produção agora identificam pair, down e RR4/TR12 separadamente para que a seleção efetiva possa ser auditada em TP.

Para confirmar os wrappers com o binário final, a fila destacada [wrapper-validation-final](artifacts/shader-next-readonly-20261011/queue-wrapper-validation-final.queue) concluiu todos os labels com rc0; logs em `state-wrapper-validation-final/`. O A/B distribuído usou o novo binário em cópia temporária `/root/ds4-cluster/audit-shader-next-20261011/ds4` no worker 8500G; o executável ativo e o backup do worker não foram substituídos. A cópia local e a remota mediram o SHA256 `722d271bd1df5b759799d5271d789291391fb4827149e42c94944bc07a4744f4`.

A fila destacada [TP E2E](artifacts/shader-next-readonly-20261011/queue-tp-e2e-partial-final-20261011.queue), estado `state-tp-e2e-partial-final-20261011/`, executou 26 labels: 25 rc0 e uma captura de controle falhou no gate de fault. Foram 4+4 medições por braço em cada modelo, mais warmups e 4 dumps por modelo. Todos os 16 labels de performance passaram, com zero delta de ring reset e zero delta de command submission. Os logs dos dois nós confirmam pair/down lazy e QSA RR4/TR12 nos labels ON de Qwen, e `grid.z` nos labels ON de DeepSeek.

No Qwen, a mediana de prefill foi **20,985 t/s OFF → 23,145 t/s ON (+10,29%)**. As quatro saídas de texto tiveram o mesmo MD5. Os quatro dumps de 32 tokens tiveram MD5 `bff595848489d263c42fe17a2636a55f`; a trajetória, top-8 e logits top-20 foram idênticos entre braços. Nos dois nós, o run ON ativou pair e down em M128 e RR4/TR12 em M83; o controle manteve R2 hoisted e RR3/TR16.

No DeepSeek, a mediana de prefill foi **33,725 t/s OFF → 33,825 t/s ON (+0,30%)**; os quatro pares alternados ficaram mais rápidos com o seletor. O wrapper `output_a` local havia medido +1,99% em M256 e +12,48% em M64, vencendo em todos os quatro processos de cada shape. A trajetória E2E entre referência limpa e candidato manteve os 32 tokens, top-8 inicial 8/8, sem não-finitos; uma comparação teve drift máximo do token selecionado 0,046 e top-k 0,076, abaixo do limite vigente 1,5. Outro dump OFF e um ON foram byte a byte iguais (`abfab4080fa819db295647758c8f7259`).

**Falha ambiental do braço de controle:** `deepseek-dump-off-4` marcou `FAIL:leader-cs-submission-memory`, com dois erros `Not enough memory for command submission` no líder; uma repetição destacada após drenagem reproduziu os mesmos dois erros. Ambas usaram `DS4_VK_Q8_OUTA_GROUPZ=0`; o worker teve delta zero. Os picos amostrados foram 80,562 GiB de GTT e MemAvailable mínima de 7.991/8.039 MiB; não houve ring reset. O contador amdgpu acumulado foi de 3 para 7. Os dumps ainda foram gravados e coincidiram com o OFF limpo, mas esses dois labels não contam como execuções limpas. Nenhum run ON apresentou fault. O limite desktop atual (82 GiB/5.000 MiB) não impediu esta falha nessa faixa; investigar e recalibrar o guard antes de outra campanha longa. Evidência completa, incluindo a repetição, está em `artifacts/shader-next-readonly-20261011/tp-e2e-partial-8700g-8500g-20261011/` e `tp-e2e-retry-8700g-8500g-20261011/`.

Conclusão: os três seletores seguem promovidos automaticamente porque ganharam nos wrappers completos, passaram os gates numéricos e de trajetória, e os braços ON foram mais rápidos nos A/B integrados. A falha reprodutível pertence ao controle OFF durante uma captura de diagnóstico, não a um label ON; ela permanece explícita como limite desta qualificação. Nenhuma destas taxas qualifica o par alvo 8700G/8700G.

Resumo estruturado dos labels, velocidades, trajetórias e faults: [tp-e2e-summary.json](artifacts/shader-next-readonly-20261011/tp-e2e-summary.json). Handoff da implementação: [HANDOFF-2026-10-11-execucao-novos-shaders.md](../handoffs/HANDOFF-2026-10-11-execucao-novos-shaders.md).

Negativas e condicionais não foram implementadas: M128 do `output_a`, pequenos M do Qwen lazy, geometrias K-slice fora de M17/M83, aumento de janela K, store direto, u16 no K-slice, fusão SwiGLU/grid indireto, atenção esparsa, F16/D3/Q4. Não demonstraram ganho robusto suficiente nos contratos medidos.
