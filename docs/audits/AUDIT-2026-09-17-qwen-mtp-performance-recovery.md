# Qwen MTP: auditoria de desempenho e plano para obter ganho real

Data da auditoria: 2026-09-17, conforme o ambiente da sessão. Os handoffs e
artefatos examinados usam o rótulo 2026-09-18; esses nomes foram preservados.

**Conclusão: a implementação atual perde, mas o encerramento da investigação
de small-M não é sustentado pelas evidências.** O experimento rejeitado não
exercitou um verifier especializado em M=2..5. Vários caminhos de reutilização
de pesos só são habilitados a partir de 16 ou 32 tokens; QSA continua por linha;
o tier exato calcula o head inteiro uma vez por linha. O teste demonstra que
o executor existente com replay é inadequado. Não estabelece um teto de 8%
para outra implementação.

O trabalho necessário é completar a parte econômica do verifier: **amortizar
as projeções que compartilham pesos, produzir snapshots dentro da recorrência,
reduzir o custo do predictor e medir o ciclo completo contra OFF real**.
O primeiro objetivo deve ser K=1 com ganho líquido reproduzível de pelo menos
10%. A viabilidade desse objetivo ainda precisa de microbenchmarks e A/B;
esta auditoria não afirma que o ganho já existe ou que qualquer hardware o
garantirá.

## 1. Escopo e evidências novas

Foram auditados `plan_mtp.md`, os dois handoffs negativos, código do target,
predictor, transações, kernels/seletores Vulkan, runners EP, implementação
ds4/Metal e checkout local do llama.cpp. Reanalisei os logs arquivados;
**não executei nova inferência GPU/EP nem alterei runtime, pesos ou defaults**.
Os testes de paridade GPU citados abaixo são evidências históricas.

Entregáveis reproduzíveis desta auditoria:

- [Reanálise dos logs](artifacts/qwen-mtp-performance-20260917/recheck.py):
  calcula somas, médias, distribuição de aceitação, custos e orçamentos.
- [Resultados e hashes](artifacts/qwen-mtp-performance-20260917/recheck.json):
  oito células single, quatro EP e seus controles. O throughput reconstruído
  dos ciclos exatos coincide com o resumo de geração, dentro do arredondamento.
- Comparação byte a byte: os quatro `tier-exact-k*.stdout` iguais ao OFF;
  os quatro `tier-replay-k*.stdout` diferentes.
- Inspeção dos seletores: Q5/Q6 token-tiled, Q8 token-tiled, shared Q5 reuse,
  QSA batch e IQ2 decode-reuse não entram em M=2..5 nas condições detalhadas
  na seção 4. Isso explica por que chamar `eval_batch` não testa a arquitetura
  que o plano pretendia.
- Auditoria do controle EP: predictor ativo e milhares de linhas de timing
  por layer. Sua medição continua diagnóstica, não é campanha de promoção.

Referência ds4: HEAD `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b`, com worktree
extensamente modificado. Os hashes completos estão no JSON; principais:

| Arquivo | SHA-256, prefixo |
|---|---|
| `ds4.c` | `69c980cbc8f1b500` |
| `ds4_vulkan.c` | `832fc29dd3ce4d63` |
| `ds4_qwen4exp.c` | `dc417b883cdd5b4d` |
| `ds4_tp.c` | `856fb7d03cb99b939` |
| `ds4_metal.m` | `dbc87a49562aca91` |

As linhas de código citadas se referem a esse worktree. O binário do teste
de replay era outro; sua implementação foi removida. Os detalhes do replay
dependem do [handoff arquivado](../handoffs/HANDOFF-2026-09-18-qwen-mtp-batch-verify-negative.md),
dos runners e dos logs, não de uma inspeção de uma função ainda presente.

Para repetir a análise, a partir da raiz do repositório:

```bash
python3 docs/audits/artifacts/qwen-mtp-performance-20260917/recheck.py > /tmp/qwen-mtp-recheck.json
```

O script apenas lê fontes e logs; requer Python 3, sem dependências externas.
O JSON também registra hashes dos arquivos de referência locais do llama.cpp,
quando esse checkout está disponível.

## 2. O que aceitar e o que corrigir nos handoffs

| Afirmação | Avaliação |
|---|---|
| O tier exato atual é mais lento que OFF | Confirmada pelos logs e pelo custo do código |
| O executor de prefill com replay não pode ser promovido | Confirmada: divergência e custo negativo |
| O verifier exato atual perde mesmo com draft grátis e aceitação perfeita | Limite condicional útil para essa implementação; não é limite físico do MTP |
| Prefill de lote grande sugere diretamente verify 2× mais rápido | Extrapolação indevida: tamanho, seletores, reutilização e estado diferem |
| 512 experts/top-10 implicam aproximadamente 1,05 usos por expert | Só sob uma hipótese probabilística não medida; não descreve necessariamente o router real |
| Small-M, recorrência e QSA só podem recuperar os 0–8% observados | Não demonstrada: os kernels/schedules necessários não foram testados |
| Reduzir draft não altera a conclusão | Verdade se o verifier continuar igual; falso como justificativa para excluir uma otimização combinada |
| EP não pode ganhar porque a aritmética é a mesma | A aritmética é um custo, mas amortização de gates e mudanças locais devem entrar no modelo conjunto |

Não é necessário discordar dos resultados para discordar do encerramento.
Também não convém repetir o grupo com replay esperando outra resposta.

### 2.1 A conta dos experts não substitui um histograma

O handoff usa escolhas uniformes independentes com reposição. O router faz
top-10 sem repetição dentro de cada token. Mesmo sob uniformidade e
independência **entre tokens**, a referência mais adequada é:

`E[experts distintos] = 512 × (1 − (1 − 10/512)^M)`.

Em M=5 isso dá 48,08 experts distintos e 1,040 seleções por expert distinto.
A pequena diferença para 1,05 não muda o argumento sob essa hipótese.
O problema central é **assumir a hipótese como medição**: tokens vizinhos,
experts frequentes e especialização por layer podem produzir sobreposição.

Há inclusive evidência anterior de distribuição não uniforme no próprio
repositório: o [histograma de prefill](../handoffs/HANDOFF-2026-09-13-qwen-prefill-oracle-round2.md)
registrou média não nula de 5,8 em M=128, enquanto a referência uniforme dá
2,72. É outro prefixo/caminho e anterior ao conserto; não deve ser importado
como taxa de MTP. Serve para mostrar que uniformidade não é uma lei do modelo.

Medir os IDs reais `[ciclo, layer, row, slot]`, histograma `m_e=1..M`, união
de experts e interseção entre linhas consecutivas. Separar caminhos aceitos
e sufixos rejeitados e, no EP, ownership/rank. O diagnóstico existente
`qwen_vulkan_moe_analysis_record` (`ds4.c:58073`) já lê os IDs, mas agrupa
1–3 no mesmo bucket, perde a ordem e não instrumenta automaticamente o
verifier exato inteiro. Precisa de uma captura própria para esse uso.

**Mesmo se não houver reutilização de expert algum, continuam compartilhados
os pesos de GDN, QSA, HC, shared expert, router e head.** O ganho global não
depende exclusivamente da reutilização dos routed experts. O perfil histórico
de decode em [ctx128/2048](../handoffs/HANDOFF-2026-09-10-qwen-post-qsa-differential-rerank.md)
colocava routed MoE perto de 24–25% do wall, não 100%. Esses percentuais
precisam ser refeitos no decoder corrigido; não são orçamento atual.

## 3. Quanto precisa melhorar

Definições: K propostas, M=K+1 linhas target, A propostas aceitas, c tokens
efetivamente retidos após limite/EOG/frontend. Sem truncamento, c=1+A.
O token de correção/bonus fica pendente para o próximo ciclo; não somá-lo
novamente no denominador.

Para uma campanha completa:

`speedup = T_OFF_por_token × Σc / ΣT_ciclo`.

Para estabelecer um orçamento estacionário, seja V o verifier e H todo o
resto: draft, B0, readbacks/resultados, restore, repair, protocolo e frontend.
Para ganho de fator s:

`E[V] < T_OFF × E[c] / s − E[H]`.

Usar somas/médias compatíveis, não somar medianas independentes. As linhas
abaixo usam os ciclos dos logs `tier-exact`, OFF 14,76 t/s (67,751 ms/token)
e o H observado. Limites são **projeções**, mantendo aceitação/custos externos
constantes; não medições de uma versão otimizada.

| K | Ciclos | ΣA | Σlinhas target | E[c] | V atual ms/ciclo | H atual ms/ciclo | V para empatar | V para +10% | Redução de V para +10% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 138 | 118 | 276 | 1,855 | 141,37 | 16,35 | <109,33 | ≤97,91 | 30,7% |
| 2 | 104 | 152 | 311 | 2,462 | 208,27 | 31,62 | <135,15 | ≤119,99 | 42,4% |
| 3 | 87 | 169 | 346 | 2,943 | 275,41 | 45,43 | <153,93 | ≤135,81 | 50,7% |
| 4 | 75 | 181 | 374 | 3,413 | 342,83 | 57,88 | <173,37 | ≤152,35 | 55,6% |

M encolhe perto do limite; por isso Σlinhas pode ser menor que ciclos×(K+1).
Throughputs reconstruídos: 11,762 / 10,261 / 9,171 / 8,518 t/s.

Distribuição A=0..K, por K:

| K | Contagens por profundidade aceita |
|---:|---|
| 1 | 20, 118 |
| 2 | 21, 14, 69 |
| 3 | 17, 15, 11, 44 |
| 4 | 16, 9, 11, 6, 33 |

O primeiro alvo deve ser **K=1**. Sua boa primeira aceitação já está presente;
é preciso remover cerca de 32 ms do verifier para empatar, 43,5 ms para +10%
com H constante. K=4 precisa economizar aproximadamente 190,5 ms para +10%.
Começar em K=4 aumenta muito o trabalho requerido antes do primeiro ganho.

Reduzir o draft também importa: em K=1 seu custo médio é 10,71 ms. Se cair
para 3 ms mantendo aceitação e os demais custos, o teto de V para +10% sobe
de 97,91 para 105,62 ms. Isso não salva V=141,37, mas reduz a exigência sobre
os kernels. A otimização é conjunta.

Um modelo de Amdahl útil para os experimentos é
`V(M) = C_fixo + C_denso(M) + C_routed(M) + C_estado(M) + C_head(M)`.
Como ilustração, se 25% de T_OFF permanecesse linear e os outros 75%
fossem perfeitamente amortizados, M=2 custaria 1,25×T_OFF antes dos extras.
Não é previsão; apenas demonstra por que a hipótese de experts sem
sobreposição, sozinha, não prova impossibilidade.

## 4. Auditoria do caminho crítico

### 4.1 O tier exato tem ordem por layer, mas continua calculando por linha

`qwen_vulkan_executor_eval_verify` (`ds4.c:71478`) faz loop por layer e,
internamente, por token: HC, QSA/GDN, MoE, combine e cópias. O head também
chama matvec com `n_tokens=1` para cada linha. Isso preserva a trajetória
M=1, mas não amortiza as leituras/dequantização dominantes.

O tier `qwen_vulkan_executor_eval_verify_band` (`ds4.c:72067`) é uma base
melhor para evoluir: mantém buffers com M linhas e tem política por primitiva.
Entretanto, `conv` prepara a banda e chama a recorrência com `(1,t)` para
cada linha (`ds4.c:72398`). Isso também mantém `ssm_out` por linha. O bloco
`moe` une routed e shared na mesma escolha (`ds4.c:72511`): se a cadeia
batched routed não qualifica, o shared perde junto a oportunidade de batching.

**Mudança necessária:** separar as políticas por custo: frontend GDN,
recorrência, ssm_out, frontend QSA, consumer QSA, HC, router, routed experts,
shared expert e head. Manter routed M=1 exato enquanto as projeções densas
são amortizadas. Não fazer a exatidão do MoE batch bloquear todo o projeto.

### 4.2 O grupo de prefill não é um teste de kernels small-M

| Operação | Seletor atual | Consequência em M=2..5 |
|---|---|---|
| Q5_K×Q8_K | `ds4_vulkan.c:3705`: token tile só M≥16 | Dispatch tradicional tem dimensão y por token |
| Q6_K×Q8_K | `ds4_vulkan.c:3800`: token tile só M≥16 | Não testa reutilização token-tiled small-M |
| Q8_0, HC/shared | `ds4_vulkan.c:3058`: token tile só M≥32; fallback tiled também ≥32 | M linhas continuam no matvec tradicional |
| Shared Q5, tile de 4 | `ds4.c:57088`: wrapper exige M≥16; API baixa aceita múltiplos de 4 | Nem M=4 usa essa oportunidade pelo wrapper atual |
| Shared gate/up token-tiled | `ds4.c:57105`: M≥32 | Caminho fused por linha nos tamanhos de verify |
| QSA batch | `ds4.c:65310`: M≥16, ≤128 e alinhado em 16 | `eval_batch` cai no loop completo QSA por linha |
| IQ2 decode-reuse | `ds4_vulkan.c:5786`: M≥16 antes de aplicar `m_e≥4` | Nem um expert repetido em 4/5 linhas ativa esse kernel |
| IQ4 transient WMMA | M≥16 e threshold por expert atualmente 8 | Não atende M≤5; não basta baixar um threshold |
| Head do verifier exato | `ds4.c:71701` e sequência final | M projeções Q4_K do vocabulário inteiro |

“Rows4” pode significar quatro **neurônios de saída**, não quatro tokens.
O shader Q4 de head, por exemplo, usa `tok=gl_WorkGroupID.y`. Contar um
dispatch batched sem examinar esse mapeamento superestima a amortização.

O repositório já contém Q5/Q6 token-tiled com TM por especialização e Q8 com
TR/RR por especialização. São pontos de partida para TM/TR=2,3,4,5 ou tiles
2/4 com cauda protegida. **Não basta remover os guards de produção**: medir
ocupação, spills, LDS, número de workgroups e igualdade com o M=1. Um tile
16 preenchido artificialmente pode fazer trabalho demais para M=2.

O A/B rejeitado também comparou trajetórias diferentes: K≥2 parou em 21
tokens contra 256 do controle. Não é uma comparação de custos em entradas
idênticas por todos os ciclos. Sua piora é real, mas os 0–8% não são uma
curva limpa de cada família de operadores.

### 4.3 Estado recorrente: leituras e cópias evitáveis

O estado GDN tem 108 MiB; com histories, cada banco intermediário tem
118.038.528 bytes, aproximadamente 112,57 MiB. Há cópia para B0
(`qwen_mtp_tx_capture_bank`, `ds4.c:68814`), cópias de prefixos depois das
recorrências e cópia de volta no restore (`ds4.c:68858`). O campo
`verify_snapshot_bytes` conta apenas os bancos intermediários: não inclui
B0, restore nem ambos os lados de uma cópia.

O shader `vk_gdn_recurrence_prefill_col4.comp` já mantém um fragmento de
estado nos registradores e avança os tokens em ordem. Falta o contrato de
escrita de cada prefixo necessário, com a aritmética qualificada do decode.

Proposta em dois passos:

1. Adicionar saídas B1..BM à recorrência temporal, gravadas a partir dos
   registradores após cada token. Remover cópias de estado após cada linha.
   B0 permanece preservado. Manter restore por cópia inicialmente.
2. Tornar bancos selecionáveis por índice/ponteiro: o estado aceito vira
   entrada imutável do próximo ciclo, e os novos prefixos escrevem em outros
   bancos. Eliminar B0 copy e restore copy quando a integração de ownership
   estiver validada. Ajustar também reset/save/load e views persistentes.

Para estimar tráfego lógico, isolando o estado S e assumindo leitura/escrita
integral: o caminho atual faz aproximadamente `4×M×S` bytes por ciclo
(recorrências + B0 + capturas), antes do restore. A versão com B0 imutável e
prefixos diretos aproxima-se de `(M+1)×S`. Isso não é medição de DRAM nem
promessa de latência: cache, armazenamento dos outputs e outros operadores
também contam. O ganho é de tráfego; os snapshots necessários não desaparecem.

Histories GDN/PLE podem ser reconstruídas das entradas brutas e B0, como
`qwen_verify_history_prefix_copy` já faz. Não inverter a recorrência, não
substituir estado F32 por BF16 e não copiar KV proporcional ao contexto.

### 4.4 Predictor: cabeça grande e caminho de referência ainda no ciclo

`mtp_gpu_moe` (`ds4.c:68085`) aloca buffers host, lê o router, escolhe experts
na CPU, lança gate/up/down por expert, lê dez saídas e soma no host.
`qwen_mtp_session_draft_ex` (`ds4.c:68718`) lê todos os logits e faz argmax
na CPU. Isso introduz sincronizações em cada proposta e no teacher forcing.

O head Q8_0 possui exatamente `248320×(2560/32)×34 = 675.430.400` bytes
de pesos. A dimensão confirma o custo potencial de banda; a atribuição de
“90% do draft” vem do handoff e ainda deve ser fechada com tempos de etapas.
Retirar só o readback de aproximadamente 0,99 MB de logits não retira a
leitura dos aproximadamente 675 MB de pesos.

As mudanças úteis são distintas:

- Router, seleção, reduction routed/shared e argmax residentes na GPU;
  buffers persistentes e retorno compacto `(token, valor, margem)`.
- Kernel Q8 selected para os dez experts, evitando múltiplos submits e a
  soma CPU. Reutilizar a infraestrutura, preservando tipos e ordem numérica.
- Teacher forcing de priming/repair em banda, sem head, com R verdadeiro.
  Hoje `qwen_mtp_session_repair` (`ds4.c:69467`) executa c−1 passos sem head.
  Propostas recursivas não podem ser simplesmente batched como independentes.
- Head draft compacto/requantizado, como extensão explícita além do marco
  inicial de `plan_mtp.md`; detalhamento na seção 6.

O priming também precisa de orçamento: otimizar apenas tok/s de decode pode
deixar a experiência total pior em respostas curtas ou prompts longos.

### 4.5 Instrumentação e comparação EP precisam de correção

O manifesto `coding-off-manifest.txt` mantém `DS4_MTP_SPEC_DISABLE=1` e o
runner passa `--mtp` via `LEADER_MTP`. O disable é verificado no CLI;
`qwen4exp_cpu_eval_token` chama `qwen_mtp_session_prime_rows` sempre que há
predictor (`ds4.c:72866`). **O OFF de 14,45 t/s é OFF de especulação com
teacher forcing, não OFF puro.** Isso tende a facilitar artificialmente
a comparação do ON; não explica ou elimina a perda observada.

O mesmo sweep liga `DS4_QWEN_TP_EP_TRACE=1`: contei 12.240 linhas de timing
por layer no OFF; 13.056 / 14.064 / 15.936 / 16.752 em K=1..4. A carga de
logging varia com as linhas target. O runner se identifica corretamente como
diagnóstico favorável, mas seus resultados não encerram a campanha EP.

Outros ajustes de contabilidade:

- `verify_ms` em `qwen_mtp_tx_verify_run` (`ds4.c:69027`) termina antes da
  cópia de R, leituras de resultados e reconstrução de metadados.
- `repair_ms` agrega select/restore e teacher forcing; não isola nenhum deles.
- Single deixa aproximadamente 2,5–2,6 ms/ciclo fora de draft/verify/repair.
  Medir esses intervalos antes de atribuí-los a CPU, rede ou cópia.
- `cycle=0` em todos os traces single não identifica ciclos: usar contador
  monotônico. A reanálise atual usa ordem e posição n.
- `tier=batch` não distingue default, band e políticas efetivas. Registrar
  executor, primitivas, kernel IDs, M real e motivo do fallback.
- Os runners de replay antigos agora executam silenciosamente o default
  porque a flag foi removida. Não usá-los em novos A/B; exigir confirmação
  do tier efetivamente executado e exit status de cada célula.

## 5. O que aprender com llama.cpp e ds4/Metal

### 5.1 llama.cpp: pequenas colunas e estado com snapshots

Checkout examinado: `/home/terminator/llama.cpp`, HEAD
`159b741427337a2e9a58b08121001545d66b5825`. O backend Vulkan tem modificações
locais; portanto a referência é o checkout inspecionado, não uma promessa
de comportamento do upstream atual. Os arquivos do driver MTP e de estado
mencionados aqui não apareciam modificados na inspeção.

| Referência local | Técnica observada | Aplicação ao ds4/Qwen |
|---|---|---|
| `ggml-vulkan.cpp:389,8012,10313` | `mul_mat_vec_max_cols=8`; pipelines por `num_cols`; seleção explícita para matriz pequena | Construir família M=2..5 em vez de reutilizar threshold de prefill |
| `vulkan-shaders/mul_mat_vec_q5_k.comp`, `mul_mat_vec_q6_k.comp` | Acumuladores por `NUM_COLS`, decodificação de pesos fora do loop de colunas | Reutilizar pesos mantendo um acumulador e a ordem do decode para cada token |
| `src/models/delta-net-base.cpp:563` | GDN recebe K slots e exporta snapshots para o cache recorrente | Estado/prefixos como outputs do operador |
| `vulkan-shaders/gated_delta_net.comp:116,173` | Recorrência avança tokens nos registradores e escreve snapshots por slot | Eliminar materialização e recópia do estado por token |
| `src/llama-memory-recurrent.cpp:193` | Rollback limitado por índice de snapshot | Seleção de estado por banco, com contrato de ownership |

No driver `common_speculative_impl_draft_mtp`, `pending_h` e `verify_h`
preservam o alinhamento dos resíduos; `process()` prepara teacher forcing em
lote sem logits; há opção de sampling no backend e truncamento por confiança.
Esses mecanismos sugerem otimizações de execução e política, sem dispensar
o repair com R verdadeiro. [Referência pública do driver](https://github.com/ggml-org/llama.cpp/blob/master/common/speculative.cpp).

Não copiar diretamente a matemática/quantização do llama e esperar bit-exact
com ds4. O oráculo estrito de cada modo continua sendo o próprio target M=1.
Também não há nesta auditoria um benchmark llama MTP equivalente em 780M;
as referências acima são evidência de arquitetura implementável.

### 5.2 ds4/Metal: head próprio e tratamento econômico do prefixo

O grafo chamado “metal” reside em grande parte em `ds4.c` e também atende
outros backends. Seus contratos de modelo são diferentes do Qwen híbrido.

- `metal_graph_verify_suffix_tops_impl` (`ds4.c:38632`) executa camadas em
  banda e inclui head batched e redução de top IDs antes de encerrar comandos.
- `metal_graph_output_logits_head_matmul` (`ds4.c:28619`) trata lotes pequenos
  explicitamente, inclusive padding para oito linhas para o head Q8 exato
  quando há capacidade. É uma estratégia localizada em uma projeção sem
  estado, não autorização para inserir tokens falsos no transformer.
- O ciclo compara prefix capture com snapshot+replay (`ds4.c:93745`), e tem
  commit de prefixo sem replay. Mostra que esses custos são escolhas de
  implementação mensuráveis. Replay não é grátis nem universalmente ruim;
  no Qwen testado ele já perdeu e os bancos recorrentes exigem outra solução.

Aplicar o desenho de head e bancos, não os kernels específicos de DeepSeek
nem a sua numeração de depth. No plano Qwen K=1 corresponde a M=2.

### 5.3 Referência Spark: útil para o head, inadequada como promessa de tok/s

A receita consultada usa vocabulário draft de 47.149 tokens com mapeamento
para IDs originais e verificação target completa. Também muda hardware,
quants e precisão do estado recorrente. Isso sustenta investigar um head
draft compacto; não permite importar o throughput ou o estado BF16 para
o contrato estrito desta implementação. A própria receita diferencia suas
medições de um A/B pareado. [Fonte da receita](https://github.com/madeye/qwen38-flash-next-on-dgx-spark#miaai-optimization-update-2026-09-10).

## 6. Plano de implementação, em ordem de retorno esperado

### P0 — Medição confiável e contrato de execução

**Arquivos:** runners/parsers, hooks de teste em `ds4.c`, counters Vulkan,
`tests/test_qwen_mtp_session.c`.

1. Criar três modos explícitos: OFF sem predictor; predictor/teacher forcing
   sem especulação; ON. Verificar argumentos efetivos. Manter o OFF corrigido
   congelado como controle adicional; não recuperar os goldens degenerados.
2. Separar diagnóstico com IDs/timestamps de autoridade sem traces por gate,
   layer, token ou readback de rotas. Medir contador de ciclos e stages por
   agregação. Incluir todos os custos externos a `verify_ms`.
3. Capturar entradas reais após prefill corrigido nos contextos curto, 2k e
   8k. Para cada M, comparar kernels sobre as **mesmas** entradas e B0.
   Não comparar uma trajetória EOG@21 com geração de 256 tokens como se
   fossem o mesmo conjunto de operações.
4. Adicionar `verify_effective_policy` e contadores por família/shape. Registrar
   gates, linhas e target replay separadamente. O número de passes lógicos
   sozinho não revela M GEMVs dentro de um pass.
5. Fechar GPU/wall por famílias disjuntas: GDN projections/recurrence,
   QSA projection/consumer, HC, routed/shared, target head, snapshots e draft.

**Saída:** tabela M=1..5 de custo por família, rotas reais e custo de banco.
Não condicionar todo o trabalho à aquisição de counters físicos perfeitos:
timestamps, shapes, bytes lógicos e A/B sem profiling já permitem priorizar.

### P1 — Verifier denso small-M mantendo routed MoE exato

**Arquivos:** `qwen_vulkan_executor_eval_verify_band`, frontend/ssm_out GDN,
HC/head/shared, `ds4_gpu.h`, `ds4_vulkan.c`, shaders Q5/Q6/Q8/Q4.

1. Separar shared de routed. Reunir outputs routed M=1 em banda e executar
   shared batched com a mesma semântica de soma e quantização. No EP, a soma
   routed+shared local continua antecedendo o único gate FFN da layer.
2. Experimentar Q5/Q6 com TM=2/4 e cauda para M=3/5, mantendo árvore de
   redução, correção afim, Q8_K e acumulação por bloco do decode. Comparar
   com TM=M quando vantajoso. Projeções GDN QKV/control vêm antes de
   mudanças no algoritmo recorrente.
3. Separar `ssm_out` da recorrência por linha: produzir toda a banda de cores,
   aplicar normalização/gating exatos por linha e uma projeção small-M.
   O atual `(1,t)` impede que essa projeção use o lote.
4. Introduzir Q8 multi-token para HC down/up e shared down, preservando as
   reconstruções Q8 e reduções M=1. O HC inject já teve divergência por
   árvore de redução: manter seu caminho exato até qualificá-lo isoladamente.
5. Target head Q4_K×Q8_K multi-token com pesos reutilizados e top1 `(id,valor)`
   por linha na GPU, desempate pelo menor ID. Não substituir pelo head Q8
   do predictor. Iniciar com full vocab; a otimização é entre linhas.
6. Comparar soma de M GEMVs com cada alternativa no tamanho real, e depois
   no ciclo. Pequenos ganhos de dispatch sem ganho de família não justificam
   uma arquitetura mais complexa.

**Gate:** primitiva bit-exact nas entradas capturadas e testes de adversidade;
R/heads/bancos/continuação iguais ao verifier de controle. Cada variante
ganhadora reduz ms/ciclo, e o progresso é debitado do orçamento de 43,5 ms
para K=1. Um ganho de microkernel isolado não é promoção do MTP.

### P2 — Recorrência com snapshots diretos e bancos selecionáveis

**Arquivos:** shaders GDN/common math, ABI GPU, alocação/restore de `qwen_mtp_tx`.

Implementar os dois passos da seção 4.3, começando M=2. Proteger B0 em caso
de falha/cancelamento e garantir que cada prefixo contenha estado completo
das 36 layers recorrentes. Nenhuma aproximação/inversão do estado.

Testar todos os Bc, inclusive c=0, primeira rejeição, aceitação total e
truncamento do frontend. Verificar continuação com tokens fixos depois de
cada restore e save/load após seleção de banco. Um hash apenas do banco
copiado não verifica que o próximo kernel lê o banco selecionado.

**Gate:** bytes e cópias caem como previsto, capacidade não cresce com o
contexto para snapshots recorrentes, e o ganho aparece no ciclo. Preservar
o restore por cópia como referência até ownership estar qualificado.

### P3 — Predictor residente e head de custo menor

**Arquivos:** `mtp_gpu_moe`, `mtp_gpu_step_core`, draft/repair/prime, loader
MTP e shaders; extensão documentada de `plan_mtp.md` para head compacto.

Primeiro remover CPU router/reduction/argmax e alocações por passo. Medir
draft e repair separadamente. Batchear o teacher forcing de priming/repair,
com cache causal, sem confundir resíduos target com feedback especulativo.

Em seguida comparar duas alternativas independentes:

| Alternativa | O que muda | Critério |
|---|---|---|
| Shortlist de IDs com linhas Q8 originais compactadas | Só o espaço de propostas | Custo de head + aceitação + ms/output em code, prosa e português |
| Quantização menor apenas do predictor/head | Matemática das propostas | Ganho de banda contra perda de aceitação, com target intocado |

47.149 linhas Q8 ocupariam 128.245.280 bytes, 19% do head integral: redução
de bytes, **não promessa de redução de 81% no ciclo**. Testar também 32k/64k
e vocabulário integral. Preservar IDs especiais necessários e mapa explícito;
hash/proveniência/licença da lista e do artefato. Não escolher a lista usando
os tokens corretos da própria avaliação. Compactar no carregamento evita
gather caro de linhas espalhadas a cada proposta.

A shortlist não restringe o target: proposta ausente/incorreta é rejeitada
pelo argmax full-vocab. Portanto pode preservar a saída greedy do target
mesmo mudando a qualidade do draft. Não aplicar a shortlist ao verifier;
sampling estocástico exigiria novamente seu contrato probabilístico próprio.

**Gate:** ganho líquido com a aceitação nova, não só latência do head.
Priorizar K=1; reavaliar K=2..4 após V e draft mudarem. Se full-vocab já
passar o objetivo, shortlist continua opção com benefício demonstrado,
não requisito artificial para a primeira entrega.

### P4 — Small-M QSA e routed MoE conforme os perfis

QSA: começar por projeções Q/K/V/indexer/output em banda, preservando
selector e attention por posição. Cada linha usa `pos+t` e só seu prefixo
causal, mesmo que K/V futuros já estejam fisicamente escritos. Depois
avaliar compartilhamento de leituras de KV e lista selecionada por linha.
Não substituir QSA por atenção densa nem mudar a ordem de softmax para
forçar um ganho. Essa etapa pode subir na prioridade se o perfil em 8k
mostrar que QSA domina o orçamento.

MoE: primeiro localizar a **primeira** diferença da cadeia em entrada fixa:
logits do router → IDs/pesos → bytes Q8_K → gate/up → SwiGLU → bytes Q8_0
→ down por slot → soma ponderada → shared/combine. Comparar a aritmética
antes de culpar o router. O delta isolado e `top_mismatch=0` do handoff
não identificam qual desses operadores produz a primeira diferença.

Só então especializar o batch exato. Se o histograma mostrar repetição,
usar tiles por expert em `m_e=2..5`, medindo inclusive overhead de rowlists
e workgroups para experts vazios. O IQ2 reuse existente exige M global≥16;
avaliar uma variante própria, não somente seu threshold por expert.
Para experts sem repetição, preservar o kernel M=1 eficiente e agrupar
apenas a execução. Não forçar WMMA com padding até 16 para toda seleção.

**Gate:** routed nunca piora o caso `m_e=1` de forma que anule o ganho dos
repetidos; MoE e todos os prefixos permanecem exatos. O ganho deve ser
ponderado pelo histograma real. Não depender de sobreposição hipotética.

### P5 — Integração EP e política de profundidade

Levar as primitivas qualificadas ao verifier EP, conservando 48 gates FFN
por ciclo, sem gates de draft e sem replay de target. Validar com o OFF do
próprio modo: ordem de soma entre ranks pode diferir do single.

O worker fica ocioso durante o draft; isso não é latência de rede. Após a
decisão de c, o código atual termina o repair do líder antes de enviar
COMMIT (`ds4.c:69737,69757`). Uma otimização posterior é iniciar commit do
worker enquanto o líder repara o predictor privado, esperando ACK antes
de publicar/avançar. Exige preservar recuperação de falha e ambos os
frontiers; não deve ser o primeiro projeto enquanto V domina.

Quando houver K fixo ganhador, usar os custos observados para escolher K.
Para aumentar profundidade j−1→j, comparar o ganho marginal de tokens
esperados com o custo marginal de draft/verify/repair: a razão de custo
por token adicional deve ser menor que a razão atual. Usar sobrevivência
até j, não taxa agregada de todas as propostas. Confiança do draft é um
sinal calibrável, não equivalente à probabilidade de aceitação target.

Manter a política determinística na validação e contar seu custo. K=0 é
fallback para workloads perdedores; uma política que sempre escolhe K=0
não satisfaz o objetivo de tornar MTP um ganho.

## 7. Experimentos mínimos e critérios de conclusão

| Experimento | Variáveis | Oráculo/medida que decide |
|---|---|---|
| Denso small-M | M=1..5, TM/TR=2/4/cauda; GDN, HC, shared e head reais | Bytes/outputs iguais a M=1 e latência contra M GEMVs nas mesmas entradas |
| Recorrência | bancos por cópia, prefixos diretos, seleção de banco | Todo Bc e continuação exatos; bytes, GPU ms e wall de checkpoint/restore |
| MoE | IDs reais e fixtures sem/com repetição, m_e=1..5 | Primeira diferença resolvida; custo ponderado pelo uso real |
| Predictor | CPU bridge/device, head integral/compacto/requantizado | Draft/repair/priming, A por profundidade, custo líquido |
| Ciclo integrado | K=1 primeiro; depois K=2..4 | Σwall/Σoutputs, paridade, TTFT, latência p50/p95, memória |
| EP | OFF puro, teacher-only, ON; traces desligados na autoridade | Velocidade do par, 48 gates diagnósticos, payload/wait/commit por output |

Procedimento de autoridade:

1. Snapshot de fontes/binário/config com `scripts/vk-session-snapshot.sh`
   e execução sob `scripts/vk-test-guard.sh`; um modelo residente por nó,
   par drenado e monitoramento dos dois ranks. Logs com fault/reset,
   DEVICE_LOST, OOM, fallback ou não finitos não são desempenho válido.
2. Matriz corrigida: short/enso/instruction, coding, 2k e 8k gerando;
   N=128/256 conforme fixture, temp=0/seed=42, mesmos quants/cache/prompt
   e modo. EOG imediato apenas como controle funcional.
3. Pelo menos três pares OFF/ON alternando ordem; ampliar se a dispersão
   impedir distinguir o ganho. Warmup e cold start documentados. Não usar
   logs por gate para throughput. Repetições não precisam reimportar o
   modelo se a política de warm sessions for igual e explícita.
4. Comparar IDs, bytes, motivo/posição de stop e continuação do estado.
   Registrar tokens realmente emitidos, trabalho final extra e cortes
   de M. A fixture de código sozinha não representa a matriz de produto.
5. Reportar speedup pareado, dispersão, TTFT com priming, tempo total da
   resposta e inter-token p50/p95. Não esconder o custo inicial no prefill
   target, nem chamar liberação de vários tokens em bloco de menor latência
   de cada token.

**Critério proposto de entrega:** K fixo ou política determinística com
ganho ≥10% de decode nos casos geradores 2k e 8k, separadamente por modo
promovido, paridade completa e custo total/TTFT explicitados. Exigir também
o relatório dos casos que perdem. O valor de 10% é uma meta de engenharia
proposta para distinguir ganho útil de ruído, não resultado obtido.

Continuar default-OFF até qualificação é uma decisão de release razoável;
não é a conclusão técnica do projeto. A conclusão desejada é evidência
reproduzível de ganho em uma implementação cujo trabalho tenha sido de fato
amortizado. Se um experimento falhar, encerrar aquela variante, atualizar
o orçamento e testar a próxima causa demonstrada. Uma impossibilidade
global exigiria perfil atualizado, custo mínimo das partes não amortizáveis
e testes das famílias small-M — evidências ausentes no handoff negativo.

## 8. Primeira sequência de mudanças recomendada

1. **Medição:** OFF puro EP, counters/tempos completos, identificação de tier
   e captura de entradas/rotas de M=2..5.
2. **Primeiro ganho local:** Q5/Q6 de duas linhas + separação de ssm_out;
   head Q4 de duas linhas e shared independente de routed. Manter target
   MoE M=1 como referência no restante do verifier.
3. **Remover tráfego evitável:** snapshots produzidos pela recorrência;
   posteriormente seleção de bancos sem recópia.
4. **Reduzir custo externo:** predictor na GPU, teacher forcing em banda e
   experimento de head compacto com vocabulário target completo.
5. **Fechar o ciclo K=1:** confrontar V/H com o orçamento atualizado e medir
   ganho real. Depois ampliar QSA/MoE/EP e recalibrar K.

Essa sequência preserva o trabalho funcional já feito, usa infraestrutura
existente e concentra a investigação nas operações que o teste rejeitado
deixou sem amortização.
