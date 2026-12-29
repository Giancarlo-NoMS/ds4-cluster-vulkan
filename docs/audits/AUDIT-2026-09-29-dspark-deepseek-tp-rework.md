# Auditoria — retrabalho do DSpark DeepSeek para ganho de geração e TP

Data: 2026-09-29. Escopo: DeepSeek V4 Flash Preview Q2, Vulkan/RADV,
par TP/EP 65/35; referência adicional: antirez/ds4.

> **Status de implementação (2026-09-29)**: Etapa 0 implementada junto com
> A11 (EOS interior), A09 (break-even no replay-safe) e A12 (fixture por
> contrato + README).  A03/A04/A05/A06/A07/A08/A10 seguem pendentes na
> ordem do §6; A06 (paridade) precede A03.  Evidências, limites e próximos
> passos em
> [HANDOFF-2026-09-29-dspark-rework-etapa0.md](../handoffs/HANDOFF-2026-09-29-dspark-rework-etapa0.md)
> e `artifacts/dspark-rework-20260929/`.

## 1. Decisão técnica

**O DSpark atual precisa de retrabalho do verificador, do commit e da
política de execução. Reabrir o gate TP e ajustar confiança não bastam.**
O modo seguro preserva a trajetória porque executa os decodes que a
especulação deveria economizar. O modo direto existente ainda perde
performance e não tem a qualificação numérica necessária para substituir
esse modo seguro.

A arquitetura recomendada é um **verificador de poucos tokens com reuso
de pesos**, que produza estados de prefixos válidos, seguido de **commit
do prefixo nos dois ranks sem replay habitual**. Replay deve ficar como
oráculo de diagnóstico e recuperação excepcional. O scheduler deve usar
custo e aceitação medidos, permitindo decode comum quando especular não
compensa.

Há código útil no antirez: commit parcial TP, experts agrupados no
verificador, verificação do token inicial junto com os drafts e correção
do limite de EOS. Esses mecanismos estão identificados abaixo com revisão
fixa. Seus kernels e gates de hardware exigem adaptação ao Vulkan.

**Resultado desta sessão:** auditoria estática, análise dos runs já
existentes e documento de retrabalho. Nenhum modelo, teste, build ou fila
foi executado; nenhum código de produção, binário ou default foi alterado.
Não foi feito commit.

## 2. Evidência e limites

Fontes locais lidas: `RESUME.md`, `docs/AGENT.md`, prompt de retomada de
29/09, [handoff do baseline](../handoffs/HANDOFF-2026-09-29-dspark-tp-baseline.md),
auditorias DSpark de 24–25/08, estudo econômico de 20/08, código atual,
fixture e testes existentes. `scripts/pi-resume.sh` foi executado antes
da auditoria. O incidente do worker e a falta de medição DSpark F32K
continuam sendo limites do baseline; não houve nova tentativa de run.

Snapshot local: HEAD `e2ecc9178814f276b980902d02f5aea8fe51c7f7`, árvore com
WIP prévio. SHA-256 abreviado: `ds4=028e002e9edbdb8a`,
`ds4.c=761cd0ac0f5e033e`, `ds4_vulkan.c=771118bc64932dad`,
`ds4_tp.c=8809e8b75a32521f`. Referências de linha neste documento são
deste snapshot, não das numerações antigas dos handoffs.

Upstream consultado pelo GitHub/API e raw files em 29/09:
[antirez/ds4, revisão 0aaea5a238fb41a35106a551e73c8409dfb751ac](https://github.com/antirez/ds4/commit/0aaea5a238fb41a35106a551e73c8409dfb751ac),
commit de 20/09/2026. É a revisão retornada por `commits/main` nesta
consulta. Não se presume que kernels Metal/CUDA/ROCm sejam executáveis
ou tenham o mesmo desempenho em RADV/780M.

Artefatos reproduzíveis desta auditoria em
[artifacts/dspark-rework-audit-20260929](artifacts/dspark-rework-audit-20260929/):

- `manifest.json`: hashes completos dos fontes locais, upstream e baseline;
- `local-excerpts.txt` e `antirez-excerpts.txt`: trechos preservados com linhas;
- `economics.json`: orçamento e contrafactuais calculados dos runs existentes;
- `collect_evidence.py`: extração documental e cálculo, sem inferência.

Classificação usada: **confirmado no código**, **medido no baseline**,
**hipótese a localizar** e **proposta de implementação**. Ganhos futuros
são metas, não resultados medidos.

## 3. O que os números efetivamente dizem

| Prompt e contexto efetivo | Decode TP comum | DSpark seguro | Bloco fixo de 5 | Observação |
|---|---:|---:|---:|---|
| Pong, início curto, capacidade 2048 | 13,73 t/s | 9,90 | 4,86 | Seguro: −27,9% |
| Pong, início curto, capacidade 8192 | 13,70 | 10,03 | 4,93 | Capacidade maior não é prefixo de 8K |
| Prosa, prefixo 1016, capacidade 2048 | 13,21 | 11,04 | 4,23 | Default: zero propostas |
| Prosa, prefixo 8028, capacidade 8192 | 11,85 | 5,31 | 4,05 | Seguro: −55,2% |
| Prosa, prefixo 32112, capacidade 32768 | 11,31 | Não medido | Não medido | Worker caiu no prefill |

Os 28 runs válidos terminaram com veredito operacional OK e zero ring
resets. Os braços seguros reproduziram a trajetória; os três braços
diretos divergiram. **OK operacional não significa ganho nem paridade do
verificador.** Uma divergência de texto direta também não prova, sozinha,
artefato ou corrupção: exige localizar a origem e avaliar estado/qualidade.
O histórico de 24–25/08 fornece evidência adicional de divergências graves
e de decisões batch incorretas no meio de blocos.

### 3.1 Orçamento para um verificador lucrativo

Para o ciclo atual, que faz primeiro um decode comum, defina:

```text
D = custo de um decode TP comum
A = número médio de drafts realmente aceitos por tentativa
P = drafter, incluindo tentativas que não chegam ao verify
V = verificador
S = snapshot, commit, transporte e demais custos não incluídos em V
R = replay efetivo

Custo do ciclo = D + P + V + S + R
Tokens avançados = 1 + A
Speedup = (1 + A) * D / (D + P + V + S + R)

Para ganhar: P + V + S + R < A * D
Para 1,2×: P + V + S + R < (1 + A) * D / 1,2 - D
```

As médias devem cobrir **todas as tentativas**, incluindo misses e
no-draft. Na tabela seguinte usamos A condicionado a haver verify, o que
gera um orçamento otimista; os custos das tentativas sem verify ainda
precisam ser descontados.

| Run | A por verify | V medido por bloco | A × D: teto bruto para empatar | Teto bruto para 1,2× |
|---|---:|---:|---:|---:|
| Pong default | 2,00 | 300,4 ms | 145,7 ms | 109,2 ms |
| Pong cinco fixos | 2,73 | 579,4 | 198,6 | 153,4 |
| Prosa 1K cinco fixos | 1,17 | 642,0 | 88,3 | 61,0 |
| Prosa 8K default | 3,33 | 553,0 | 281,3 | 220,3 |
| Prosa 8K cinco fixos | 3,00 | 703,9 | 253,2 | 196,9 |

Só o V já excede o orçamento bruto em todos esses casos. Para buscar
1,2× com a aceitação atual, V precisaria cair **pelo menos 2,5–10,5×**,
antes de pagar P/S/R. No default Pong, reduzir de 300 para 109 ms é
somente a condição otimista, não a garantia de ganho global.

Outro contrafactual: zerar todo o tempo de replay mantendo os demais
custos/contagens do trace seguro daria aproximadamente **10,59 t/s** no
Pong default, **6,01** no Pong cinco fixos e **6,98** na prosa 8K default.
Todos continuam abaixo de suas bases. Isto é uma conta sobre o trace,
não uma execução direta nem um teto de toda implementação futura;
trajetória, captura de prefixos e aceitação podem mudar.

## 4. Achados e retrabalho

### A01 — P0: solicitação DSpark em TP é silenciosamente descartada

**Confirmado:** `ds4.c:88740` permite support no líder TP só para Qwen.
O bloco de load não roda para DeepSeek; não há erro dessa combinação.
O run de produção `dc-current-dspark` confirma ausência de init/stats.

**Retrabalho:** permitir explicitamente DSpark DeepSeek no líder;
support completo permanece residente apenas nesse rank. Tornar o estado
resolvido visível: support detectado, runtime ativo, modo de commit,
TP habilitado e razão de qualquer bypass. Combinações não suportadas
devem receber erro ou fallback explícito. A build diagnóstica de uma
linha comprova o caminho básico, mas não qualifica performance.

O upstream não contém esse gate Qwen específico no load DeepSeek
(`ds4.c:71098` na revisão consultada). Preservar as regras Qwen e o
bypass de sharding do support em `ds4_vulkan.c:14138`.

### A02 — P0: replay obrigatório elimina a economia de compute

**Confirmado:** após o batch, o modo padrão restaura o frontier e chama
`metal_graph_eval_token_raw_swa` para cada draft confirmado
(`ds4.c:95060`). A autoridade de aceitação é o argmax sequencial.
`saved=0` é a contabilidade correta.

**Retrabalho:** separar três contratos explícitos:

1. Decode comum/strict: referência sem especulação.
2. Diagnóstico seguro: batch versus decode, com replay e custos visíveis.
3. Verificador qualificado: aceita e instala o estado do prefixo verificado.

O terceiro contrato é o necessário para aceleração. **Não promover o
legacy direct como solução pronta:** os próprios runs diretos medem
8,68 e 5,29 t/s no Pong e divergem. A qualificação deve provar estados
de continuação corretos, não apenas coincidência de alguns tokens.

### A03 — P0: commit parcial TP ausente; upstream já oferece o mecanismo

**Confirmado:** `ds4.c:94950` exige `!tp_verify_sent` para commit parcial
direto. O worker chama o verify com captura de prefixos desabilitada
(`ds4.c:95405`). `VERIFY_COMMIT` local transporta `full_accept/replay_n`;
não existe modo parcial equivalente ao upstream.

**Impacto medido:** Pong cinco fixos teve 22 verificações, apenas quatro
full e 18 parciais; no direto cinco fixos foram seis full e 17 parciais.
O modo direto local continua pagando replay na maior parte dos blocos.

**Retrabalho:** portar o contrato `FULL / PREFIX(k) / ROLLBACK_REPLAY(k)`:
capturar compressor e contadores para cada prefixo em ambos os ranks;
restaurar o mesmo k; manter no líder logits da linha k−1 e captura DSpark
correspondente; descartar logicamente a cauda rejeitada. O worker não
tem support e não deve exigir captura hidden DSpark para esse commit.

Referência precisa:
[commit parcial do líder upstream](https://github.com/antirez/ds4/blob/0aaea5a238fb41a35106a551e73c8409dfb751ac/ds4.c#L80515)
e [aplicação pelo worker](https://github.com/antirez/ds4/blob/0aaea5a238fb41a35106a551e73c8409dfb751ac/ds4.c#L81243).
Upstream usa protocolo 14; local usa 12 e também tem família própria
Qwen. Portar por contrato, negociar capability/versão e recusar ranks
incompatíveis. **Não interpretar modo 2 como booleano full_accept no
worker atual**, pois ele aceitaria o bloco inteiro.

### A04 — P0: MoE do verify TP é executado por token, sem reuso entre rows

**Confirmado:** `tp_split_batch_moe` em `ds4.c:33789` percorre r=0..B−1
e chama `ds4_gpu_routed_moe_one_tensor`, depois faz uma única batch gate
e soma. Agrupa comunicação, mas mantém leitura/dequantização de experts
separada por token. O caminho de `ds4_gpu_routed_moe_batch_tensor` fica
no outro braço do if.

**Consequência:** `DS4_VK_MOE_Q8K=1`, tiles e rowlists do prefill normal
não transformam automaticamente esse caminho TP em MoE agrupado.
Ganhos de prefill e limites do MoE M=1 não demonstram o potencial B=2–5.

**Retrabalho:** batch por experts pertencentes ao rank, com IDs globais
convertidos exatamente uma vez para o shard; agrupar rows que usam o
mesmo expert, carregar pesos uma vez por tile útil e escrever diretamente
no slab `tp_batch_out[il]`. Preservar uma batch gate por camada e soma dos
dois ranks. Medir sobreposição de experts por camada: ganho depende de
quantas rows compartilham pesos, não apenas de B nominal.

No upstream, `tp_batched_moe` em `ds4.c:33043` escolhe este modelo de
execução para M5, B=2–6, residente e sem quality; a gate é aplicada depois
de qualquer braço (`33134`). É uma referência concreta de integração.
O kernel Vulkan precisa de cobertura própria de ownership, layouts e
ordem de soma. Não remover o fallback por row antes dessa qualificação.

### A05 — P0: dense Q8/F16 e atenção não oferecem o caminho necessário para B pequeno

**Confirmado no dispatch:** dense Q8 normal só usa token tile com
`n_tok>=32` e CM com `n_tok>=64` (`ds4_vulkan.c:3757` e `3633`). B=2–5
cai na grade de matvec por token, relendo pesos entre rows. Há um TM=2
Q8 existente, mas depende do entry explícito e flag Qwen HC; isso não o
conecta ao verificador DeepSeek.

Na atenção indexada, a aceleração recente gather+flash só admite
`n_tokens==1` (`ds4_vulkan.c:16136`); o verify B>1 volta ao
`ds4_vk_attn_prefill_common` (`16199`). O wide F16 promovido também foi
definido para M=1. Logo, o verify não herda automaticamente o conjunto de
ganhos do decode comum que melhorou a base em setembro.

**Retrabalho:** um dispatch explícito de verificação com B=2,3,4,5
(e B=6 se integrar seed), separando:

- Dense Q8: tile pequeno que reutilize os pesos entre tokens e mantenha
  a redução por row do contrato escolhido. Reusar TM=2 como ponto de
  partida; cobrir strides de output_a e output head.
- Atenção: execução de cada query com posição, janela raw e seleção
  compressed próprias. Reusar o corpo flash de decode e gather por row
  quando elegível, inclusive visibilidade de comp criada dentro do bloco.
- F16/HC/norm: geometria para poucas rows, sem retornar inadvertidamente
  aos caminhos narrow. Medir registradores/ocupação antes de aumentar B.
- MoE: A04, incluindo experts diferentes entre rows.

**Não chamar repetidamente o decode inteiro e nomeá-lo batch rápido:**
isso preserva o custo dominante. Tampouco enviar B>1 ao kernel de uma
query: o defeito histórico de rows não escritas já foi corrigido e deve
continuar coberto.

A prioridade interna exige perfil por operação do **verify**, separado
do decode e do drafter. `verify_layer` responde por 97–99% do custo no
baseline, mas esse agregado não atribui percentuais a dense/atenção/MoE.
As causas de dispatch acima são demonstradas; suas fatias do wall ainda
precisam ser medidas.

### A06 — P0: paridade end-to-end do estado batch continua sem demonstração

**Evidência:** 24/08 registrou n=1 com drift grave e KV divergente desde
layer 0; 25/08 registrou discordâncias também no meio de blocos n≥2.
Os testes sintéticos posteriores refutaram a hipótese específica de
KV fused versus split no Vulkan. Eles não provaram paridade da cadeia
HC→norm→Q/KV→compressor→MoE nas 43 camadas do modelo.

**Retrabalho:** comparar verify B=1..5 com B decodes sobre **os mesmos
tokens forçados e o mesmo frontier inicial**. Medir a primeira diferença
por layer/row em hidden HC, attn_norm, KV raw, contadores/estado comprimido,
IDs do indexer, IDs/pesos de router, MoE e logits. Fazer continuação comum
após full/partial/reject para detectar estado instalado incorreto.

Repetições por braço são necessárias por causa da flake TP preexistente.
Diferença numérica pequena e explicada deve ser distinguida de mask,
posição, cache stale, quantização de ativação ou ownership incorretos.
Paridade kernel isolada e trajetória curta não bastam. Os dumps podem
alterar sincronização (`ds4.c:19254`); confirmar a conclusão em runs sem
dumps. Não atribuir a divergência automaticamente à ordem de soma.

Para minimizar o retrabalho, procurar um verificador que compartilhe a
aritmética por row do decode e amortize **leituras de pesos**. Se a
implementação escolher outra aritmética, documentar e qualificar esse
contrato; replay seguro continua sendo o oráculo, não o caminho lucrativo.

### A07 — P1: Markov GPU tem shader, mas a função Vulkan ainda é stub

**Confirmado:** `vulkan/ds4_vk_stubs.c:434` retorna zero de
`ds4_gpu_dspark_markov_argmax_tensor`; o log do Pong default registra
“not implemented yet”. Existe `vulkan/shaders/vk_dspark_markov_argmax.comp`
com bias+argmax em duas etapas, porém sem wrapper funcional no backend.

No limiar zero, `ds4.c:93091` lê B×129280 logits para CPU (~2,47 MiB
para cinco rows), aloca temporários e calcula Markov na CPU. O custo
do drafter chega a 48–61 ms/ciclo. Com confiança positiva, ainda há
fallback/readbacks por row e feature.

**Retrabalho:** integrar wrapper, scratch persistente, pipelines/SPIR-V,
bounds e retirada segura dos buffers. Validar rank 256, Q8_0 W1/W2,
encoding `{~id, validity}`, empates, NaN e proposta idêntica ao contrato
CPU escolhido. O produto inteiro Q8×Q8 do shader pode mudar arredondamento
frente à CPU: a integração não pode presumir equivalência bit a bit.
Depois unir confiança e Markov com saída compacta de IDs/confianças;
evitar ler full logits por draft. No upstream existe também caminho GPU
para confiança zero (`ds4.c:36161`), ausente no fluxo local.

É uma pendência concreta de integração, mas sua resolução isolada não
vence V=300–704 ms nem replay obrigatório.

### A08 — P1: aceitação e confiança precisam de validação semântica antes de tuning

**Medido:** o limiar 0,7 elimina todas as propostas da prosa 1K e deixa
apenas sete ciclos com propostas no Pong. Cinco tokens fixos dão só
10% de aceitação em prosa 1K e 26% no Pong. Reduzir limiar aumenta custo
sem corrigir o saldo.

**Hipótese prioritária, ainda não demonstrada no preview:** alinhamento
entre hidden capturado, token âncora e posição do drafter. O local chama
o proposer depois de decodificar o seed, com `checkpoint.len−1`
(`ds4.c:93574`). O upstream acrescentou no ROCm gfx1151 um caminho
específico que emparelha seed t[L] com hidden h[L−1], usa posição anterior
e ajusta KV/cache (`ds4.c:84285`, `34429`, `34773`, `35040`).

**Retrabalho:** conferir o contrato do support preview em uma referência
do checkpoint: camada/tap, mean HC, associação entre token e feature,
RoPE, cache inicial, crop e janela por stage. Comparar logits do drafter
e decisões Markov em prefixo fixo. **Não copiar o deslocamento ROCm
às cegas:** é específico de backend/contrato e pode introduzir um erro
na combinação preview atual.

Registrar aceitação condicional por posição e probabilidade de todo o
prefixo sobreviver. A cabeça descrita no
[paper DSpark, §3.2](https://arxiv.org/abs/2607.05147)
prediz confiança condicional e seu scheduler usa produtos cumulativos
e curva de custo do engine; não há justificativa para tratar 0,7 como
ótimo universal do nosso greedy quantizado.

Também corrigir/unificar a escala da telemetria: `confidence0` armazenado
é logit bruto, a decisão de proposta usa sigmoid e o cold-skip compara
esse campo ao threshold 0,5 (`ds4.c:78300`). Se a intenção é probabilidade,
aplicar sigmoid ou converter o limiar para logit. Isso não explica por
si só a baixa qualidade das propostas, mas torna a política ambígua.

### A09 — P1: scheduler reage a quantidade, sem proteger o saldo real

**Confirmado:** thresholds de custo e extra/saved são zero por padrão
(`ds4.c:78175`). Mesmo habilitados, `measured_unprofitable` exige
`saved_ms>0`, tornando a proteção econômica inoperante em replay-safe.
Pausas heurísticas voltam a sondar uma configuração estruturalmente
deficitária. O tempo de orquestração é <1%; otimizar esse código como
gargalo não resolve a regressão.

**Retrabalho:** tabela V(B, posição/contexto, topology) e custo P medido;
estimar ganho por prefixo, incluindo miss-first/no-draft, replay residual
e capture. Candidatos: decode comum e B=2..5; acrescentar B=6 somente
com seed. Escolher especulação apenas com margem positiva. Para
replay diagnóstico, informar explicitamente que ganho esperado é zero
ou negativo e não creditá-lo como caminho acelerado.

Backoff deve permitir bypass **antes de drafter/captura/manutenção
desnecessários**. Skips locais ainda chamam ring_maintain. O ramo prosa
1K tem target 84,4 ms/token contra base 75,7, além do proposer: investigar
captura/manutenção e efeitos de clock separadamente, sem atribuir todo
o delta a P. Uma política de pausa deve manter ou reconstruir o cache
support de forma explícita ao retomar.

### A10 — P1: seed separado limita ganho; upstream tem fusão, com dependências

**Confirmado:** o prologue local executa primeiro o target seed
(`ds4.c:98499`) e só então verifica os drafts. O upstream possui
`DS4_DSPARK_SEED_BATCH`, prepara a proposta da captura anterior,
insere o seed na row 0 e verifica seed+drafts juntos
(`ds4.c:84283`). Esse caminho tem gates de device/pesos.

**Retrabalho posterior a A03–A06/A08:** explorar fusão do seed com
prefixos lucrativos, preservando a opção de decode do seed nos casos
curtos. Ela pode evitar uma passagem de leitura de pesos por ciclo,
mas aumenta B máximo de 5 para 6 e altera captura/posição.

O local tem quatro slots de prefixo e captura condicionada a
`B<=slots+1`; B=6 não captura nenhum prefixo nesse guard. O upstream
mantém cinco slots em Metal/CUDA e separa limite de slots de tamanho
do bloco. Ajustar capacidade e guards explicitamente; sem isso a
fusão inviabiliza commit parcial ou instala prefixo stale.

### A11 — P0 antes de promover commit: EOS interior pode avançar estado além da saída

**Confirmado no fluxo estático:** só `drafts[0]==eos_token` reduz
draft_n antes do verify (`ds4.c:94808`). No full direct, o checkpoint
já contém o bloco inteiro, mas o laço de emissão para no primeiro EOS
(`94914`). Se houver EOS interior num bloco totalmente aceito, o estado
pode avançar além dos tokens retornados. O partial direct tem risco
equivalente quando o prefixo instalado atravessa EOS.

Este caso não foi observado nos runs de tamanho fixo; é um defeito de
contrato deduzido do código, com trigger específico. O upstream o
corrige truncando o bloco em qualquer EOS antes do verify
(`ds4.c:80329`) e tem fixture dedicado
[test_dspark_eos_contract.py](https://github.com/antirez/ds4/blob/0aaea5a238fb41a35106a551e73c8409dfb751ac/tests/test_dspark_eos_contract.py#L236).

**Retrabalho:** orçamento, EOS e stop delimitam o prefixo autorizado
antes do verify/commit; garantir `avanço do checkpoint == tokens
retornados` e a mesma fronteira em ambos os ranks. Incluir EOS na primeira,
intermediária e última row, full/partial/reject, truncamento por contexto
e retomada da sessão.

### A12 — P1: documentação e fixtures não representam o default local

**Confirmado:** README promete conservar estado batch, mas o local
reexecuta tokens. `tests/dspark_acceptance_fixture.sh` exige direct
commit por default, incompatível com o default seguro local; imprime
t/s mas não exige ganho. O analisador baseline marca stdout vazio de
`base-dump` como DIFF e depois mostra corretamente MATCH usando o JSON;
o run F32K abortado também recebe DIFF sem comparação válida.

**Retrabalho:** fixtures por contrato, assertion de runtime DSpark ativo,
modo/capability TP e métricas econômicas; distinguir FAIL, SKIP,
ABORT e trajetória realmente diferente. `verdict=OK` do harness deve
continuar sendo condição operacional, separada da aprovação semântica
e de performance. Atualizar README quando o contrato efetivo for decidido.

Antes de usar 0731, acrescentar identidade verificável target/support
e tokenizer compatível; validação de 81 tensores/shapes não identifica
checkpoint. O upstream faz um guard específico Vision-Exp, mas isso
também **não é validação universal preview versus 0731**. Não transplantar
apenas aquele helper e considerá-lo suficiente.

## 5. Reaproveitamento do antirez

| Mecanismo upstream | Situação local | Aproveitamento recomendado |
|---|---|---|
| FULL/PREFIX/ROLLBACK em TP | Full ou replay | Portar contrato e captura em ambos os ranks; negociar versão |
| MoE batch no slab do rank, M5 B=2–6 | Experts por row | Portar integração; adaptar kernel/ownership ao Vulkan |
| Seed+drafts no mesmo verify | Seed por decode separado | Segunda etapa, após paridade/alinhamento e cinco slots |
| Small-batch Q8/experts em CUDA/ROCm | Dispatch de grandes batches ou M=1 | Referência de design; medir shapes e aritmética Vulkan |
| Markov GPU inclusive sem confiança | Wrapper Vulkan stub | Completar integração e paridade do shader já existente |
| EOS interior truncado antes do verify | Só EOS da primeira row | Portar correção de contrato antes do direct |
| Strict desativa especulação | Strict local também desativa | Manter como referência clara |
| Constantes/caminhos por M5, Spark, gfx1151 | Radeon 780M/RADV | Não herdar thresholds nem desempenho de outro device |

O upstream conserva estados batch e permite diferenças longas de
trajetória por ordem de redução; sua documentação ressalta que ganho
depende de workload. Isso fornece mecanismos úteis, mas não qualifica
o nosso legacy direct. Referência:
[guia oficial de speculative decoding](https://github.com/antirez/ds4/blob/0aaea5a238fb41a35106a551e73c8409dfb751ac/docs/SPECULATIVE_DECODING.md).

## 6. Plano executável, em ordem

### Etapa 0 — contrato observável e diagnóstico

A01/A12: erro/bypass explícito, ativação do líder em build isolada,
manifest por rank e documentação do modo. Acrescentar perfil do verify
por operação e contagem de dispatch B/row/expert; curva V(B) com tokens
forçados, prefixos curtos/1K/8K/32K, sem atribuir B pelo número aceito.
Isso define qual trecho atacar primeiro e quanto precisa economizar.

### Etapa 1 — estado e transação de commit

A06/A11/A03: localizar divergência, corrigir fronteira EOS, adicionar
snapshots de prefixo no worker e modos de commit. Qualificar full,
partial e rollback com mesma continuação nos dois ranks. Replay seguro
fica habilitado para comparação. Nenhuma promoção de direct precede
essa etapa; rejeição parcial não pode depender de redecodificar tudo.

### Etapa 2 — tornar V sublinear no número de tokens

A05/A04: dense Q8 de poucas rows, atenção por query correta e MoE
agrupado no shard. Medir bytes de pesos lidos e ocupação por operação.
Conservar kernels comuns entre decode e verify quando isso preservar
aritmética e permitir reuso. Usar o orçamento §3.1 como gate: se V
sozinho continuar maior que A×D, não começar uma varredura de limiares.

### Etapa 3 — qualidade/custo do proposer e decisão econômica

A08/A07/A09: validar alinhamento e confiança, completar Markov GPU,
persistir scratch e habilitar scheduler por custo. Medir o ciclo inteiro,
incluindo tentativas inúteis e manutenção. Em prosa pouco previsível,
decode comum deve permanecer a alternativa escolhida quando for mais rápido.

### Etapa 4 — seed fusion e promoção

A10: experimentar B até 6 e cinco prefix slots só quando a etapa 2
der margem real. Comparar geração end-to-end com a base atual, repetir
por braço e contexto, guardar hashes/estado e critérios de qualidade.
Se não houver ganho medido, deixar como experimento; não declarar
funcionalidade de aceleração por runtime ter terminado sem erro.

## 7. Critérios propostos de conclusão

O pedido do usuário exige ganho de geração e TP. Para tornar essa meta
reviewável, proponho:

1. **Runtime:** `--dspark` realmente ativa no líder TP, worker sem support,
   estados explicitamente negociados e nenhum fallback silencioso.
2. **Estado:** full/partial/reject/EOS/contexto e retomada corretos;
   caminho lucrativo sem replay obrigatório. Diferenças numéricas
   explicadas, sem corrupção de cache, máscaras ou ownership.
3. **Performance:** alvo inicial de **≥20% em geração TP** em corpus de
   código favorável, observado em repetições, com base atual e sem dump.
   É uma meta de engenharia proposta, não requisito numérico dado pelo usuário.
   Ganho positivo deve exceder a variabilidade do próprio braço.
4. **Fallback:** em prosa/contextos desfavoráveis, auto deve retornar ao
   decode comum; meta proposta de regressão ≤3% após warmup, mantendo
   explícito o custo de sondagem inicial. Medir sessões completas também.
5. **Comparações:** baseline, DSpark seguro, candidato, strict e
   auto-bypass; mesmo prompt/prefixo, tokens, sampling, split, driver,
   bins e envs. Separar resultados preview e 0731.
6. **Operação:** veredito por rank, zero faults/resets, memória medida.
   Runs futuros somente via `vk-queue.sh --detach`, um por vez;
   desktop não executa ctx acima de 2048. Longos só no envelope autorizado
   headless. Dumps em disco, por posição e apenas no líder.

F32K e strict não foram executados nesta auditoria. Recuperação do worker
é necessária para nova qualificação física, mas não impede o retrabalho
e os diagnósticos de código acima.

## 8. Trabalhos que não têm sustentação como solução principal

- Reabrir apenas o gate TP: torna ativo um caminho ainda deficitário.
- Ligar apenas legacy direct: continua lento e deixa paridade pendente.
- Abaixar só confiança ou forçar cinco tokens: já medido, piora o wall.
- Portar somente o support 0731: não elimina dispatch/commit deficitários.
- Otimizar scheduler CPU ou troca final de logits: fatias pequenas.
- Repetir a hipótese KV fused/split: foi refutada no Vulkan sintético;
  a divergência completa requer localizar a primeira diferença do engine.
- Copiar `tp_batch_rows` para habilitar row-split de atenção sem novo
  contrato: altera gates/ownership; duplicação de atenção no verify deve
  ser medida antes de acrescentar outro all-reduce por camada.
- Remover guard de fill ou mudar sincronização como atalho: há histórico
  de faults; o baseline não aponta transporte como causa dominante.
- Mover o support ao worker agora: o worker tem 42 GiB de GTT e base
  de 35–36 GiB, support adiciona ~5,6 GiB antes do scratch. A folga precisa
  ser demonstrada; não resolve o custo nem a paridade do verify.

## 9. Referências locais

- [Baseline TP de 29/09](../handoffs/HANDOFF-2026-09-29-dspark-tp-baseline.md)
  e [análise dos artefatos](artifacts/dspark-tp-baseline-20260929/analysis.txt).
- [Causa dos artefatos, 24/08](AUDIT-2026-08-24-dspark-artefatos-causa-raiz.md).
- [Auditoria pós-fix, 24/08](AUDIT-2026-08-24b-dspark-pos-fix-contexto.md).
- [Recuperação funcional, 25/08](AUDIT-2026-08-25-dspark-recuperacao-funcional.md).
- [Estudo econômico anterior](../studies/STUDY-2026-08-20-dspark-roadmap-break-even.md).
- [Decode C1 atual](../handoffs/HANDOFF-2026-09-29-deepseek-decode-c1-final.md).
- [Paper DSpark local](../dspark.pdf), §§2 e 3.2; aplicado como referência
  de arquitetura/scheduler, sem importar promessas de speedup de serving.
