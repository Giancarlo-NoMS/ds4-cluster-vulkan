# Revisão da campanha DSpark 4A/4B/4C e próximo teste de código

Data: 2026-09-30. Fonte: [handoff 4A/4B](../handoffs/HANDOFF-2026-09-29-dspark-campanha-4a-4b.md),
código atual e artefatos existentes. Binário local conferido:
`767ccbafbbccabec`. Nenhum modelo, teste ou build executado nesta revisão;
código de produção e ferramentas da campanha não foram alterados.
[Evidências, hashes e recálculos](artifacts/dspark-review-4ab-20260930/review-evidence.json).

## 1. Veredito

A direção da campanha está correta e há ganhos reais nas cópias de estado.
É correto manter o protótipo coopmat medido fora da produção. **Não está
tudo demonstrado: 4B ainda não permite encerrar a investigação de
correção, o parser tem outro erro e o scheduler precisa de mais ajustes.**

**Vale testar geração de código agora**, antes de concluir que o DSpark
não pode ganhar ou partir diretamente para seed fusion. Porém, o teste
Pong atual já pede código e usa um formato inadequado para avaliar uma
resposta de chat por instrução (§5).

## 2. O que os dados sustentam

- A agregação de tempos TS passou a usar a última coluna corretamente.
  O perfil com fases soma 3.880,05 ms no líder, dos quais 1.433,22 ms de
  verify; esses números batem com o log bruto.
- `metal_graph_state_copy` substitui as cópias host por cópias device
  nos caminhos de fronteira/prefixo. A barreira Vulkan usa ALL_COMMANDS
  e MEMORY_WRITE→MEMORY_READ|WRITE, incluindo transferências. O código
  sustenta a intenção de ordenar compute/copy/compute.
- Os runs `rw-4b-direct1/2` reproduzem 11,20/11,35 t/s, 263,45/261,67
  ms por verify, nove PREFIX e zero replay. O smoke final reproduz
  11,08 t/s e 263,13 ms. O ganho sobre 9,83 t/s é real; ainda perde
  para a base de ~13,7–13,8 t/s.
- O M30 coopmat perde em todas as shapes medidas. Acrescentar conversão
  de ativações ao custo não tornaria esse protótipo vencedor.
- O guard econômico efetivamente chegou ao bypass em experimentos
  direct e safe. Isso comprova os casos exercitados, não todos os
  padrões possíveis de lucro/prejuízo dentro da janela.

## 3. Correções e limites do handoff

### R01 — 4B localiza uma fronteira, mas não prova a causa exclusiva

Os dumps mostram `attn_norm` e `q_lora_norm` iguais no layer 0 e
`hc_attn_post` diferente. Esse último já contém a **saída de atenção,
projeções e expansão HC**, não apenas o resultado do kernel de atenção.
Entre essas fronteiras existem q_b, normalização/RoPE, KV, caches,
atenção, inverse RoPE, output_a/output_b e HC. Igualdade do q_lora não
prova igualdade de todas as entradas desses operadores.

"É ordem de redução; não há máscara/posição/cache/ownership errado"
deve ser tratado como **hipótese compatível com os dados**, não causa
demonstrada. Crescimento gradual do erro também não exclui defeito
estrutural pequeno. TOPS 26/26 compara argmax GPU e CPU dos **mesmos
logits batch** (`ds4.c:39343`); não compara o forward batch ao decode CPU.
MATCH nos blocos exercitados não qualifica estados após PREFIX/rollback.

Próxima investigação mínima: comparar, no layer 0 e na mesma fronteira,
Q/KV finais, posições, linhas raw/compressed efetivamente visíveis,
`kqv_out`, `kqv_back`, `attn_low`, `attn_out` e parâmetros HC. Depois
substituir isoladamente o consumidor de atenção pelo caminho M=1 e
observar se elimina a diferença. Se não eliminar, seguir até o primeiro
operador que diverge. Não promover direct apenas documentando o logit
drift antes de concluir isso e qualificar qualidade/estado.

Outra correção: pos=10 foi descrito como "B=2 parcial", mas o arquivo
`ab_hc_attn_post-0_pos10_batch_n81920.bin` contém **cinco** linhas de
16.384 elementos; foram comparadas **duas** linhas aceitas no replay.
Registrar `verified_rows=5`, `compared_rows=2`, `accepted_rows=2`.
O script limita o B à disponibilidade de seq e mistura essas grandezas.
Também escolhe a primeira diferença por camada/nome, sem ordenar os
operadores pelo grafo; a fronteira encontrada não é automaticamente
o primeiro operador que diverge.

### R02 — contagem de dispatches por fase ainda está errada

Em `parse_ts.py:87`, `stage_cnt[stage] += count[name]` usa o total do
kernel **em todas as fases**, repetindo esse total em cada fase.
Os tempos estão corretos; as contagens por fase não.

| Fase do líder | Dispatches publicados | Dispatches corretos |
|---|---:|---:|
| verify | 45.643 | **18.027** |
| replay | 58.245 | **35.671** |
| seed | 58.245 | **13.593** |
| unspecified | 52.449 | **2.463** |
| propose | 38.513 | **1.268** |

Total correto: 71.022. Acumular também `count[(stage,name)]` ao ler o
log. No worker são 18.006 dispatches verify e 51.628 unspecified.

O worker **participa do replay**, como requerido pelo TP; a ausência
da tag replay no log não significa ausência de trabalho. O próprio
código do líder explicita essa participação (`ds4.c:95539`), e os
caminhos do worker fazem decode em conjunto. Completar tags seed/replay
no worker antes de afirmar perfil integral por fase/rank.

### R03 — linhagem e percentuais precisam identificar revisão e contrato

`status-rw-4a-prof.txt` e `status-rw-4b-direct1/2.txt` registram
**`0d138fd5c1b85689`**, omitido na linhagem do handoff. O perfil de
3.880 ms é **safe GEN=32**, não direct do binário final. As frações
verify 36,9%, replay 34,5% e propose 4,8% descrevem esse run específico.
Eliminar replay muda o denominador: 4,8% não justifica encerrar
otimização/alinhamento do drafter no direct.

`net_saved=-150,609 ms` também é de `rw-4b-direct1`, anterior à mudança
do crédito para o mínimo de decode. No smoke final é **−713,187 ms**;
em `rw-u03b-noguard`, **−550,655 ms**. Não está demonstrado que o
binário final ficou "a 150 ms do empate".

Mesmo o crédito corrigido é um estimador; comparar tempo de geração
contra uma base da mesma revisão/configuração. Fixando artificialmente
o trace final de 64 tokens, o orçamento de V para empatar seria
**180,85–184,47 ms por verify** com base 13,84–13,69 t/s, contra
263,13 ms observados. É uma conta de sensibilidade, não previsão;
aceitação e custos mudam em outro prompt. "+29% de aceitação" precisa
definir denominador, custo e contrato e não é uma meta universal.

Os −3,8% em GEN=1024 pertencem ao run antigo `d4d558c1a9f7427e`, com
três janelas safe, não qualificam o scheduler final de uma janela.

### R04 — U03 ainda reseta backoff antes de fechar a janela

`measured_profitable` usa o saldo acumulado **até o ciclo atual**.
`ds4.c:78656` zera o nível sem exigir `sched_cycles>=break_even_window`;
só o ramo de prejuízo exige a janela completa. Uma janela pode começar
com lucro, resetar o nível e terminar deficitária. Repetir esse padrão
pode impedir o bypass após três janelas deficitárias.

Decidir reset e incremento no mesmo ponto de fechamento da janela.
Além disso:

- `measured_unprofitable` exige `accepted!=0`; janelas com zero
  aceitação e custo positivo continuam dependendo dos heurísticos.
- Os defaults econômicos do **direct continuam desligados**: janela=0
  e ratio=0. Os runs com guard usaram overrides explícitos. Documentar
  isso, principalmente no teste de código.
- Cold-skip ainda compara logit bruto a 0,5; seleção de prefixo usa
  sigmoid (`ds4.c:78592`, `93463`, `93643`). Essa pendência permanece.
- O mínimo de decode observado na sessão é conservador, mas pode
  subestimar custo em contexto crescente; não chamar `saved` de tempo
  poupado medido contra a base. Bypass permanente também impede avaliar
  um segmento de código posterior; medir por segmento e por pedido.

### R05 — rejeitar este coopmat não estabelece o piso de todo o verify

A decisão de não integrar M30 é correta. Mas a ilha não mede toda a
preparação: x32→x16 acontece no host **antes** do relógio (`tests/test_vk_microbench.c:4460`).
As linhas de padding também recebem valores aleatórios, em vez do zero
descrito. Para operadores lineares independentes isso não invalida as
colunas úteis, mas diverge do contrato pretendido de padding.

A precisão verifica apenas oito elementos por shape/B, com referências
distintas (Q8×x32 para SIMD e Q8×x16 para CM). Há linhas CHECK; não foi
qualificado todo o layout, nem o erro contra a mesma referência FP32.
Essas limitações reforçam não promover; não é necessário repetir esse
protótipo apenas para rejeitá-lo.

RR=2..8 cobre uma variação de geometria. A faixa de V é 262,0–270,1 ms
(3,1% entre extremos). Sem contadores e controle estatístico, um platô
não prova ausência de limite de banda/registradores nem estabelece um
piso arquitetural de 262 ms. Outras geometrias, redução de gates,
especialização FP16 e MoE por multiplicidade continuam hipóteses abertas.
Não priorizá-las antes da medição de código/alinhamento.

## 4. O que falta antes de promoção

1. Corrigir parser/linhagem e a decisão por janela do scheduler.
2. Completar a causa do primeiro drift e qualificar estados de prefixo,
   restore e wrap/compressão em ambos os ranks.
3. Conferir template e saída da base; medir código representativo (§5).
4. Auditar taps, posição, cache do support e escala de confiança.
5. Só então experimentar seed+drafts: continua relevante, mas exige
   cinco slots/contrato TP e não substitui a correção do estado.

O fault da suíte completa permanece pendente. Passar framing, dumps
limitados e smoke não equivale a uma qualificação geral de correção.

## 5. Testar código: sim, com formato e saída representativos

O prompt histórico é literalmente `faca um jogo pong html js`.
Entretanto, `dspark-tp-run.sh` fixa **`--raw`**, e a CLI nesse modo
tokeniza texto sem `ds4_encode_chat_prompt` (`ds4_cli.c:639`). Os outputs
de 64 tokens são fragmentos de package.json; o run de 1024 contém
marcadores `<｜begin▁of▁file...>` e outro arquivo de piadas. Isso é uma
carga de continuação textual, não evidência de uma resposta funcional
ao pedido de Pong. Não permite concluir qualidade ruim apenas por DSpark,
pois o safe reproduz a base dessa configuração.

Usar **template de chat correto com modo de raciocínio explícito** em
todos os braços, ou um prefixo de código real em modo completion.
Preservar o teste raw antigo como referência histórica separada.
A [documentação oficial do DeepSeek-V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark#chat-template)
descreve o formato de chat; conferir se o encoder local corresponde ao
checkpoint/tokenizer. Não alterar tokenizer ou weights com base apenas
nesses outputs.

Código é um domínio relevante: a avaliação dos autores inclui
HumanEval, MBPP e LiveCodeBench no [DeepSpec](https://github.com/deepseek-ai/DeepSpec#evaluation).
Isso não demonstra que código será o melhor caso **desta quantização e
implementação**; precisa ser medido. Separar geração de código de
raciocínio, explicações e outputs de ferramentas.

Bateria inicial proposta:

- **Três tarefas**: Pong completo em HTML/JS; módulo Python com
  validação/serialização CSV; implementação C com parser e tratamento
  de erros. Usar pedidos que deem 512–1024 tokens úteis, com ctx=2048
  e prompt+saída dentro da capacidade. Parar no EOS normalmente.
- **Braços**: base; safe default; direct sem guard para medir potencial;
  direct com guard econômico explícito para medir comportamento real.
  Começar c0 como diagnóstico e depois comparar confiança calibrada.
- Mesmo binário nos ranks, modelo, template, modo, seed e temperatura;
  ordem alternada e pelo menos três repetições. Primeiro greedy para
  facilitar comparação. Baseline também deve produzir código adequado.
- Salvar tokens/logs/saída, t/s e tempo de resposta, tokens efetivamente
  gerados, média de drafts mantidos por ciclo, histograma de aceitação,
  miss-first, V/B real, proposer, snapshots, replay, bypass e defaults
  resolvidos. Reportar início e trechos já escrevendo código separadamente,
  sem excluir o início da métrica do pedido inteiro.
- Inspecionar sintaxe e cumprimento do pedido. Safe deve reproduzir a
  referência no contrato esperado; direct precisa de avaliação de estado
  e qualidade, além de velocidade. Igualdade de saída em poucas amostras
  não substitui a investigação de 4B.

Exemplo de pedido inicial, para o modo chat:

> Gere um único arquivo index.html com um jogo Pong completo. Use Canvas,
> JavaScript puro e CSS embutido, sem dependências externas. Inclua controles
> W/S e setas, placar, colisões, reinício e pausa. Entregue somente o arquivo
> completo, sem Markdown nem explicações.

Executar essa bateria somente pela fila destacada, um run por vez, com
os guards vigentes. Nesta revisão foi preparada a recomendação; a bateria
não foi iniciada e não houve mensagem enviada a outro agente.
