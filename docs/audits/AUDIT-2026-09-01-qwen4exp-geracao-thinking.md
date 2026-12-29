# AUDIT-2026-09-01 — Qwen4Exp: geração interrompida e loop no thinking

Data: 01/09/2026, America/Sao_Paulo  
Status: diagnóstico concluído; nenhuma correção de runtime aplicada nesta auditoria  
Severidade: crítica para o Qwen4Exp; não há evidência de regressão DeepSeek neste diagnóstico  
Modelo: `Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf` (3 shards, 73,44 GiB)  
DS4 auditado: `./ds4`, SHA-256 `9fc68223b88f81703b971789ef0ffc9c1f01d1c53ce3d1999d81349b5ea5bd7c`  
Referência: llama.cpp `250b61446efc`, `llama-cli 0.3.0-dev build 1`

## 1. Resumo executivo

Os dois sintomas são reais e têm a mesma causa predominante: o forward do
Qwen no DS4 produz uma distribuição de logits materialmente diferente da
implementação atual do llama.cpp. O erro já existe no primeiro vetor depois do
prefill, antes do sampler, e também aparece no backend CPU do DS4. O Vulkan
adiciona drift menor, mas não é a origem isolada.

Conclusões principais:

1. **A interrupção sem thinking não é limite de tokens.** O default é
   `n_predict=50000`, havia espaço no contexto, e a reprodução greedy selecionou
   explicitamente o token `248046` (`<|im_end|>`) no passo gerado 51. O runtime
   obedece ao fim de turno que o próprio forward tornou top-1.
2. **O loop de thinking não é causado pelo sampling.** Ele também aparece com
   `--temp 0`. No mesmo prompt e em greedy, o llama.cpp mantém raciocínio
   coerente; o DS4 começa a reformular e repetir a pergunta.
3. **O template/Jinja não é a causa primária atual.** Os prompts renderizados
   correspondem ao template do GGUF: 25 tokens em `--nothink` e 65 em
   `--think`; os primeiros tokens gerados também coincidem com o upstream.
4. **A divergência começa antes da geração autoregressiva.** No prompt
   no-thinking, DS4 CPU versus llama.cpp CPU tem RMS de logits `1,315752` e
   máximo absoluto `8,546962`. Vulkan versus DS4 CPU tem RMS bem menor,
   `0,195625`.
5. **K/V BF16 não é a causa raiz.** Mudar somente o QSA para F32 piorou o RMS
   contra upstream (`1,433757`). F16, que coincide com o tipo de cache do
   llama.cpp, melhorou pouco (`1,337429`) e não removeu o desvio comum.
6. **A correção de RMSNorm batch de ontem era necessária, mas insuficiente.**
   Ela retirou NaN/lixo grosseiro e recuperou uma continuação curta; não fechou
   a paridade end-to-end que o próprio plano ainda marcava como pendente.

Portanto, não se deve “corrigir” o sintoma ignorando `<|im_end|>`, impondo
penalidade de repetição, reduzindo o thinking ou exigindo uma flag de cache.
Essas medidas esconderiam o erro de logits e podem transformar uma resposta
curta em loop infinito.

## 2. Escopo e método

Foram auditados:

- o log fornecido em `logs/erro_qwen`;
- construção ChatML e thinking em `ds4.c`/`ds4_cli.c`;
- sampler, limites e reconhecimento de stop;
- forward Qwen CPU, executor Vulkan por token e prefill batch;
- estado GDN/PLE/QSA, tipos de cache e testes existentes;
- implementação Qwen4Exp do llama.cpp em
  `/home/terminator/llama.cpp/src/models/qwen4exp.cpp`;
- o handoff a partir de
  `docs/handoffs/HANDOFF-2026-08-26-qwen4exp.md:12973` e o plano a partir de
  `plan_qwen.md:5775`.

Foram usados controles com o mesmo GGUF, contexto 4096, prompt e greedy
(`temp=0`), além do caso estocástico original (`temp=1`, `top-k=20`,
`top-p=0,95`, `min-p=0,05`, seed 42). A comparação de logits usou o capturador
já presente em `tests/qwen4exp_llama_reference_dump.cpp`.

Não foram alterados kernels, sampler, template, políticas de cache ou código
DeepSeek. O único arquivo criado é este relatório.

## 3. Evidência funcional

### 3.1 Sem thinking: o modelo seleciona fim de turno cedo

No log original, o prompt tem 25 tokens e a resposta termina no meio da data:

```text
Brasil teve oficialmente **quatro** capitais ao longo da sua história,

1. **Salvador** (1549 a 1763)
2. **Rio de Janeiro** (1763
```

Ver `logs/erro_qwen:31-43`. O comando não informa `-n`; o default do código é
`50000` (`ds4_cli.c:1827-1837`). Em `ctx=4096`, o corte também não é falta de
espaço.

O controle greedy de 64 tokens tornou o motivo inequívoco:

```text
selected[48] = "present"
selected[49] = "e"
selected[50] = ")"
selected[51] = 248046 "<|im_end|>"
```

Ver `/tmp/ds4-qwen-nothink-consistency64-audit.log:96-100`, SHA-256
`f592e7a8a7f61a1772ac34f4d5c41578fce4c9028269f9c20c2e599565dc4e5a`.
O CLI encerra ao reconhecer esse token em `ds4_cli.c:1550-1563`, e o catálogo
Qwen o trata corretamente como fim de turno em `ds4.c:41263-41271`.

O backend CPU do DS4 reproduz o defeito funcional. Mesmo com `-n 128`, retorna
antes do orçamento e fornece somente Rio de Janeiro e Brasília, omitindo
Salvador:

```text
O Brasil já teve **três** capitais oficiais em sua história,

1. **Rio de Janeiro** (1763–1960)
2. **Brasília** (1960–1960)
```

Artefato: `/tmp/ds4-qwen-nothink-cpu-greedy128-audit.out`, SHA-256
`9b5c6e7d0feeef1ec671c12e9211fdc076be9920706d8f7d24e0252b7ee370e5`.

Na referência llama.cpp, o mesmo caso estocástico produz a lista completa de
Salvador, Rio de Janeiro e Brasília e permanece coerente até o orçamento de
256 tokens. Artefato:
`/tmp/llamacpp-qwen-nothink-seed42.log`, SHA-256
`8135324f96e379761c4f76f4b6332a30b53f3d735b96e38fe18e801906b7482b`.

Conclusão: o stop não está “cortando” um token válido por engano; o forward do
DS4 está atribuindo probabilidade excessiva ao fim de turno em uma trajetória
de geração já degradada.

### 3.2 Thinking: repetição também em greedy

O log original entra em repetição metalinguística:

```text
need respond in Portuguese. User: ...
... "quantas quantas" ...
The final. The. Final
```

Ver `logs/erro_qwen:78-90`. A execução só termina porque foi suspensa pelo
usuário, sem emitir `</think>`.

No controle greedy de 64 tokens, o DS4 já começa a reanalisar e reformular a
pergunta em vez de avançar para os fatos. Artefato:
`/tmp/ds4-qwen-think-greedy64-audit.log`, SHA-256
`a1049c95f63be512cd2b5024aac7ab049fe248b1f8ca28edd00047fd8ad06b3b`.

No llama.cpp, o mesmo prompt greedy começa assim e permanece coerente:

```text
We need answer in Portuguese. User asks: ...
Need provide accurate historical capitals. ... Salvador ..., Rio ...
```

Artefato: `/tmp/llamacpp-qwen-think-greedy64.log`, SHA-256
`0d5f84956c98cb8a31ec15599d4d2b4ae4f8a4788265fda06556edbd4f8e226b`.
A execução estocástica upstream também permaneceu coerente por 512 tokens:
`/tmp/llamacpp-qwen-think-seed42.log`, SHA-256
`3dd67e9f4163cb0b66cca129a22def68b0fe2742ee3227ddd2e73f75e57898dc`.

Conclusão: RNG, top-k, top-p e min-p podem mudar a sequência concreta, mas não
explicam o loop, pois o defeito sobrevive sem amostragem.

## 4. Evidência de template e prompt

O Qwen atual não recebe mais o system prompt histórico do DeepSeek quando o
usuário não o solicitou (`ds4_cli.c:524-529`). A montagem em
`ds4.c:40778-40904` corresponde ao template do GGUF:

- no-thinking: `<|im_start|>assistant\n<think>\n\n</think>\n\n`;
- thinking: system de esforço `xhigh`, depois
  `<|im_start|>assistant\n<think>\n`.

O upstream tokenizou o caso no-thinking em 25 IDs:

```text
248045,846,198,29456,299,58373,2694,296,172592,31035,174126,30,
37027,31363,45191,12181,248046,198,248045,74455,198,248068,271,
248069,271
```

No thinking, upstream e DS4 processam 65 tokens. As strings renderizadas e os
contadores coincidem nos dois runtimes. Além disso, o primeiro argmax coincide:
`O` (id 46) no no-thinking e `We` (id 1596) no thinking.

Artefatos de referência:

- `/tmp/llamacpp-qwen-nothink-chat-audit.summary`, SHA-256
  `558838032e3c8cc35d3b5926553e1358adba15139dd7ff51b4ac1fa89011c4af`;
- `/tmp/llamacpp-qwen-think-chat-audit.summary`, SHA-256
  `f1e23687610b4771f83c2cc37ed2cf1de17f7a25ee944f7e2cadc286dcc304aa`.

Isso descarta Jinja/ChatML como causa primária das duas reproduções atuais.
Permanece uma ressalva de teste: `--raw` não deve ser usado para passar uma
string ChatML e comparar specials, pois `build_prompt()` usa tokenização de
texto comum nessa opção (`ds4_cli.c:508-515`). Um prompt já renderizado deve
passar pela rota `ds4_tokenize_rendered_chat()`.

## 5. Comparação de logits

### 5.1 Primeiro passo no-thinking

Todos os casos abaixo usam os mesmos 25 tokens. O vetor do llama.cpp é a
referência. `overlap` mostra IDs comuns nos respectivos top-5/top-10/top-20/
top-64.

| Executor | Argmax | Máx. abs. vs llama | RMS vs llama | overlap 5/10/20/64 |
|---|---:|---:|---:|---:|
| llama.cpp CPU | 46 (`O`) | 0 | 0 | 5/10/20/64 |
| DS4 CPU (cache QSA F32) | 46 | 8,546962 | 1,315752 | 4/8/16/53 |
| DS4 Vulkan K/V BF16 | 46 | 8,415178 | 1,355103 | 4/9/15/51 |
| DS4 Vulkan K/V F32 | 46 | 9,217705 | 1,433757 | 4/9/15/51 |
| DS4 Vulkan K/V F16 | 46 | 8,408345 | 1,337429 | 4/7/15/51 |

Comparação interna:

- Vulkan BF16 versus DS4 CPU: RMS `0,195625`, máximo `1,115417`;
- Vulkan F32 versus DS4 CPU: RMS `0,266277`, máximo `1,460538`.

O DS4 CPU está quase tão distante do upstream quanto o Vulkan. Isso demonstra
que a maior parte do erro é comum à implementação Qwen do DS4; o backend
Vulkan adiciona um componente secundário.

O primeiro argmax coincidir não é gate suficiente. Na sequência greedy, DS4 e
llama.cpp coincidem até `O Brasil já teve **três** capitais oficiais` e
divergem no token gerado 11: DS4 escolhe ` em`, upstream escolhe ` ao`. Mais
tarde, o DS4 promove `<|im_end|>` a top-1 no passo 51.

### 5.2 Primeiro passo thinking

Com os mesmos 65 tokens, ambos escolhem `We` (id 1596), mas o vetor já está
distante:

| Métrica | Valor |
|---|---:|
| máximo absoluto | 9,219397 |
| RMS | 1,830313 |
| média absoluta | 1,476874 |
| overlap top-5/top-10/top-20/top-64 | 4/8/11/36 |

O top-2 do DS4 está quase empatado (`18,3255` contra `18,2973`), enquanto o
upstream tem separação maior (`21,9682` contra `20,8199`). Pequenos desvios nos
passos seguintes, portanto, mudam rapidamente a trajetória do raciocínio.

### 5.3 Artefatos dos vetores

- llama no-thinking:
  `/tmp/llamacpp-qwen-nothink-chat-audit.step-0.f32`, SHA-256
  `79d569eb3c856f847867db187a152a2cc360af6e23c78b2c8846da8b59b9421f`;
- DS4 Vulkan BF16:
  `/tmp/ds4-qwen-nothink-chat-valid-audit.json`, SHA-256
  `e5dafc1749d9fc9d9f270ec58c8f74b69a826aa917b162b127646976b9aa5a27`;
- DS4 Vulkan F32:
  `/tmp/ds4-qwen-nothink-chat-f32-audit.json`, SHA-256
  `2a1be32f4c863cac8b46b08cdd2affef74ce1989ada29b08abd174d5457f1715`;
- DS4 Vulkan F16:
  `/tmp/ds4-qwen-nothink-chat-f16-audit.json`, SHA-256
  `73b756c66c7789373a83db6f10b98a63c02146f0f334c935c7919bf22d05123e`;
- DS4 CPU:
  `/tmp/ds4-qwen-nothink-chat-cpu-audit.json`, SHA-256
  `33731a9e8703f53fdd7d9d3ed308c447d094691656a7ac0a9508019375bc03d5`;
- llama thinking:
  `/tmp/llamacpp-qwen-think-chat-audit.step-0.f32`, SHA-256
  `2b6c1cccb0b4011cf4e2fd647681f794ff392ac92aa328362e9a887f7aabddd0`;
- DS4 thinking:
  `/tmp/ds4-qwen-think-chat-audit.json`, SHA-256
  `ae20a17a6d06889ad0968b6e180603542f1b80b088827f08d940ad40d4a32df0`.

## 6. Achados no código

### QWEN-A1 — Falta paridade end-to-end do forward comum (crítico)

O backend CPU do DS4 já produz o fim prematuro e um vetor de logits com RMS
`1,315752` contra llama.cpp. Logo, investigar somente shaders Vulkan, BF16 ou
sampler não fecha a causa.

O histórico já continha essa evidência: o handoff registrou um prompt raw de
10 tokens em que o argmax divergiu, com máximo `7,789533` e RMS `1,543628`
(`HANDOFF...:370-379`). Também localizou o primeiro desvio material em
`l_last` da camada 7, depois de erros pequenos até a camada 4
(`HANDOFF...:934-952`). A camada 7 é uma camada de full attention/QSA e seu
MoE, portanto é um ponto inicial útil para a bisseção, mas a auditoria atual
não atribui a causa exclusivamente ao QSA.

Impacto: explica tanto a promoção precoce de `<|im_end|>` quanto a perda de
trajetória no thinking.

### QWEN-A2 — O gate de aceite fechou um caso que ainda estava explicitamente pendente (crítico)

`tests/fixtures/qwen4_exp/reference.json:14712-14737` mantém:

- `logits: []`;
- `qsa_selected_ids: []`;
- `ple_row_ids: []`;
- `strict_logits: pending`.

O plano também mantém como pendentes o conjunto completo de fixtures
(`plan_qwen.md:2698-2699`), a paridade estrita upstream
(`plan_qwen.md:2752-2757`) e o Q2 end-to-end
(`plan_qwen.md:3012-3039`). Apesar disso, o checkpoint final declarou o
prefill encerrado após:

- um primeiro argmax igual;
- um vetor ainda com `max_abs=2,25060081`;
- apenas oito tokens de continuação: `A cor da cueca vermelha de`.

Ver `plan_qwen.md:5775-5800` e `HANDOFF...:12937-12951`. Esse gate detecta NaN
e erros grosseiros de layout, mas não detecta degeneração, EOT precoce nem
drift acumulado em respostas reais.

### QWEN-A3 — Prefill batch e decode por token são dois grafos sem gate cruzado atual (alto)

O decode executa `qwen_vulkan_executor_eval_token()`
(`ds4.c:59948-60095`). O prefill executa outro grafo,
`qwen_vulkan_executor_eval_batch()` (`ds4.c:60098-60287`), incluindo rotas
batch próprias para HC, PLE, GDN e MoE.

O handoff usou `DS4_QWEN_VULKAN_EXECUTOR_TOKEN_ONLY=1` para localizar o bug
anterior no batch (`HANDOFF...:12169-12182` e `12239-12248`). Essa chave não
existe mais no código atual, embora a documentação histórica a tratasse como
diagnóstico preservado. Assim, não há hoje uma forma direta e estável de
comparar o mesmo prompt no grafo batch e no grafo token por token.

`--decode-consistency` também não resolve essa lacuna. No teste atual ele
retornou `max_abs=0`, mas comparou uma sessão live do DS4 com um novo prefill do
próprio DS4 (`ds4_cli.c:1000-1110`). Isso prova consistência interna para a
mesma implementação, não correção contra llama.cpp nem equivalência entre os
dois grafos Vulkan.

### QWEN-A4 — Contrato de precisão do cache não coincide com o upstream (alto, contribuinte)

O llama.cpp auditado cria K e V em F16 para as 12 camadas de atenção:

```text
K (f16): 48.00 MiB, V (f16): 48.00 MiB
Flash Attention enabled
```

No DS4:

- CPU grava `full_k`/`full_v` em buffers F32 por `memcpy`
  (`ds4.c:59814-59819`);
- Vulkan escolhe K/V BF16 por default (`ds4.c:52610-52647` e
  `53276-53317`);
- o arredondamento F16 explícito ocorre apenas na saída da atenção, antes do
  gate (`ds4.c:59891-59896` e `59705-59710`).

O controle F16 melhorou o RMS de `1,355103` para `1,337429`, apenas 1,3%, e
não aproximou suficientemente o DS4 do upstream. Portanto essa diferença é
real e deve ser alinhada durante a correção, mas não explica sozinha o defeito.
F32 também não é solução: marcou RMS `1,433757`.

### QWEN-A5 — Stop correto, porém sem observabilidade no caminho normal (médio)

O CLI simplesmente sai do loop em `ds4_cli.c:1563`, sem registrar:

- ID/texto do token de stop;
- motivo (`EOG`, tag de thinking, limite, contexto ou interrupção);
- quantidade gerada.

Isso fez um EOT promovido por logits ruins parecer corte arbitrário. A solução
posterior deve expor o motivo em diagnóstico/teste e em métricas internas, sem
exigir um opt-in para o comportamento correto.

Há ainda uma lacuna de catálogo: llama.cpp reconhece como EOG os IDs 248044,
248046, 248063, 248064 e 248065; o DS4 Qwen reconhece somente o EOS de metadata
(248046 neste GGUF) e `im_end` (`ds4.c:40650-40662` e `41263-41271`). Isso não
causou o corte atual, mas pode deixar de encerrar outras saídas especiais.

### QWEN-A6 — Comentário de sampling atribui repetição sem evidência (baixo)

`ds4_cli.c:530-537` associa a continuação quase duplicada à cauda longa e fixa
`min-p=0,05`. O controle greedy mostra que a repetição existe sem cauda e sem
RNG. A configuração pode continuar sendo a configuração publicada/pretendida,
mas não deve ser tratada como correção do bug.

### QWEN-A7 — Thinking não possui contenção operacional (médio, não raiz)

O llama.cpp oferece orçamento explícito de reasoning. O DS4 limita apenas
pela capacidade total do contexto e por `n_predict`; quando o forward entra em
loop, pode consumir milhares de tokens sem sair de `<think>`. Um orçamento e
detecção de degeneração são guardrails úteis depois da paridade, mas não podem
substituir a correção numérica.

## 7. Hipóteses descartadas ou rebaixadas

| Hipótese | Resultado |
|---|---|
| `-n`/orçamento curto | descartada: default 50000; EOT explícito no passo 51 |
| contexto 4096 cheio | descartada: havia milhares de posições livres |
| Jinja/ChatML incorreto | descartada como causa primária: prefixos e 25/65 tokens coincidem |
| sampler/RNG | descartada como raiz: greedy também falha |
| somente K/V BF16 | descartada: F32 não melhora; CPU F32 também falha |
| somente Vulkan | descartada: DS4 CPU reproduz corte e grande drift |
| corrupção incremental live | descartada no DS4: live versus novo prefill teve `max_abs=0` |
| stop token classificado errado | descartada: 248046 é o fim ChatML correto |
| correção por ignorar EOT | rejeitada: mascararia logits ruins e arriscaria loop |

## 8. Roteiro recomendado para a correção posterior

### Fase 1 — Tornar o prompt real um golden obrigatório

Usar os dois prompts desta auditoria, não apenas `Hello`:

1. no-thinking, 25 tokens;
2. thinking xhigh, 65 tokens.

Congelar para cada um:

- IDs renderizados;
- logits após o prefill;
- top-64 e margens;
- pelo menos 128 passos greedy teacher-forced;
- token de stop e posição;
- checkpoints intermediários por camada.

Integrar `tests/qwen4exp_llama_reference_dump.cpp` ao fluxo de geração de
fixtures. O CI não precisa carregar 73 GiB; a fixture congelada precisa, porém,
ser consumida por um teste local obrigatório de release.

### Fase 2 — Corrigir primeiro DS4 CPU versus llama.cpp CPU

Enquanto DS4 CPU mantiver RMS `1,315752` e terminar cedo, otimizar Vulkan não
resolve o produto. A bisseção deve começar com o mesmo GGUF e o mesmo prefixo,
comparando por camada:

1. embedding e HC attention;
2. PLE na camada 1;
3. GDN em camadas 0–6;
4. full attention/QSA na camada 7;
5. router, top-10, experts e shared expert;
6. HC combine e `l_last`;
7. output HC e logits.

O handoff já indica que o primeiro desvio material aparece em `l_last-7`.
Reusar os callbacks existentes para `hc_*`, `linear_attn_*`, `q_conv`,
`k_conv`, `v_conv`, `ffn_moe_*`, `attn_output`, `final_output` e `l_last`.

Comparações prioritárias de semântica numérica:

- tipo e momento de quantização das ativações nos matmuls quantizados;
- ordem de redução HC/MoE e precisão de acumuladores;
- K/V F16 do QSA e fronteira do Flash Attention;
- GDN fused versus recorrência DS4;
- RMSNorm/epsilon e RoPE por cabeça;
- saída pre-gate e arredondamentos manuais.

Não assumir que um mesmo argmax em `Hello` valida o vetor completo.

### Fase 3 — Depois, separar Vulkan token e batch

Restaurar como teste interno estável, não como opção de produto, a execução do
prefill token por token. Para cada checkpoint:

```text
llama.cpp CPU
      ↓
DS4 CPU
      ↓
DS4 Vulkan token
      ↓
DS4 Vulkan batch
```

Comparar o residual ao fim de cada camada e localizar o primeiro desvio. A
instrumentação deve copiar checkpoints para buffers device-resident e ler
somente depois do submit; o próprio handoff documenta que leituras no meio do
command buffer perturbavam a execução.

### Fase 4 — Só após paridade, revisar sampling e stop

1. Validar a cadeia `temp/top-k/top-p/min-p` contra distribuições congeladas.
2. Tornar o motivo de término observável em teste e telemetria.
3. Completar o catálogo EOG do Qwen.
4. Adicionar orçamento/anti-loop para thinking como proteção, não como cura.

### Fase 5 — Proteger DeepSeek

Toda mudança de template, EOG, cache, attention e reasoning deve ser isolada
por família Qwen. Antes de aceitar a correção:

- executar os testes Qwen CPU/Vulkan e os goldens acima;
- executar a suíte DeepSeek existente sem alterar seus markers, stop tokens,
  sampler default ou layout de KV;
- confirmar uma conversa DeepSeek `--nothink` e `--think` multi-turn;
- confirmar que nenhuma condição global de sampler/stop foi mudada para
  acomodar o Qwen.

## 9. Critérios de aceite da solução

A correção posterior só deve ser declarada concluída quando:

1. os prompts Qwen continuarem idênticos ao template oficial (25 e 65 tokens);
2. DS4 CPU e llama.cpp mantiverem top-1 e top-k compatíveis durante uma
   continuação greedy longa, não somente no primeiro token;
3. Vulkan token e Vulkan batch passarem o mesmo golden sem desvio discreto;
4. no-thinking citar Salvador, Rio de Janeiro e Brasília e só emitir EOG após
   completar a resposta;
5. thinking permanecer coerente por pelo menos 512 tokens ou encerrar
   naturalmente, sem n-gramas repetidos em loop;
6. o modo normal funcionar sem variáveis de ambiente ou políticas opt-in;
7. o motivo de término seja verificável nos testes;
8. a suíte DeepSeek/GLM/Vulkan permaneça verde.

## 10. Conclusão

O bug de ontem foi uma falha grave de layout no RMSNorm batch e foi corrigido,
mas o checkpoint foi encerrado cedo demais. O Qwen atual ainda não possui
paridade de forward suficiente para geração confiável. O corte e o loop não
são dois bugs independentes de interface: são manifestações diferentes do
mesmo drift numérico/semântico que já aparece no backend CPU e é amplificado
ao longo da geração.

A próxima correção deve começar pelo golden real DS4 CPU versus llama.cpp e
pela bisseção do primeiro desvio por camada. Alterar stop, penalidade,
reasoning budget ou política BF16 como solução principal não atende ao defeito
demonstrado nesta auditoria.
