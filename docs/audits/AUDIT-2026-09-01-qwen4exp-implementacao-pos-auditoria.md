# AUDIT-2026-09-01 — Qwen4Exp: implementação pós-auditoria

Data: 01/09/2026, America/Sao_Paulo
Status: correções implementadas e validadas nos cenários reproduzidos
Modelo principal: Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf
Referência: llama.cpp 250b61446efc
Audit de origem: [AUDIT-2026-09-01-qwen4exp-geracao-thinking.md](AUDIT-2026-09-01-qwen4exp-geracao-thinking.md)

## 1. Resultado

O defeito reproduzido anteriormente foi corrigido no forward do Qwen4Exp.
O erro principal estava na transformação dos coeficientes da recorrência GDN,
compartilhada por CPU e Vulkan. Depois da correção:

- --nothink deixou de encerrar a resposta no meio e completou a resposta
  histórica com Salvador, Rio de Janeiro e Brasília;
- o encerramento ocorreu pelo token ChatML correto (<|im_end|>, id 248046),
  com motivo registrado como eog;
- o thinking deixou de apresentar o loop imediato e a repetição metalinguística
  observados em logs/erro_qwen; uma execução greedy permaneceu coerente até o
  limite explícito de 512 tokens;
- as rotas CPU, Vulkan token e Vulkan batch foram exercitadas sem falha;
- a suíte de paridade Vulkan terminou com 1956 checks, 0 failures.

A conclusão é positiva para o problema reportado. A única ressalva é que o
teste longo de thinking foi deliberadamente limitado a 512 tokens e terminou
por limit; portanto ele demonstra estabilidade contra o loop antigo, mas não
é uma prova de encerramento natural da cadeia de reasoning nesse orçamento.

## 2. Sintoma original e diagnóstico confirmado

O comportamento inicial tinha duas manifestações:

1. no-thinking começava com uma resposta plausível, mas terminava cedo, às
   vezes duplicando o início da resposta;
2. thinking entrava em uma sequência de reformulação e repetição, incluindo
   trechos como “quantas quantas” e “The final. The. Final”.

O audit anterior já havia descartado como causa primária o limite de tokens,
contexto cheio, Jinja/ChatML, RNG, sampler e o fato de ser exclusivamente um
problema Vulkan. O DS4 CPU também divergia do llama.cpp antes da geração, e o
token de fim de turno era escolhido pelo próprio forward degradado.

A bisseção adicional dos tensores de uma camada GDN isolou a divergência. As
projeções Q/K/V, convolução causal e z já coincidiam praticamente com a
referência. O primeiro erro material estava na transformação do parâmetro de
decaimento e propagava-se para a saída GDN, para o restante do bloco e para os
logits.

## 3. Causa-raiz: representação de ssm_a

No llama.cpp, o cálculo de uma etapa GDN é, conceitualmente:

~~~
gate  = softplus(alpha + dt_bias) * ssm_a
decay = exp(gate)
~~~

O tensor ssm_a lido do GGUF já está na forma dobrada:

~~~
ssm_a = -exp(A_log)
~~~

O código antigo do DS4 tratava esse valor como se ainda fosse A_log. Ele
calculava uma nova exponencial e depois fazia uma exponencial negativa:

~~~
a_exp = exp(ssm_a)                 // incorreto: exp aplicado duas vezes
decay = exp(-a_exp * softplus(...))
~~~

Isso alterava a dinâmica da recorrência e fazia o decaimento ficar próximo de
1 em uma faixa indevida. A implementação corrigida preserva diretamente o
valor negativo fornecido pelo modelo:

~~~
decay = exp(ssm_a * softplus(alpha + dt_bias))
~~~

A correção foi aplicada de forma idêntica na referência CPU e no shader Vulkan,
com comentários e nomes de parâmetros atualizados para deixar explícito que o
valor é a_neg_exp, e não o logaritmo A_log.

Arquivos centrais:

- ds4_qwen4exp.c:1380 — transformação CPU dos coeficientes GDN;
- ds4_qwen4exp.h:324 — contrato/documentação da API;
- vulkan/shaders/vk_gdn_coefficients.comp:1 — transformação Vulkan;
- vulkan/shaders/vk_gdn_coefficients.comp:54 — cálculo de gate e decay;
- tests/test_qwen4exp_gdn.c — expectativas atualizadas para a representação
  dobrada do GGUF.

O shader foi recompilado para os artefatos SPIR-V/H pelo make; não ficou uma
correção apenas no código-fonte GLSL.

## 4. Evidência numérica da correção

Foi comparado o traço da camada GDN contra a implementação de referência do
llama.cpp, mantendo o mesmo modelo e entrada.

| Vetor comparado | Antes | Depois |
|---|---:|---:|
| gdn_out RMS | 0,0303024206 | 2,58820983e-8 |
| gdn_out máximo absoluto | 0,63950253 | 5,59e-7 |
| linear_attn_out RMS | aproximadamente 0,04512 | 3,7183045e-8 |
| linear_attn_out máximo absoluto | materialmente divergente | 2,02e-7 |

As projeções e a convolução que já estavam corretas permaneceram dentro da
faixa de erro de arredondamento, na ordem de 1e-6 ou menor. Isso confirma que
a alteração não foi uma contenção heurística na saída: ela corrigiu o vetor
intermediário que alimentava a divergência.

## 5. Alterações realizadas no Qwen4Exp

### 5.1 Forward CPU e GDN

- Corrigida a interpretação de ssm_a para -exp(A_log).
- Corrigido o cálculo de decay na transformação CPU.
- Renomeados argumentos e variáveis locais de a_log para a_neg_exp onde
  representavam o tensor já dobrado.
- Adicionado traço de ssm_norm, além de z, GDN e HC, para permitir nova
  bisseção por camada caso outro modelo revele divergência.
- Mantida a recorrência GDN agrupada com estado persistente entre tokens.

### 5.2 Forward Vulkan

- Aplicada a mesma semântica de ssm_a no shader de coeficientes GDN.
- Recompilados os shaders Vulkan e seus headers/SPIR-V.
- Mantidos no dispositivo Q/K/V, histórico e coeficientes da frente GDN
  quando a rota residente está ativa.
- Mantida a projeção de saída ssm_out no dispositivo quando o tipo do tensor
  é suportado.
- Restaurado o caminho diagnóstico token-only por meio de
  DS4_QWEN_VULKAN_EXECUTOR_TOKEN_ONLY=1. O padrão de produto continua sendo
  o prefill batch residente; a variável existe apenas para comparar os dois
  grafos em testes e investigações futuras.

### 5.3 Matmuls e ativações quantizadas

- Implementadas/validadas as rotas de ativação Q8 para os produtos Qwen com
  pesos Q5/Q4/IQ2/IQ3/IQ4, incluindo quantização Q8_K e Q8_0 onde o contrato
  do tipo exige.
- Adicionados kernels Vulkan Q4_K×Q8_K e Q6_K×Q8_K e seus testes isolados.
- O caminho Q6 foi mantido fora da execução Qwen end-to-end quando a precisão
  acumulada do grafo completo piorava a trajetória; o kernel isolado continua
  coberto pela suíte. Essa decisão evita trocar um erro de forward por outro
  silencioso.

### 5.4 Correções Qwen anteriores preservadas e integradas

As correções estruturais feitas durante a investigação também permanecem no
runtime:

- RoPE/mRoPE específico do Qwen no CPU;
- cálculo QSA com célula raw, média e RMSNorm agrupados conforme o contrato
  observado no modelo;
- posição inicial correta do primeiro bloco e chave transformada por célula;
- scratch e views Vulkan para índices QSA;
- seletor Vulkan consciente do modelo, mantendo o seletor legado para os
  demais caminhos;
- rotas PLE, HC, MoE, router top-10 e shared expert com staging/residência
  Vulkan apropriados;
- correção anterior do RMSNorm batch, que removeu NaN/lixo grosseiro, agora
  complementada pela correção GDN.

## 6. Alterações no ciclo de geração

### 6.1 Rota de sessão para todo Qwen

ds4_cli.c:1361-1374 agora encaminha todo Qwen4Exp para
run_sampled_generation(), inclusive geração greedy (--temp 0). Isso garante
que o mesmo caminho aplique consistentemente:

- catálogo de tokens EOG do Qwen;
- controle --think/--nothink;
- registro do motivo de término;
- contenção de ciclo exato no thinking.

A condição é específica de ds4_engine_is_qwen4exp(engine) e não altera a
default path do DeepSeek.

### 6.2 Catálogo de fim de geração

O catálogo Qwen foi ampliado e validado para os IDs:

~~~
248044, 248046, 248063, 248064, 248065
~~~

O token 248046 (<|im_end|>) continua sendo reconhecido como fim de turno.
A mudança não mascara um EOG: ela apenas garante que todas as variantes
especiais reconhecidas pelo llama.cpp também sejam tratadas pelo Qwen do DS4.
O catálogo é consultado somente para Qwen.

### 6.3 Observabilidade do stop

Com DS4_LOG_TIMING, o caminho de geração agora registra:

~~~
generation stop reason=<eog|think-control|limit|...>
token=<id ou none> text="<texto>"
generated=<quantidade> think=<modo>
~~~

Isso separa fim natural, controle de thinking, limite explícito, contexto e
interrupção manual. O comportamento correto não depende dessa variável; ela
apenas torna a causa observável em diagnóstico.

### 6.4 Contenção de ciclo no thinking

Foi adicionado um guard Qwen-only para ciclos exatos de tokens. Ele só dispara
após quatro repetições completas do mesmo bloco de 4 a 16 tokens. Assim, uma
palavra repetida, uma lista numerada ou uma repetição normal de texto não é
tratada como loop. O guard não é executado para DeepSeek, GLM nem para o
Qwen em no-thinking.

Ele é uma proteção operacional para uma falha futura; não foi usado como
substituto da correção GDN. Nos testes pós-correção, o guard não foi acionado.

## 7. Testes executados

### 7.1 Compilação

- make -j2 vulkan — concluído; gerou e vinculou ds4, ds4-server, ds4-bench,
  ds4-eval e ds4-agent.
- make -B ds4_cpu.o — concluído.
- Permaneceram somente warnings já conhecidos do projeto; não houve erro de
  compilação ou link.

### 7.2 Bateria CPU Qwen

Com os testes de perfil, PLE, HC, GDN, MoE, QSA, output e state:

~~~
make -j2 test-qwen4exp-profile test-qwen4exp-ple \
  test-qwen4exp-hc test-qwen4exp-gdn test-qwen4exp-moe \
  test-qwen4exp-qsa test-qwen4exp-output test-qwen4exp-state
~~~

Resultado: todos passaram. Também passou:

~~~
make -j2 test-qwen4exp-loader
~~~

com resultado qwen4exp loader: ok.

### 7.3 Paridade Vulkan

~~~
DS4_VK_ALLOW_FULL_PARITY=1 ./tests/test_vulkan_parity
~~~

Resultado:

~~~
ds4: Vulkan parity: 1956 checks, 0 failures
~~~

A suíte ainda imprime diferenças informativas do teste sintético legado entre
batch e decode (maxdiff=0.00784633), mas elas não são falhas do critério e o
processo terminou com sucesso.

### 7.4 Ciclo de vida da sessão Vulkan real

~~~
DS4_QWEN_MODEL="/home/terminator/ai_models/Qwen3.8-Flash-Next/\
Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf" \
DS4_QWEN_VULKAN_EXECUTOR=1 \
DS4_QWEN_VULKAN_QSA=1 \
DS4_QWEN_VULKAN_QSA_SELECT=1 \
make test-qwen4exp-vulkan-session
~~~

Resultado, nos quatro pontos do ciclo:

~~~
pre-load max_abs=0
post-load max_abs=0
post-invalidate max_abs=0
post-rewind max_abs=0
~~~

### 7.5 Diagnóstico token-only

A rota diagnóstica foi reativada e executada com o mesmo modelo e prompt:

~~~
DS4_QWEN_VULKAN_EXECUTOR_TOKEN_ONLY=1 DS4_LOG_TIMING=1 \
./ds4 --vulkan -m "/home/terminator/ai_models/Qwen3.8-Flash-Next/\
Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf" \
-c 4096 --nothink --seed 42 -n 64 \
-p 'quantas capitais o brasil já teve? cite-as nominalmente'
~~~

Resultado: execução normal, sem erro, com trajetória textual compatível com a
rota batch. O modo não altera o default de execução.

## 8. Teste funcional no-thinking

Com execução Vulkan, greedy, seed 42 e limite amplo:

~~~
DS4_LOG_TIMING=1 ./ds4 --vulkan \
  -m "/home/terminator/ai_models/Qwen3.8-Flash-Next/\
Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf" \
  -c 4096 --nothink --temp 0 --seed 42 -n 384 \
  -p 'quantas capitais o brasil já teve? cite-as nominalmente'
~~~

A resposta completou os três períodos históricos:

~~~
1. Salvador (Bahia) — 1549–1763
2. Rio de Janeiro — 1763–1960
3. Brasília — 1960–presente
~~~

O runtime encerrou naturalmente com:

~~~
ds4: generation stop reason=eog token=248046 text="<|im_end|>" \
     generated=246 think=none
~~~

Artefato: /tmp/ds4-qwen-nothink-fixed-greedy.log
SHA-256: 84d4ed3a1d2fda5ff8b6451b3a74542dca36a3fbfc4f0f45ed856c1b08762936

Esse resultado é diferente do caso antigo: antes o mesmo tipo de resposta
terminava no meio da data e sem motivo visível; agora a resposta chega ao
fechamento correto e o stop é explicável.

## 9. Teste funcional thinking

Foi executado o mesmo prompt com thinking habilitado, greedy e limite de 512:

~~~
DS4_LOG_TIMING=1 ./ds4 --vulkan \
  -m "/home/terminator/ai_models/Qwen3.8-Flash-Next/\
Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf" \
  -c 4096 --think --temp 0 --seed 42 -n 512 \
  -p 'quantas capitais o brasil já teve? cite-as nominalmente'
~~~

O raciocínio permaneceu factual e progressivo: avaliou a questão histórica de
São Vicente/Vila Viçosa, distinguiu essa nuance da lista de capitais oficiais e
convergiu para Salvador, Rio de Janeiro e Brasília. Não reapareceram os padrões
imediatos “quantas quantas” ou “The final. The. Final”, e o guard de repetição
não disparou.

O encerramento do teste foi explicitamente:

~~~
ds4: generation stop reason=limit token=none generated=512 think=high
~~~

Isso é intencional e deve ser interpretado corretamente: o teste comprova que
o loop observado deixou de ocorrer durante 512 tokens, mas não afirma que o
modelo teria emitido <|im_end|> ou </think> dentro desse limite.

Artefato: /tmp/ds4-qwen-think-fixed.log
SHA-256: f256b5d86f4daabc2407d430fac72ddcc0086347528d0949d1aee60175ae99f8

## 10. Compatibilidade com DeepSeek

A proteção contra regressão foi mantida por isolamento de família:

- a interpretação de ssm_a, frente GDN e executor Vulkan descritos acima
  só são selecionados pelo caminho Qwen4Exp;
- o catálogo adicional de EOG é consultado somente quando o engine é Qwen;
- a rota de sessão obrigatória e o guard de repetição têm condição explícita
  ds4_engine_is_qwen4exp();
- não foram alterados os markers, template, stop tokens, sampler default ou
  layout de KV do DeepSeek;
- o seletor QSA legado continua disponível para os caminhos não-Qwen;
- a suíte Vulkan completa terminou sem falhas.

Assim, a correção não exige opt-in para o comportamento correto do Qwen e não
muda o comportamento padrão do DeepSeek. A validação funcional feita neste
ciclo concentrou-se no modelo Qwen reproduzido; uma conversa longa com um
modelo DeepSeek real continua sendo uma verificação recomendável antes de
publicar um binário de produção, embora não haja alteração global que aponte
para regressão.

## 11. Arquivos e pontos principais

- [ds4_qwen4exp.c](../../ds4_qwen4exp.c) — GDN CPU, recorrência e preparação
  Qwen;
- [ds4_qwen4exp.h](../../ds4_qwen4exp.h) — contratos públicos Qwen;
- [ds4.c](../../ds4.c) — sessão Qwen, executor Vulkan, EOG, traços e
  integração do modelo;
- [ds4_cli.c](../../ds4_cli.c) — rota de geração, stop logging e guard de
  thinking;
- [vk_gdn_coefficients.comp](../../vulkan/shaders/vk_gdn_coefficients.comp)
  — coeficientes GDN no dispositivo;
- [test_qwen4exp_gdn.c](../../tests/test_qwen4exp_gdn.c) — teste unitário da
  semântica corrigida;
- [test_vulkan_parity.c](../../tests/test_vulkan_parity.c) — paridade dos
  kernels e rotas Vulkan;
- [HANDOFF-2026-08-26-qwen4exp.md](../handoffs/HANDOFF-2026-08-26-qwen4exp.md)
  e [plan_qwen.md](../../plan_qwen.md) — histórico que orientou a
  investigação.

## 12. Conclusão e próximos cuidados

A implementação corrigiu a causa numérica que distorcia a recorrência GDN e
levava o Qwen a duas trajetórias ruins: EOG precoce no no-thinking e loop no
thinking. Os testes rápidos do usuário são consistentes com a evidência
reproduzida: o problema aparenta estar sanado.

O resultado deve ser considerado aceito para o cenário testado, com dois
cuidados documentados:

1. manter o golden de prompt real e uma continuação greedy longa no processo de
   release, em vez de validar apenas o primeiro argmax;
2. repetir um teste de thinking com orçamento suficiente para observar também
   o fechamento natural do raciocínio, além do teste de estabilidade de 512
   tokens já realizado.

Nenhuma mudança de Jinja foi necessária. O template ChatML já coincidia com o
GGUF e foi preservado; a correção foi feita no forward específico do Qwen e na
integração da geração, mantendo o caminho DeepSeek separado.
