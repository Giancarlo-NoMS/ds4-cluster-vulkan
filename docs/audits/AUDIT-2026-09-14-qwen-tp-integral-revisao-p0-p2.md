# Revisão da implementação TP Qwen P0–P2 e da proposta de integração T1–T4

> **Atualização, 15/09/2026:** este relatório audita o snapshot P0–P2
> anterior. Correções posteriores e a direção vigente estão na
> [referência de scaling EP](REFERENCE-2026-09-15-qwen-scaling-ep-25gbe.md).
> A meta do usuário passou a **1,2×–1,5× em prefill e geração**; EP é a
> linha principal, TP-expert congelado. Não tratar todos os defeitos
> históricos abaixo como ainda presentes sem conferir o snapshot atual.

Data: 14/09/2026. Autoridade de escopo: pedido do usuário para documentar os problemas encontrados no trabalho posterior à [auditoria TP integral](AUDIT-2026-09-14-qwen-tp-integral-25gbe.md). Hardware: primário 8700G/96 GB, secundário 8700G/48 GB; upgrade futuro não assumido. Flake de RAM resolvido por VDD, fora dos bloqueadores desta revisão.

**Requisito atualizado pelo usuário: o resultado final precisa atingir pelo menos 1,5× o single-node.** A proposta anterior de +10% foi substituída no documento original. Em geração, o controle atual de 15,11 t/s implica provisoriamente ≥22,665 t/s, aproximadamente 22,67, ou ≤44,121 ms/token. A referência definitiva precisa ser contemporânea e medida no mesmo workload. Nenhuma execução apresentada até aqui demonstra esse resultado.

## 1. Veredito e alcance

Os packs compactos, os helpers de partição, a negociação dos modos e as ilhas são trabalho aproveitável. **Não aprovar a fiação T1 exatamente como proposta:** ela introduziria mudança de quantização, retomaria o router no host e usaria um consumidor selected mult token como candidato de prefill, confundindo essas mudanças com a escolha TP versus EP. Também falta fechar a substituição dos pesos na arena e seu acesso Vulkan.

Há defeitos confirmados no código já entregue, independentemente daquela proposta: falso PASS no teste IQ4, leitura fora dos limites no parser, validação incompleta de manifestos e publicação parcial dos packs. Há ainda lacunas de identidade e observabilidade. Todos estão discriminados abaixo, sem atribuir ao caminho de produção problemas que só existem no scaffold ou numa proposta ainda não implementada.

Esta revisão fez leitura de fontes/handoffs/logs, compilação e execução de **testes CPU pequenos**. Não executou Vulkan, modelo real, memtest ou rede; não abriu os packs reais, não sincronizou binários, não modificou fontes de produção nem interagiu com o worker. Os reproducers usam arquivos sintéticos de poucos KiB e stubs que impedem execução GPU. A auditoria original foi atualizada com a meta de 1,5×; o plano principal recebeu a seção 143.48 com o novo requisito e o encaminhamento desta revisão.

## 2. Snapshot e estado real das entregas

| Artefato | SHA-256 auditado |
|---|---|
| `ds4` | `0e097ca1c1cc3c8e2a16e257f1315691ad5247e3508178e6aa83c98c8c89a273` |
| `ds4.c` | `cb03b5b60268ff8286f8f5c6cc1779c7a034ed1c704f85a294317f73396f902d` |
| `ds4_tp.c` | `ff23dbd195ea09b144e441c32cb28e042ce4813075a0f766f1bc5011cc24b027` |
| `ds4_qwen_pack.c` | `067b8c5fd72baf41f203a381c7ee0c214333609b6fcaf85e72f4f8f877d2e563` |
| `tools/qwen_tp_pack.c` | `20f196c5eb89117a62d2eed28c3634768f15b2e05e764acee2623b8edca0aae7` |
| `tests/test_iq4_kslice.c` | `4381aef2232007ec2f9684d98d3d27f76c1dbb3ac21d482af40bd18676537032` |

HEAD continua `c50e4d4…`, com muitas alterações anteriores; não usar o diff contra HEAD para atribuir automaticamente cada problema à última sessão. Em especial, a cadeia de features Vulkan descrita em R11 já aparece nesse HEAD.

| Etapa | O que existe | O que ainda falta |
|---|---|---|
| P0 | um controle single-node e um EP no build atual | cinco pares intercalados, perfil completo, distribuição de latências |
| P1 | parsing unificado, bits de hello, limites locais, contador de fragmentos, descriptor de log, hatch QSA | fragmentação efetiva, negociação de capacidades/framing por conexão, testes de transição, latência real das coletivas, QSA qualificado |
| P2 packs | 144 entradas, ~22,16 GiB/rank, verificações históricas por checksum e janelas | identidade completa/tipos, validação semântica de consumo, publicação robusta, integração GPU e admissão |
| P2.5 IQ4 | operador IQ4_NL×F32 selected em várias geometrias | operador Q8_0 equivalente ao baseline, consumidor grouped eficiente, cadeia MoE completa e entradas locais reais |
| Expert TP no engine | hello aceita modo simétrico; bind rejeita por desenho | integração de execução; não há desempenho TP-expert E2E demonstrado |
| GDN/QSA por heads | helpers puros de partição | projeções, estado/cache owned e execução |

Controles v19 registrados: single **52,42/15,11 t/s**, stdout `02139cf8…`; EP **47,91/14,93 t/s**, stdout `956b2bb2…`. O par está em aproximadamente 0,914× no prefill e 0,988× no decode contra essa amostra single. É controle inicial, não série estatística. Os hashes distintos não são o flake antigo; correspondem às trajetórias documentadas dos dois regimes.

## 3. Defeitos confirmados no material entregue

### R01 — Alta: o teste IQ4 pode declarar PASS sem conseguir inicializar a GPU ou registrar o modelo

**Código:** `tests/test_iq4_kslice.c:213–217` e `:394–401`.

`run_geometry()` imprime `init fail` ou `map fail` e retorna −1 sem incrementar `g_failures`. O processo filho descarta o retorno com `(void)run_geometry(...)` e termina com base apenas em `g_failures`. A afirmação “exit 0 somente quando todos os checks passam” é falsa nessas saídas.

**Reprodução CPU confirmada:** link do teste original com stubs que retornam falha em `ds4_gpu_init` ou em `ds4_gpu_set_model_map`; os demais entry points abortariam se chamados. Em ambos os casos: **12 mensagens de falha, `RESULT=PASS`, exit 0**. Não houve GPU envolvida.

Evidências: [init_failure.log](artifacts/qwen-tp-review-20260914/init_failure.log), [map_failure.log](artifacts/qwen-tp-review-20260914/map_failure.log), [stubs](artifacts/qwen-tp-review-20260914/gpu_failure_stubs.c).

**Correção:** propagar retorno de `run_geometry`, registrar qualquer falha de setup no resultado e distinguir “teste não executado” de sucesso. Corrigir também o loop `waitpid`, que repete indiscriminadamente em qualquer erro; só repetir em EINTR. Adicionar os dois casos negativos ao gate do harness.

**Limite da conclusão:** isto não prova que os 12 casos históricos falharam. Prova que apenas ler `RESULT=PASS`/exit 0 não basta; conferir os logs por geometria e requalificar o teste corrigido.

### R02 — Alta: linha vazia no manifesto causa leitura antes do buffer

**Código:** `ds4_qwen_pack.c:273–276`, `strip_nl`, chamado em `:328`.

`n` guarda o comprimento inicial e nunca diminui. Para uma linha contendo somente newline, a primeira iteração produz string vazia; a segunda tenta ler `s[strlen(s)-1]`, portanto `s[-1]`. O parser afirma aceitar linhas vazias, pois em seguida testa `!line[0]`.

**Reprodução com AddressSanitizer:** acrescentar uma linha vazia antes de um manifesto sintético válido. Resultado: `READ of size 1`, `stack-buffer-overflow`, em `ds4_qwen_pack.c:275`, exit 1. O acesso é um underflow do array local `line`.

Evidência completa: [blank-line-asan.log](artifacts/qwen-tp-review-20260914/blank-line-asan.log), [fixture](artifacts/qwen-tp-review-20260914/blank_line.manifest).

**Correção:** comprimento mutável, `while (n && ...) s[--n]=0`; cobrir LF vazio, CRLF vazio e várias linhas vazias com sanitizer. O writer atual não insere linhas vazias entre entradas, portanto o defeito não implica corrupção dos packs reais já gerados.

### R03 — Média: o parser chamado “strict” aceita sintaxe truncada, overflow e chaves ambíguas

**Código:** `ds4_qwen_pack.c:331–337`, `:414–425`, `:468–480`.

Reproduções com `parse=1` e `validate=1`:

| Mutação de manifesto sintético | Resultado |
|---|---|
| `layer_begin=4294967296` | convertido silenciosamente para `layer_begin=0` |
| `[entry0garbage`, sem `]` | aceito como seção 0 pelo retorno parcial de `sscanf` |
| duas chaves `row_begin`, 0 e 320 | a última prevalece sem erro |
| ausência de `row_begin` | aceita como zero por inicialização da struct |

O mesmo cast sem limite ocorre em outros campos u32 de layer/expert. Não há máscara de presença dos campos por entrada nem rejeição de chaves duplicadas. A ausência de um campo cujo zero é válido é indistinguível de um zero explícito.

**Correção:** validar o intervalo antes do cast; consumir a seção inteira; controlar campos obrigatórios e duplicados; rejeitar seções extras/repetidas, erro de leitura e linhas truncadas. Versionar qualquer relaxamento de campos opcionais.

Evidências: [pack-probe.log](artifacts/qwen-tp-review-20260914/pack-probe.log) e os quatro fixtures `overflow_layer`, `bad_section`, `duplicate_key`, `missing_row_begin` na mesma pasta.

### R04 — Alta para integração: validação estrutural não garante ownership nem lookup unívoco

**Código:** `ds4_qwen_pack.c:145–217`, `:687–694`; contrato em `ds4_qwen_pack.h`.

**Reproduzido:** um manifesto de rank 0 com gate `row_begin=320`, isto é, a metade de rank 1, passa. Duas entradas com mesmo `(kind, layer)` em offsets distintos também passam. `loader_find` retorna a primeira sem reconhecer ambiguidade. O teste usa apenas duas entradas pequenas, sem acessar modelo real.

O header admite que ownership é afirmado pelo packer e o loader confia nisso. Isso é uma limitação documentada do scaffold, mas **não satisfaz o contrato necessário para remover o abort do bind**. Comparar apenas `m.rank` com rank solicitado não valida os intervalos contidos em `m`.

**Correção:** manter o validador estrutural genérico se necessário e acrescentar validação de aplicação: uma entrada gate/up/down por camada esperada, cobertura completa de experts globais, geometrias reais, metade correspondente ao rank, ausência de duplicatas e coerência dos três tensores. Falhar antes de alocar/registrar os pesos para inferência.

Não foi demonstrado que os packs reais tenham esses erros. O problema é que o consumidor atual os aceitaria.

### R05 — Alta: publicação de data e manifesto não é uma transação atômica

**Código:** `ds4_qwen_pack.c:547–569`.

O commit faz `rename(tmp_data, final_data)` e depois `rename(man_tmp, manifest_path)`. Se o segundo falhar, o primeiro já substituiu os dados. O cleanup só remove temporários e não restaura o destino anterior. Duas renames separadas não publicam um par atomicamente.

**Reprodução:** criar um pack sintético válido, preparar dados novos e forçar a segunda rename a falhar usando um destino de manifesto que é diretório. O commit retorna 0, mas o primeiro byte do destino final mudou de `0x11` para `0x22`. O manifesto válido anterior não corresponde mais ao data. `loader_open(...verify_fnv=false)` aceita a combinação; `verify_fnv=true` rejeita. A injeção usa um destino de manifesto inválido propositalmente, para isolar falha da segunda etapa, não simula hardware instável.

**Correção:** arquivos de geração imutáveis e publicação de um único índice/manifesto que os referencia, por rename final; ou diretório de geração publicado de forma única. Não substituir o pack ativo enquanto o manifesto antigo permanece válido. Se prometer recuperação após crash, ordenar também fsync de arquivos/diretório. Cobrir interrupções e falhas em cada passo. A verificação full pode continuar fora do hot path depois de haver vínculo estável com a geração validada.

Evidência: [pack_probe.c](artifacts/qwen-tp-review-20260914/pack_probe.c), [pack-probe.log](artifacts/qwen-tp-review-20260914/pack-probe.log).

### R06 — Alta para runtime: identidade da origem é parcial e o formato não registra o tipo dos pesos

**Código:** `tools/qwen_tp_pack.c:466–487`, `ds4_qwen_pack.h:52–91`, `ds4_qwen_pack.c:630–649`.

`origin_fnv` é calculado com tamanhos, contagens de tensores e **primeiros 64 KiB de cada parte**. Modificar um peso fora desses prefixos sem alterar o tamanho mantém essa identidade. O checksum por blob verifica o pack contra seu manifesto, não contra o GGUF aberto no engine. A API do loader recebe rank/world e não uma identidade esperada do modelo. Com `verify_fnv=false`, nem o conteúdo dos blobs é rechecado.

Também não há campo de tipo GGUF/quantização por entrada. O packer lê e valida tipos durante geração, mas não os persiste no descriptor; uma integração que escolhe shader apenas pelo `kind`/stride perde esse contrato.

**Correção:** identidade completa das partes ou identidade validada de conteúdo dos tensores, reutilizando hashes já disponíveis; incluir tipos, dimensões e versão do layout. Comparar com o modelo ativo e negociar a família de packs dos dois ranks antes da inferência. FNV não precisa ser tratado como mecanismo de segurança; o objetivo é impedir misturas acidentais de modelos/gerações. Não é necessário reler 22 GiB por token ou por request para isso.

### R07 — Média: o manifesto “effective_*” não registra a configuração efetivamente executada

**Código:** `run_with_monitor.sh:89–97`, na campanha v4. **Evidência existente:** `v19-base-story2k-r1-manifest.txt`.

O wrapper imprime os `DS4_*` do próprio ambiente, mas o harness recebe overrides via string `TPENV`. No v19, `tpenv` pede fast rows=64/ring=4, enquanto `effective_fast_rows=16 effective_fast_ring=8` é gravado. O handoff P0 reconhece o problema, mas o campo continua com nome enganoso. Configurações podem ainda ser desativadas pelo guard depois do startup.

Há ainda custo de gerar SHA-256 das três partes do modelo em ambos os nós antes de cada run; isso percorre dezenas de GiB e altera page cache/estado de I/O. Não é pico de RAM por leitura integral em Python, mas precisa ser separado do aquecimento e do intervalo medido.

**Correção:** distinguir configuração solicitada do wrapper, overrides e configuração resolvida pelo engine. Manifesto efetivo deve vir do engine após parsing/hello/admissão. Resolver hashes de artefatos estáveis uma vez por campanha/identidade, mantendo uma política explícita de warmup e medição.

### R08 — Média: descriptor de coletivas tem identidade zerada e fragmentos apenas hipotéticos

**Código:** `ds4.c:64523–64546`, `ds4_tp.c:946–975`.

`qwen_vulkan_tp_dense_desc` zera a struct e não preenche session, epoch, op ou seq. O formatador os imprime como zero. `frag_count` é um cálculo de intenção, mas `bytes_frag=bytes_logical`; não há fragmentação de verdade nessa função.

Além disso, `ds4_tp_qwen_fragments_for_rows` usa apenas o limite de rows pedido. Com rows=128 e fast rows=128, retorna um fragmento mesmo que `[128][2560]` F32 exceda 1 MiB. O guard separado impede esse split denso, mas o helper não pode virar planner de transporte sem incorporar capacidade em bytes/header/ring.

**Correção:** preencher identidade com o estado real da operação, ou rotular o log como preview sem identidade. Contar somente fragmentos efetivamente emitidos na telemetria operacional. Integrar o teto efetivo em bytes ao planner antes de habilitar P1.3.

### R09 — Alta para próxima campanha: P1 continua parcial e as capacidades não são negociadas pelo novo helper

**Código:** `ds4_tp.c:916`, `:2918` em diante; `ds4.c:64460`.

`ds4_tp_qwen_fast_limits` consulta env local e fornece teto de 1 MiB por compilação. Não recebe conexão/peer. O comentário do guard chama esse teto de “negotiated”, mas o helper não demonstra negociação de rows/ring/max message do par. O envio fast/legacy continua escolhido por tamanho do gate; os descriptors são apenas log.

O progresso real é remover parsers duplicados e a estimativa de header de 64 bytes. **Contar fragmentos não implementa fragmentação nem fecha o risco de misturar framing com receives pré-postados.** O hello de shared/mode é avanço, mas não comunica que cada rank conseguiu abrir um pack ou que todos os guards produziram a mesma configuração efetiva.

**Correção:** terminar o contrato por conexão, readiness de ambos os ranks e transições antes de explorar M maior ou ciclos prefill/decode/novo prefill. Até lá, executar somente configurações uniformes previamente verificadas e registrar a limitação; não rotular P1 como concluída.

### R10 — Média/alta: mudança global de subgroup não está isolada ao Qwen nem tem causa histórica provada

**Código:** `vulkan/vk_setup.c:553–589`, `:622–627`; handoff P2.5 §2.

A nova exigência de `VK_EXT_subgroup_size_control` e habilitação da feature ocorre na criação do device Vulkan compartilhada. Não é um branch de Qwen. Um grep de nomes de DeepSeek não cobre essa mudança, assim como não prova compatibilidade de todos os demais consumidores.

O comentário conclui que a extensão ausente fazia todas as requests serem ignoradas. Essa atribuição não está demonstrada: o backend pede Vulkan 1.3; subgroup size control foi promovido ao core nessa versão. A cadeia consultada por `vkGetPhysicalDeviceFeatures2` já continha as features correspondentes. Ausência do nome de extensão, sozinha, não prova feature desligada nem explica cobertura de lanes. Fontes: [Khronos — Subgroups](https://docs.vulkan.org/guide/latest/subgroups.html) e [features de subgroup](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceSubgroupSizeControlFeatures.html).

**Correção:** separar observação de ISA/resultado incorreto da hipótese causal; conferir caminho core/extension, features habilitadas, criação do pipeline e execução. Tratar a exigência nova como mudança comum de backend, com regressões apropriadas. Um controle Qwen single+EP não prova a frota inteira bit-idêntica.

### R11 — Alta, preexistente: cadeia de features do device contém estruturas mutuamente proibidas

**Código atual:** `vulkan/vk_setup.c:438–449`, `:638`.

A mesma cadeia usada em `vkCreateDevice` inclui `VkPhysicalDeviceVulkan13Features` e `VkPhysicalDeviceSubgroupSizeControlFeatures`. A regra **VUID-VkDeviceCreateInfo-pNext-06532** proíbe essa combinação; usar os campos core ou a estrutura individual correspondente, sem duplicação. Fonte normativa: [VkDeviceCreateInfo](https://docs.vulkan.org/refpages/latest/refpages/source/VkDeviceCreateInfo.html).

**Atribuição:** a combinação já está no `HEAD:vulkan/vk_setup.c`; não foi introduzida pela última sessão. É registrada porque a sessão modificou justamente essa inicialização e fez afirmações sobre suas garantias. A revisão estática identifica a violação; não houve novo run com validation layers nem comprovação de que ela causou o problema Wave64 observado.

**Correção:** sanear a cadeia de features, verificar outras duplicações core/ext existentes e validar criação do device antes de diagnosticar driver/ACO. Não usar o flake de RAM, já resolvido, como explicação.

### R12 — Média: o operador chamado Wave32 passa por getter que solicita Wave64

**Código:** `ds4_vulkan.c:4720–4723` chama `ds4_vk_pipeline_get_native_subgroup`; `vulkan/vk_pipeline.c:260–299` configura `requiredSubgroupSize=DS4_VK_WAVE64`. O shader novo declara `local_size_x=32` e seu header descreve Wave32.

O handoff reconhece que o kernel redesenhado pode funcionar com subgroup ≥32. Portanto, **não se afirma erro aritmético automático**: uma workgroup de 32 invocações pode usar um subgroup parcialmente ativo maior. O erro é a inconsistência do contrato de pipeline/diagnóstico e a falsa impressão de que a request enviada é 32. O teste de capacidade comum usado nesse getter também garante disponibilidade de 32, não necessariamente de 64.

**Correção:** usar um getter que solicite 32 para o operador 32 ou declarar explicitamente a escolha/limites de 64, com capability check correto. Registrar tamanho solicitado e observado por pipeline. Não tirar conclusões de “required-32 garantido” a partir desse caminho.

## 4. Lacunas e desvios da proposta T1–T4, ainda não defeitos de produção

### P01 — Alta: remover Q8_0 do mid muda o operador que a auditoria mandou preservar

O kslice F32 entregue é válido como veículo de ilha: seus testes com CPU double verificam `dot(W,x_F32)`. Isso **não verifica** a equivalência com `dot(W,Q8_0(x))` do baseline. A proposta de consumir mid local F32 sem quantização remove uma operação e muda valores, além de mudar a árvore de soma.

A §7.2 original exige blocos Q8_0 de 32 no mid. K local=320 é múltiplo de 32; não há impedimento de alinhamento à quantização. O problema de stride é outro: o pack usa 192 bytes por linha, e o wrapper IQ4×Q8_0 existente em `ds4_vulkan.c:4730` presume linhas compactas de `blocks×18` bytes e stride de expert divisível por 18.

**Ação:** acrescentar suporte explícito a row stride em bytes ao consumidor Q8_0 escolhido, preservando a família de produção, ou reprojetar o pack de forma medida. Não passar 192 como se fossem 180. Não congelar “só ds4.c” se isso impedir o operador correto. Quantizar e reconstruir para alimentar F32 pode ser um controle aritmético transitório, mas ainda não substitui comparação de desempenho com o kernel Q8_0 de produção.

### P02 — Alta: router host penalizaria apenas o candidato TP

O EP default usa router/seletor device; a ponte host existe para diagnóstico com digest exato (`ds4.c:57607`). Usá-la no novo TP traz readback/sincronização por camada que o EP de comparação não paga.

**Ação:** permitir host route somente como etapa funcional claramente rotulada. Antes da decisão EP/TP, ambos precisam usar o router device, ou o experimento deve isolar explicitamente o custo introduzido. Não concluir “TP não vale a pena” com esse caminho de diagnóstico.

### P03 — Alta para medir prefill: batched selected não é grouped com reutilização

O shader IQ4 novo despacha por `(output row, token, slot)` e não percorre uma rowlist por expert reutilizando pesos entre tokens. A expansão da ilha para M>1 prova indexação/aritmética mult token, não reuso de tiles. O plano também propõe gate/up selected para M>1.

As geometrias atuais usam no máximo dois slots e quatro experts; os casos M>1 não cobrem M=64/128 nem dez slots/512 IDs. Há um caso K=320, porém out=256/M=1; não é a cadeia real rank 1 com mid compacto de 320 e down=2560 seguida de soma FFN.

**Ação:** separar marcos “selected M=1 correto”, “batched correto” e “grouped eficiente”. Validar toda a cadeia router→gate/up→SwiGLU→Q8_0→down→peso/soma local→soma ranks, com entrada local e casos globais de IDs. Comparar kernels/thresholds de produção em M=64/128 antes de decidir prefill.

### P04 — Alta para 48 GB: mmap CPU não basta e o carregamento antigo ocorre antes do bind

`loader_open` faz apenas mmap/MADV_WILLNEED. A struct é opaca e a API pública ainda não oferece getter do mapa/tamanho para o consumer. `ds4_vk_addr_of` em `vulkan/vk_mem.c:974` só resolve ponteiros registrados/traduzidos; passar um endereço mmap novo não registra pesos automaticamente.

Mais importante: `ds4.c:76233` já escolhe spans EP e constrói a arena durante engine open, **antes** da integração proposta em `ds4_engine_tp_bind`. Acrescentar o loader só no bind não remove a arena de experts já criada. A arena EP histórica de 25,16 GiB mais pack residente de 22,16 GiB chega a 47,32 GiB antes de scratch/estado/SO; o worker histórico tinha ~44,53 GiB disponíveis.

`MADV_WILLNEED` incide no mapa inteiro; o comentário “windowed to keep RSS bounded” não corresponde a uma janela no código. A chamada é advisory, não garantia de carregamento completo ou pico de memória limitado. O número 1 ms mede abertura do mapa virtual, não importação/cópia/residência GPU.

**Ação:** decidir expert mode antes de planejar/registrar a arena, manter só tensores replicados necessários do GGUF e registrar o pack por blobs/strides válidos. Garantir que nenhum blob acessado como base+stride cruze indevidamente chunks físicos não contíguos. Contabilizar picos e caches, definir lifetime até conclusão GPU e expor API pública adequada. A validação T2 não deve importar simultaneamente ambos os packs completos sem necessidade; usar janelas/blocos representativos ou execuções sequenciais.

### P05 — Alta: abort local, origem e caminho precisam de integração simétrica real

Hello `EXPERT_TP` igual significa que os dois pediram TP. Não significa que ambos abriram o pack correto, que o endereço GPU é válido, ou que a admissão passou. O default absoluto `/home/terminator/...` também não corresponde ao diretório histórico `/home/giancarlo/...` do worker.

**Ação:** paths explicitamente por nó ou derivados do modelo local; validar origem/layout, conferir todos os blobs e a capacidade; trocar readiness antes do primeiro MoE. Falha unilateral deve encerrar a sessão nos dois lados dentro de prazo, sem fallback silencioso nem wait infinito. Não presumir que `return false` no bind implementa isso.

### P06 — Média: proteção de escopo e critério de desempenho estavam formulados de forma insuficiente

O grep de linhas alteradas com alguns nomes de DeepSeek não cobre Makefile, APIs GPU ou `vk_setup.c`. É uma verificação auxiliar, não prova de bit-identidade nem de ausência de regressão. Revisar o diff pertinente e executar os checks dos caminhos comuns afetados no momento de validação.

O threshold de +10% foi inicialmente proposto para promoção final; exigir isso apenas de expert TP contra EP confundia etapa incremental com resultado completo. Agora o usuário elevou a meta final para **1,5× single-node**. P2 pode entregar ganho menor útil; só o sistema final qualificado pode encerrar a meta. Se P2 perder com operadores equivalentes, manter EP e prosseguir com o denso conforme a auditoria.

## 5. Orçamento revisado para 1,5×

Tomando 15,11 t/s como escala, `T1=66,18 ms/token` e `T_alvo=T1/1,5=44,12 ms/token`. A razão deve ser calculada com amostras/medianas e não por arredondamentos exibidos. O modelo abaixo supõe divisão perfeita da fração f do compute; é um teto otimista, não uma previsão:

`T2 = T1 × (1 − f/2) + overhead_exposto`.

| Fração f divisível | Compute ideal após split | Orçamento restante para overhead, dentro de 1,5× |
|---:|---:|---:|
| 70% | 43,02 ms/token | 1,10 ms/token |
| 80% | 39,71 ms/token | 4,41 ms/token |
| 90% | 36,40 ms/token | 7,72 ms/token |

Sem overhead, já é necessário f≥2/3. Com 96 reduções e f=80%, o orçamento médio seria ~46 µs de overhead total exposto por redução se todo ele fosse atribuído a elas, antes de reservar head/controle. O fio ideal para 96×10240 bytes acrescenta ~0,315 ms/token; transporte útil, serviço e GPU podem custar muito mais. Com f=70%, sobra pouco mais de 11 µs por redução nessa conta otimista.

Consequências: dividir somente experts ou somente as saídas GDN/QSA dificilmente constitui um plano demonstrado para 1,5×. Precisamos medir quanto tempo permanece em HC/PLE/router/normalizações e quanto das projeções/estados é de fato eliminado. P0 perfil completo e P1 custo exposto deixam de ser acessórios. Se o orçamento não fechar, revisar divisão/fusões/overlap antes de acrescentar gates.

A meta acima está operacionalizada para **decode**, principal métrica de geração discutida. Reportar prefill e TTFT separadamente; o requisito anterior de não regressão de prefill não significa ganho de 1,5× nele. Para referência, 1,5× dos 52,42 t/s de prefill seria 78,63 t/s. Não chamar uma variante de “1,5× geral” se só uma fase atingir a razão. Não depender do upgrade do secundário para declarar viabilidade do plano atual.

## 6. Ordem de correção recomendada

1. **Confiabilidade dos gates:** R01 e R02; depois R03/R04, com casos negativos. Requalificar as ilhas afetadas; não descartar automaticamente resultados históricos válidos.
2. **Contrato dos packs antes do bind:** R05/R06, origem/tipos/layout, publicação de geração e falha simétrica. Tornar inequívoca a correspondência entre modelo e pack.
3. **Plano de memória/acesso GPU:** P04/P05; selecionar spans antes da arena, expor APIs mínimas, suportar stride real de 192 bytes e verificar que o worker cabe também no pico.
4. **Operador e executor comparáveis:** P01/P02/P03; Q8_0 no mid, router device, selected e grouped diferenciados. F32 fica como instrumento de ilha separado.
5. **Base Vulkan/observabilidade:** R07–R12; logs efetivos, identidade real, validação da cadeia de features, requests de subgroup coerentes e regressão de backend comum. Não fazer diagnóstico causal de ACO a partir de um setup inválido.
6. **P0/P1 antes da decisão de desempenho:** cinco A/B intercalados, perfil completo, transporte uniforme realmente validado; fragmentação real antes de chunks que precisem dela.
7. **Evoluir GDN/QSA e qualificar a meta final:** só depois medir expert TP versus EP em condições equivalentes; manter a melhor variante e prosseguir ao denso por heads. Critério final ≥1,5× single-node, com qualidade, memória, prefill e p95 reportados.

As correções podem exigir `ds4_qwen_pack.c/.h`, `ds4_vulkan.c`, shaders ou `vk_setup.c`; limitar a integração artificialmente a `ds4.c` não deve impedir o contrato correto. Toda alteração comum precisa de revisão/regressão correspondente, preservando a exigência de não prejudicar DeepSeek.

## 7. Evidência reproduzível e limitações

Diretório: [artifacts/qwen-tp-review-20260914](artifacts/qwen-tp-review-20260914/).

Executar, a partir do repositório:

```sh
python3 docs/audits/artifacts/qwen-tp-review-20260914/reproduce.py
```

O script compila fontes atuais para um diretório novo em `/tmp`; não carrega Vulkan nem packs reais. Reproduz parser/validador/publicação e falso PASS do teste original com stubs. A execução desta revisão e a repetição pelo script produziram os mesmos resultados. Os logs preservados no diretório de artefatos correspondem ao snapshot da §2; se os fontes forem corrigidos, o script poderá mostrar resultados diferentes, como esperado.

Resumo de evidência:

| Probe | Resultado observado |
|---|---|
| teste IQ4 com init GPU simulado como falho | 12× `init fail`, `RESULT=PASS`, exit 0 |
| teste IQ4 com map simulado como falho | 12× `map fail`, `RESULT=PASS`, exit 0 |
| parser com linha vazia, ASan | leitura fora do array, exit 1 |
| rank 0 com metade alta de gate | validador aceita |
| duplicata `(kind,layer)` em offsets distintos | validador aceita |
| layer u32 fora do intervalo | parser trunca para zero e validador aceita |
| seção malformada/chave repetida/campo omitido | parser e validador aceitam |
| falha da segunda rename | commit falha, mas destino data já mudou |
| manifesto anterior/data novo | loader sem checksum aceita; com checksum rejeita |
| testes CPU existentes de manifesto e loader | ambos PASS, exit 0 |

Os dois testes existentes foram recompilados separadamente em `/tmp`, executados e registrados em [existing-cpu-tests.log](artifacts/qwen-tp-review-20260914/existing-cpu-tests.log). Eles passarem junto com os casos negativos acima demonstra lacuna de cobertura, não incoerência do experimento.

Não foi reexecutado o teste GPU verdadeiro nem feita perícia completa dos 44 GiB de packs. Os checks históricos de bytes amostrados/geração não foram invalidados. A investigação não pretende certificar todos os arquivos do worktree: documenta todos os achados identificados no escopo P0–P2/proposta T1–T4, com distinção entre reprodução, inspeção estática e trabalho pendente.

Fontes locais adicionais: [checkpoint](../handoffs/SESSION_STATE-2026-09-14-qwen-tp-integral.md), [P0/P1](../handoffs/HANDOFF-2026-09-14-qwen-tp-integral-p0p1.md), [P2 packs reais](../handoffs/HANDOFF-2026-09-14-qwen-tp-integral-p2pack-real.md), [P2.5](../handoffs/HANDOFF-2026-09-14-qwen-tp-integral-p2dot5.md), [P2.5 M>1](../handoffs/HANDOFF-2026-09-14-qwen-tp-integral-p2dot5-grouped.md), [P0 referência](../handoffs/HANDOFF-2026-09-14-qwen-tp-integral-p0ref.md), [plano §§143.39–143.47](../../plan_qwen.md). As fontes externas são normativas Khronos, citadas junto aos achados Vulkan; nenhum resultado de desempenho externo foi extrapolado para os nós.
