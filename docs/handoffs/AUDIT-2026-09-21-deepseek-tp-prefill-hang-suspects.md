# Auditoria — suspeitos do hang DeepSeek TP-EP no prefill

Data: 2026-09-21. Auditoria estática da árvore local e dos artefatos da campanha Q8_K. **Nenhuma alteração de código, compilação ou execução GPU foi feita. A causa raiz continua não demonstrada.**

O caminho de publicação dos buffers do gate e as fronteiras de submissão merecem investigação primeiro. Há também dois defeitos concretos no gerenciamento de command buffers/erros, mas sua existência não prova que tenham iniciado este incidente. A releitura dos artefatos exige corrigir duas premissas: o coredump preservado não contém `WAIT_REG_MEM` nos IBs, e a impressão de fault em endereço zero, com status zero, não comprova por si só um acesso nulo.

| ID | Suspeito | Evidência estática | Compatibilidade com este incidente |
|---|---|---|---|
| S1 | Publicação GPU→CPU→GPU do gate sem barreiras explícitas de domínio host | Lacuna identificável no caminho, inclusive RDMA com staging por CPU | Média; é comum a TCP/RDMA, mas dados stale isolados não explicam diretamente um CP preso |
| S2 | Estado/sincronização do driver condicionado pelo dispatch completo e pela segmentação dos command buffers | Diferenças concretas entre caminhos; defeito do driver ainda hipotético | Média; combina com row-split/chunk menor passarem e worker falhar |
| S3 | Liberação de command buffers usando valor submetido como valor concluído | Defeito verificável para waits de valores antigos | Baixa neste trace: o wait de arrival do serviço não executa a liberação |
| S4 | Erro de submit mantém mutex travado; liberação do gate ignora falha do sinal | Defeito verificável no tratamento de erro | Alta para travamento secundário/cleanup; não explica o gatilho original |

**Base auditada e limites da evidência**

Referência principal: [handoff de qualificação](HANDOFF-2026-09-21-deepseek-tp-q8k-qualification.md), especialmente §§6 e 8, e [artefatos](artifacts/deepseek-tp-q8k-20260921/SUMMARY.md). O HEAD local é `c50e4d40e1b5896e818b8ad5d68d5265b0e24a6b`, com numerosas mudanças preexistentes; a auditoria vale para os arquivos do working tree, não apenas para esse commit.

| Arquivo | SHA-256, primeiros 16 caracteres |
|---|---|
| `ds4.c` | `7084bac9d767c8f0` |
| `ds4_vulkan.c` | `fd0d94875db840e2` |
| `ds4_tp.c` | `856fb7d03cb99b93` |
| `vulkan/vk_setup.c` | `de88e1aec0055bf6` |
| `vulkan/vk_pipeline.c` | `be55982290b75e6c` |
| `vulkan/shaders/vk_attn_prefill.comp` | `d836a31ef8795a632` |
| `vulkan/shaders/spv/vk_attn_prefill.spv` | `50b951cd37271afa` |
| `artifacts/deepseek-tp-q8k-20260921/worker-coredump.bin` | `1d8b40d1d9146b77` |

Os hashes de `ds4.c` e `ds4_vulkan.c` coincidem com o handoff. O arquivo chamado `.bin` é texto ASCII. Seu conteúdo é idêntico ao `/tmp/worker-coredump.bin`.

O `SUMMARY.md` menciona `tp-tp65-q8k-f8192dtrace16-worker.log`, mas esse arquivo **não está no diretório de artefatos** inspecionado. Foram encontrados os traces complementares `/tmp/tp-tp65-q8k-f8192trace-{worker,leader}.log` e o dispatch trace do líder `/tmp/tp-tp65-q8k-f8192dtrace16-leader.log`. Referências a `/tmp` são evidência adicional, sujeita a desaparecer; os trechos decisivos estão transcritos abaixo. Não foi possível reconferir o push completo do worker pelo arquivo mencionado no summary. A equivalência de argumentos com single-node é aceita como resultado da investigação anterior, sem convertê-la em prova de equivalência de memória, estado do driver ou execução.

**O que os traces realmente localizam**

No [trace do worker](/tmp/tp-tp65-q8k-f8192trace-worker.log:1400), o trecho final relevante é:

```text
gate kick dbg ... signal=956 wait=0
submit dbg ... gate_wait=958 signal=959 current=956
tp gate trace ... rank=1 layer=2 gate=1 rows=4096 seq=89 big=67108864 arrival_wait=2546.3ms
trace big/batch exchange bytes=67108864 direct=0 ...
big gate l=2 seq=89 rdma round=1 sync=1 ok=1 ...
tp gate trace ... rank=1 layer=2 seq=89 exchange=2256.4ms ok=1 failed_flag=0 signal_tl=958
radv/amdgpu: The CS has been cancelled because the context is lost. This context is innocent.
[VK WARN] vkQueueSubmit() failed (VK_ERROR_DEVICE_LOST)
```

Não há `il=2 end_done` depois desse trecho. O [líder](/tmp/tp-tp65-q8k-f8192trace-leader.log:1398) conclui layer 2, alcança `layer=3 gate=1 seq=90` e só então falha esperando o parceiro. Isso sustenta a localização na fronteira de submit/combine do layer 2, não uma falha primária no protocolo do layer 3.

Há uma distinção importante: `submit dbg` é impresso **antes** de `vkQueueSubmit`; `dispatch ...` é impresso na gravação do comando, antes de executá-lo. Portanto, nenhum deles é marcador de conclusão GPU. O trace permite dizer que o produtor chegou ao gate e a troca terminou; não identifica sozinho qual instrução do combine executou. Além disso, `signal_tl=958` registra o valor solicitado: o retorno da função que sinaliza é ignorado, como descrito em S4.

O caminho normal após o gate FFN é pequeno: soma canônica dos parciais e expansão HC. Fontes: [gate/combine FFN](/home/terminator/ds4/ds4.c:33654), [fim da camada](/home/terminator/ds4/ds4.c:38188), [serviço TP](/home/terminator/ds4/ds4_vulkan.c:1913), [submit](/home/terminator/ds4/vulkan/vk_setup.c:1190).

**Correções necessárias na leitura do coredump**

1. **VA zero não está comprovada como causa.** O arquivo imprime `[gfxhub] Page fault observed`, endereço `0` e status `0`, em suas linhas 489–491. O código upstream de `amdgpu_dev_coredump.c` imprime essa seção incondicionalmente a partir de `vm_manager.fault_info`. Assim, zeros podem representar ausência de informação útil; é necessário correlacionar com um fault real no dmesg/PASID. Isso também reconcilia o texto do handoff que originalmente registrava ring timeout sem page fault. A ressalva vem do [código do kernel](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdgpu/amdgpu_dev_coredump.c#L388); não foi auditado o fonte exato do kernel CachyOS 7.2.0 desse nó.

2. **Não há `WAIT_REG_MEM` nos dois IBs preservados.** A decodificação por cabeçalhos PM4 consumiu exatamente os 56 dwords do IB #0 e os 1592 do IB #1. Nenhum pacote tem opcode `0x3c`; tampouco apareceu `0x93` nessa caminhada. O IB #1 contém 28 `DISPATCH_DIRECT`, 28 `RELEASE_MEM` (`0x49`), 28 `ACQUIRE_MEM` (`0x58`) e 28 `PFP_SYNC_ME` (`0x42`). Os pacotes `0xc0064900` com campos zero são `RELEASE_MEM`, não `WAIT_REG_MEM`. A identificação dos opcodes foi conferida nas [definições AMD do kernel](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdgpu/soc15d.h). Campos de endereço zero nesses pacotes não bastam para identificar dereference nulo. Esta conclusão se limita aos IBs preservados, não a todo comando de todos os rings.

3. **O IB preservado não é simplesmente o pequeno combine FFN.** Ele contém uma sequência longa com dispatch `(4096,64,1)`, depois `(262144,1,1)`, oito `(342,256,1)`, `(1366,256,1)` e estágios compatíveis com HC/router. Essa sequência é compatível com atenção, RoPE/projeção e router, como no dispatch trace do líder. Não fiz associação inequívoca a layer/chunk/submit do mesmo run: faltam o trace correspondente do worker e o mapeamento de pipelines/IBs. Logo, não se deve colar automaticamente esse IB ao submit `959` do outro trace.

**S1 — contrato de publicação do gate: host escreve depois do submit do consumidor**

Pontos de entrada: [serviço e sinalização](/home/terminator/ds4/ds4_vulkan.c:1948), [construção do gate](/home/terminator/ds4/ds4_vulkan.c:2169), [barreira host](/home/terminator/ds4/vulkan/vk_pipeline.c:1233), [escolha da barreira no dispatch](/home/terminator/ds4/vulkan/vk_pipeline.c:1349), [RDMA com staging](/home/terminator/ds4/ds4_tp.c:2350), [TCP](/home/terminator/ds4/ds4_tp.c:3870).

O engine submete o consumidor aguardando `958` antes de o serviço terminar de preencher `batch_ffn_out`. O serviço espera o produtor, recebe os parciais e chama `vkSignalSemaphore`. Essa ordem de execução é intencional e aparece no trace.

O problema a investigar é a publicação da memória nessa ordem:

- O caminho do transporte escreve diretamente pelo ponteiro CPU de `big_in`. Não passa por `ds4_gpu_tensor_write` nem marca `ds4_vk_note_host_write`.
- A barreira `HOST_WRITE` só é gravada quando `g_host_dirty` já está marcado **na gravação**. Nesse momento, a recepção futura ainda não ocorreu. Marcar a flag somente depois da recepção não corrigiria retroativamente um command buffer já submetido.
- A barreira genérica usa `ALL_COMMANDS`/`MEMORY_WRITE`, sem estágio host explícito. O kick também não grava uma barreira específica de publicação GPU→host antes de o serviço ler `big_out`.
- O caso RDMA observado é `direct=0`: há `memcpy` de `stage_recv` para `in`. O comentário de `tp_flush_range`, que dispensa flush no RDMA porque o NIC escreveria diretamente, não descreve esse caso. Existe um acquire fence **antes** dessas cópias; o caminho de sucesso retorna sem passar pelo `tp_flush_range` usado no TCP.

Memória `HOST_COHERENT` dispensa flush/invalidate explícito de mapeamento, mas a disponibilidade entre domínios continua relevante. O submit garante publicação das escritas host anteriores a ele; aqui a escrita relevante é posterior. O sinal host ordena execução, sem substituir automaticamente toda operação de domínio de memória necessária. Essa é a base normativa da suspeita, conforme a [especificação Vulkan](https://docs.vulkan.org/spec/latest/chapters/synchronization.html#synchronization-host-access-types). A mesma especificação permite o padrão de timeline host/GPU quando os sinais posteriores dependem do sinal host; usar um único semáforo não é, por si, erro.

**A favor:** ambos os transportes compartilham o consumidor antecipadamente submetido; o worker lê o buffer remoto como primeiro operando no combine, e a carga/memória anterior muda com atenção inteira. A recepção tem 64 MiB em F4096.

**Contra:** esse contrato é usado em muitos gates que passam. Leituras stale de floats em `vk_add`/HC normalmente explicariam corrupção numérica, não sozinhas um hang de command processor: esses valores não são ponteiros. A falta de flush específica do staging RDMA também não explica isoladamente o TCP falhar.

**Teste discriminante futuro:** separar dois fatores: garantir publicação explícita nos dois sentidos mantendo a submissão antecipada; e, em outro A/B, só submeter o consumidor após a recepção. Comparar checksums/parciais CPU e consumo GPU na fronteira. Se apenas atrasar o submit resolver, ainda restam tanto visibilidade quanto timing/driver. Não foram implementadas nem executadas essas mudanças.

**S2 — dispatch completo e fronteiras de command buffer alteram o estado que chega ao gate**

Fontes: [decisão de row-split](/home/terminator/ds4/ds4.c:31316), [atenção indexada com prefixo](/home/terminator/ds4/ds4.c:32452), [atenção indexada dividida](/home/terminator/ds4/ds4.c:32647), [gate da atenção](/home/terminator/ds4/ds4.c:33042), [kernel comum](/home/terminator/ds4/ds4_vulkan.c:15406), [flush antes do fill](/home/terminator/ds4/ds4_vulkan.c:2401), [fill das contagens MoE](/home/terminator/ds4/ds4_vulkan.c:13685).

O row-split não muda apenas `n_raw`: divide Q/heads/projeções em views de linhas e acrescenta um gate de atenção. Na camada indexada, o caminho dividido chama **a mesma** `ds4_gpu_attention_indexed_mixed_batch_heads_tensor`, chegando ao mesmo `vk_attn_prefill`; não há aí um shader indexado exclusivo chamado `_heads_range`. As diferenças são views, geometria e sequência de submits. Com 4096 linhas, cada rank consome 2048 no split; sem split consome 4096. Um tensor Q/heads completo de `4096×64×512×4` ocupa 512 MiB, com o dobro das linhas acessadas por rank em relação ao split.

Além do gate, há splits implícitos: `ds4_gpu_tensor_fill_f32` submete o CB anterior sem esperar antes de gravar o fill. O MoE o utiliza para zerar contagens depois do router. Isso ajuda a explicar por que um IB contendo atenção até router pode coexistir com um log que já gravou o combine. Uma falha latente nesse submit, em cache/recursos do driver ou no estado de shader, pode aparecer quando o submit seguinte é tentado.

O [run `nosplit`](/home/terminator/ds4/docs/handoffs/artifacts/deepseek-tp-q8k-20260921/tp-tp65-q8k-f8192nosplit-leader.log:166) registra progresso `0/8192`, projeção com `n_tok=4096` e falha `layer 3 gate 1 seq 4`, sem progresso de 4096 tokens. Isso é evidência forte de falha já no primeiro chunk quando o split está ausente. **O histórico de KV não deve ser tratado como condição necessária universal.** Falta o manifesto exato de env desse run; se `nosplit` foi obtido elevando `DS4_TP_PREFILL_SPLIT_MIN`, a opção muda atenção e shared FFN simultaneamente. Portanto não isola apenas a atenção.

**A favor:** o limiar de linhas e a primeira camada comprimida selecionam um perfil de execução específico; tiled falhar antes também é compatível com recursos/estado de pipeline. O push correto não valida estado RADV, recursos internos, residência ou vida útil dos objetos.

**Contra:** o produtor alcançar arrival válido torna um hang persistente naquele mesmo dispatch anterior menos provável. Também não há demonstração de erro do driver; o IB disponível e o trace do gate não foram associados ao mesmo run. Single-node passa, e ambos os nós reportam a mesma família de GPU, mas têm footprints de memória diferentes.

**Testes discriminantes futuros:** usar o profiler existente `DS4_METAL_LAYER_STAGE_PROFILE=1` com `DS4_METAL_LAYER_STAGE_PROFILE_LAYER=2`, que insere waits por estágio. Se o problema desaparecer, isso localiza sensibilidade à segmentação, não comprova qual barreira faltava. Capturar GPU timestamps completos e o coredump do mesmo run, distinguindo submit/retorno/wait. Depois comparar, separadamente, redução do grid de atenção e inclusão de uma fronteira de submit/espera mantendo o grid completo. A/B com papel dos nós invertido separaria sensibilidade ao rank da sensibilidade ao nó/memória, respeitando a capacidade de cada um.

**S3 — `pending_drain` pode liberar command buffers ainda em execução**

Fontes: [lista e drain](/home/terminator/ds4/vulkan/vk_setup.c:153), [avanço no submit](/home/terminator/ds4/vulkan/vk_setup.c:1265), [wait normal](/home/terminator/ds4/vulkan/vk_setup.c:1357), [wait do serviço](/home/terminator/ds4/vulkan/vk_setup.c:1403), [API de readback](/home/terminator/ds4/ds4_vulkan.c:2940).

`ds4_vk_pending_drain` denomina `g_vk.timeline_value` como valor confirmado e libera todo CB com sinal menor ou igual a ele. Porém os submits avançam essa mesma variável **antes de a GPU concluir**. O wait normal só faz `max(valor_atual, valor_esperado/observado)`, sem separar progresso confirmado de progresso reservado/submetido.

Exemplo lógico do defeito: CB A sinalizará 100; CB B sinalizará 103 e ainda está pendente. `g_vk.timeline_value=103`. Um wait por 100 termina, mas o drain usa 103 e libera A **e B**. Isso pode invalidar memória de comando/IB e produzir device loss independentemente do conteúdo do push.

**A favor:** é uma falha objetiva de lifetime que combina com falha tardia e argumentos corretos; não exige dados numéricos errados.

**Contra decisivo neste trace:** `ds4_vk_timeline_host_wait_timeout`, usado pelo serviço TP para arrival, **não chama o drain**. O caminho layer-major normalmente espera o submit mais recente no fim da camada. Não encontrei um wait normal por valor antigo comprovadamente executado entre `956` e `959` nesse run. O prefill Vulkan aqui também não ativa o bloco de readback assíncrono protegido por `DS4_ROCM_BUILD`. Portanto, este é um defeito real com pertinência causal ainda baixa, não uma explicação estabelecida do hang.

Há uma segunda fragilidade na mesma área: o overflow da lista, em `ds4_vk_pending_push`, chama o wait normal enquanto os chamadores já seguram `g_tl_mutex`; o wait volta a adquirir esse mutex. O limite é 4096 CBs, e os waits por camada tornam esse overflow improvável na reprodução registrada.

**Teste discriminante futuro:** registrar, antes de cada liberação, o sinal associado ao CB, o contador retornado por `vkGetSemaphoreCounterValue` e o valor submetido. Uma liberação com sinal maior que a conclusão comprovada confirmaria o acionamento. Um teste separado com dois submits e wait apenas no primeiro exercitaria esse defeito; não substitui a reprodução DeepSeek.

**S4 — falha de submit/sinal pode transformar o incidente em deadlock de CPU**

Fontes: [lock no submit](/home/terminator/ds4/vulkan/vk_setup.c:1178), [retorno de erro sem unlock](/home/terminator/ds4/vulkan/vk_setup.c:1255), [retorno de erro do kick, que libera o mutex](/home/terminator/ds4/vulkan/vk_setup.c:1044), [sinal ignorado pelo serviço](/home/terminator/ds4/ds4_vulkan.c:1997).

`ds4_vk_submit_cb` adquire `g_tl_mutex`; se `vkQueueSubmit` falha, libera o CB e retorna 0 sem liberar o mutex. A próxima operação que precise dele pode ficar bloqueada. O ramo equivalente de erro em `ds4_vk_gate_kick` faz o unlock, mostrando a assimetria.

Além disso, o serviço ignora o retorno de `ds4_vk_timeline_signal_host(req.signal_tl)`. O log posterior usa `ok` da troca de rede; assim, `ok=1 ... signal_tl=958` não certifica que `vkSignalSemaphore` retornou sucesso. Uma falha de liberação pode deixar o consumidor aguardando até device loss ou encerramento.

**Impacto:** explica um processo permanecer preso depois de uma falha GPU/transporte, compatível com os órfãos descritos no handoff. Não explica por que a primeira falha aparece nesse tamanho de atenção. Deve ser tratado como defeito de recuperação e observabilidade, separado da causa inicial.

**Teste discriminante futuro:** verificar se houve retorno de erro do submit antes do deadlock e colher stacks das threads, procurando espera em `g_tl_mutex`; distinguir explicitamente retorno do sinal host, contador real e sucesso de rede. O log atual não oferece todas essas garantias.

**Suspeitas rebaixadas pela leitura do código**

- **`ratio=512` no push:** intencional no modo top-k; é `top_k`, não o ratio de compressão da camada. `flags=19` seleciona ring, compressed e top-k. O shader limita IDs a `[0,n_comp)` antes de carregar KV; não usa scores/valores de atenção como endereços.
- **ABI do `vk_attn_prefill`:** o SPIR-V local foi desassemblado em leitura apenas. Q começa no offset 0, `n_q` em 56, `first_kpos` em 64, `ratio` em 80, `flags` em 84, `raw_cap` em 96, `raw_start` em 100 e `scale` em 104. Esses offsets coincidem com a struct C. Os campos adicionais do push ficam após o prefixo. O antigo deslocamento do push não reaparece no fonte/SPIR-V inspecionado; isso não verifica o binário remoto ausente.
- **Aviso de qword zero em `qwen_q8_0_toktile`, offset 48:** nesse shader o offset contém os dois strides opcionais, cujo zero seleciona o stride padrão, conforme [layout do shader](/home/terminator/ds4/vulkan/shaders/vk_matvec_q8_0_toktile.comp:54). O aviso genérico não demonstra endereço nulo. Também `add=0` em `vk_hc_expand` é válido quando `has_add=0`.
- **Aliasing do add no rank 1:** a ordem canônica troca os operandos, mas `dst==b` é elemento a elemento no shader e não há leitura de outra linha. Os buffers `batch_routed_out` e `batch_ffn_out` são alocações distintas; o segundo tem capacidade `prefill_cap×DS4_N_EMBD×4`. Não foi encontrada sobreposição/OOB determinística nesse combine para 4096 linhas.
- **Top-k como acesso direto fora de limites:** a proteção do shader e o A/B com máscara reduzem essa hipótese. O A/B não elimina score/top-k/sort nem seus buffers, pois o caminho de máscara ainda passa por eles.
- **Regrow do scratch top-k:** o default usa `ds4_vk_retire_tensor`, não free imediato. A falha antiga de free em overflow da lista de retired não está presente nessa implementação. Persistem contratos frágeis em outras APIs, mas não há acionamento comprovado aqui.
- **Colisão numérica óbvia da timeline:** a sequência local `956 → 958 → 959` é coerente. O submit consumidor declara o semáforo de wait e `ALL_COMMANDS`; o próximo kick consome o gate anterior. A função `big_gate_wait` ser no-op não significa ausência de wait GPU. Não há evidência nesse trecho da antiga regressão de grupos acumulados.
- **RDMA, Q8_K ou split 65/35 como causa exclusiva:** os controles TCP, FP32 e 70/30 do handoff enfraquecem essas atribuições. O teste `compidx` não eliminou o indexer; a opção não corresponde a uma chain implementada, e as ablações encontradas ficam no caminho de decode, não nesse prefill em batch.

**Sequência sugerida para a próxima investigação, sem implementação nesta auditoria**

1. Recuperar o dispatch trace do worker citado no summary e ligar coredump, timestamps, PID/PASID, env e hashes ao **mesmo run**. Não usar a suposta espera em VA zero como premissa.
2. Ativar apenas instrumentação já existente: `DS4_TP_GATE_TRACE`, `DS4_VK_TIME_SUBMIT` e validação Vulkan, confirmando que a validation layer foi carregada. O primeiro objetivo é distinguir bloqueio dentro de submit, espera do semáforo e execução do consumidor.
3. Usar o profiler por estágio só no layer 2 para testar sensibilidade à segmentação. Comparar F8192/4096 com o controle 2048 e recuperar o env de `nosplit`. Profilers alteram timing; um desaparecimento do bug não equivale a correção.
4. Priorizar A/B de publicação do gate e de fronteira de submit. Somente depois atribuir a um kernel/driver ou a um mecanismo de lifetime. Testes que removam a rede, como `DS4_TP_AUDIT_NO_NETWORK`, deixam parciais remotos inválidos e servem apenas para localização, nunca para validar logits.
5. Se a extensão de row-split for experimentada, preservar a janela: com `extra=n_raw_full-n_tokens`, usar views Q/heads/top-k do rank e `n_raw_rank=tp_row0+tp_rows+extra`, conservando `raw_start_full`. Assim `pos0+tp_row0+tp_rows-n_raw_rank=pos0-extra`. Validar separadamente a geometria e a mudança de gates; se passar, demonstrará contorno/novo caminho funcional, não explicará por si o defeito original.

O resultado desta auditoria é uma lista priorizada de hipóteses com condições de confirmação. Os defeitos S3/S4 são identificáveis estaticamente; a ligação deles ao hang GPU precisa ser demonstrada. S1 é uma lacuna de sincronização a testar, e S2 permanece uma hipótese de interação de execução/driver. Nenhum deles foi promovido a causa raiz sem evidência de execução.
