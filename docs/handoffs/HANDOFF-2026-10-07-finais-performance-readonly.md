# Handoff — performance dos finais TP/EP, read-only

Pedido: DeepSeek V4 Flash 0731 Q4_K e Qwen3.8 Flash Next Q8_0 + PLE ativo;
líder 8700G/96 GB/DDR5-8000 e worker provisório 8500G/96 GB/DDR5-7200.
**Split 50/50 fixo**, nenhuma implementação/build/commit. Prioridade de
eficiência é o8700G; diferenças de compute/espera do par provisório ficam
TEMP-HW-IMBALANCE, sem sugerir geometry específica para 8500G.

Relatório: [AUDIT-2026-10-07-finais-performance-readonly.md](../audits/AUDIT-2026-10-07-finais-performance-readonly.md).
Artefatos: [final-performance-20261007](../audits/artifacts/final-performance-20261007/).
Binário final `f2198e9540fe39c53081fa0ca8b2ca2fed4fe6dcfd814865cfeef9ba691ec749`
igual L+W. Fontes/binário/harness com hashes antes/depois iguais. O WIP
anterior permanece, não limpar nem atribuir alterações antigas a esta sessão.

## Evidência central

- DeepSeek decode L: Q4 pair 64,452 +down 34,949 =99,401 ms/avaliação,
  ~1,899 GB lógicos/19,1 GB/s; W 559,029 ms. Rota completa de 15 avaliações
  conta 2012 slots owned L e 1858 W. O kernel M1 atual éQ4_K×F32, sem DP4.
  Batch já possui rowlists/T4/DP4 e loads u32 de weights e ativações;
  ambos pair/down têmNR8 por wave. Pair144 VGPR/7 waves, down 96/10.
- Qwen decode L: selected gate/up/down 13,34 ms, ~94 GB/s nominais,
  teto DDR de ganho3,55 ms. Batch selected não tem reuso explícito de
  weights entre tokens; 624 amostras válidas mostram121,68 experts globais
  médios/640 assignments, paddingT4 1,3835× eT32 6,2385×. T4 pode reduzir
  leituras lógicas~2,89×. Reuso físico de cache ainda não foi medido.
- Qwen GDN/QSA ainda replicados no caminho final: ~30,4 ms/avaliação L
  elegíveis e≤399 ms/M64; shared/vocab já partidos. Proposta é particionar
  o caminho por heads com estados locais e output K-slice Q8_0×F32 e gate
  ATTENTION; knobs legadosQ5/Q6 não são esse contrato.
- DS markers decode 6 tokens: exposiçãoGPU562,41L/47,70W ms; transporte
  host538,70L/5,20W; residualL23,70 ms é teto de investigação de sinal/
  release/merge, não custo inteiramente eliminável. Não atacar o residual
  maior deW. Qwen PF13 M64: exposed3729,50L/43,18W; host3696,27L/18,01W.
- PLE:16 linhas/token×170B=2720B Q8, upload10240B F32. READ_PROFILE2
  em 13 M64 atribui99% do reader a fadvise; create~0,2 ms sozinho não
  explica staging de 10 ms. Cache de linhas não recomendado sem hit-rate;
  tabela50,664 GiB +arena64,544 GiB não cabe96 GB.
- Dense/groups/K-slice/F16wide continuam vencedores nos microbenches do
  líder; BW89–114 GB/s. M22 K-slice imprime195 GB/s usando bytes deK inteiro:
  denominador corrigido97,5 GB/s. M24 witness numérico sobrescreve referência;
  não declarar novo MH bit-exato pelo maxdiff impresso. Indexer DS longo
  >512 comprimidos não exercitado no ctx 2048/chat1035.

## Instrumentação e falhas

Fila principal `queue-profile.queue`/`state-profile`:23 labels,19 OK/4 FAIL,
terminou 22:57:22. Três digest Qwen: default r2 l1/seq146, gates l47/seq96,
retry l2/seq627. Quarto FAIL: timeout do diagnóstico merge síncrono seq497
após10chunksM64 completos. Todos statuses ring_delta0L/W. Não atribuir
digest ao 8500G/DDR7200 sem evidência: **COMMON-RISK não resolvido**.

TS Qwen async perde selected PF e primeiros47layersdecode porque
`begin_commands` reseta geração/metadata antes de drain. Não usar TS
parcial como kernel total. Coarse completo é a autoridade por stage.
Rollback transporte `qw-ts-sync` não resolve. Merge síncrono retém480up
e 480down/rank nos 10M64 completos (253,308/258,843 ms L; 987,200/1074,461W),
mas perde primeiro kernel gateprojection. Descartar último chunk parcial.
GPU markers producer/merge_ms0 não medem duração0: só exposição é válida.
DS CSV semmarkers é decode 14 tokens+1record, não prefill. DS CSVmarkers
termina6 tokens completos porque o último não foi flushado no teardown.

Complemento curto `queue-decode.queue`/`state-decode`: controle e perfil
do prompt existente chat-code-reverse,16 emitidos,ctx 2048,asyncfinal.
**2/2 OK**, terminou 23:23:31, zero ring resets, stdoutmd5 igual
`b39aa0cdbec4c08c10456df0dae7f362`. Prefill39 tokens: controle 10,25t/s,
markers10,16; geração5,84/5,88t/s (wall por avaliação182,65/181,41 ms).
Gates GPU14 avaliações completas,672 records/rank: exposed107,015L/21,693W
ms/token; hosttransport100,533L/7,599W; residual6,482L/14,095W;
producer14,566L/60,354W,merge0,095L/0,097W. Coarse/reader 15 avaliações;
descartar4 recordsL/3 W do último token no CSV. Contexto curto separado do longo.
PLE decode 15 calls: staging9,260L/3,102W; reader 9,244L/3,088W;
fadvise 8,991L/2,885W =97,27%/93,42% reader. Agora há evidência específica
para fadvise no decode, sem extrapolar o percentual ao prompt longo.
Total principal+complemento:25 labels,21 OK/4 FAIL; ambos drenados e hashes iguais.

CLI gera16 emitidos mas faz 15 avaliações decode; por isso fechar wall
por avaliação com `(16/15)*1000/TPS`, não `1000/TPS`. Coarse child sobrepõe
top; batch_moe top inclui espera. Payload/CQ não mede bandwidth wire.
ISA/resources maxwaves são teto compilado, não occupancy ativa/DRAM stalls.

## Campanhas ordenadas, não implementadas

1. DS Q4 M1 canônicoQ8_K/DP4/packed metadata: alvo condicional50–65 ms/token
   L, teto de memória84,57; contrato numérico novo, qualificar antes de E2E.
2. Qwen Q8batch expert-majorT4, pair+SwiGLU/tiledown: alvo200–400 ms/M64 L,
   teto frouxo~755 ms; manterQ8_0×F32 e ordem slots/ownership.
3. Qwen GDN/QSA heads50/50/state/outputKslice: alvo10–13 ms/token L e
   120–170 ms/M64, menos gates; alto riscoTP/estado/ordem.
4. DS batch fatorar escala inteira após 8 DP4/grupo (ISA516/260 mul_lo,
   até 448/224elimináveis sem overflow), metadatawords eNR4/T4; T8condicional:
   alvo350–850 ms/M512 L; teto frio frouxo2995 ms.
5. PLE reader/staging bounded: decode medido 97,27%fadvise no L,8,991 ms;
   teto advisory 8,99/totalstage 9,26 ms curto; alvo2–6 ms/token, condicionado
   a não deslocar I/O para join; common dependente de storage/cache.
6. Qwen PF routerF32 token-tile: alvo50–90 ms/M64L; teto~137; ties/digest.
7. DS release/retomada de gates: residualL23,70; alvo6–12 ms/token
   condicionado a isolar mecanismo, sem remover86gates/reduções corretas.

Percentuais E2E do relatório são análise de sensibilidade, não speedup
medido de candidatos; worker futuro precisa baseline homogêneo. Não
somar campanhas que atacam mesmos bytes/tempos. Placement DShead-half
0,262 GiB/Qwshared-half0,1167 GiB/rank é capacidade,0ganhoE2E comprovado.

## Próxima sessão

Auditoria encerrada após integrar complemento. Não retomar filas antigas
nem implementar automaticamente: pedido desta sessão autoriza somente
auditoria. Campanhas estão concretas no relatório para seleção posterior
pelo usuário. Qualquer trabalho futuro preserva50/50 e kernels portáveis
ao par 8700G/8000. Antes de run ler RESUME e executar pi-resume, fila detach,
ctx≤2048 com Xorg, guard82 GiB/5000 MiB e drenagem nos dois ranks.
