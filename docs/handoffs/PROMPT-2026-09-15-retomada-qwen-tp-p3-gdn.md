# Prompt de retomada — Qwen TP, continuação em 2026-09-15

> **SUPERADO para execução:** não copiar o prompt abaixo para continuar
> TP-expert/P3. Ler primeiro a
> [referência EP de 15/09](../audits/REFERENCE-2026-09-15-qwen-scaling-ep-25gbe.md)
> e plan_qwen.md §143.55. Direção: scaling EP, meta **1,2×–1,5× em
> prefill e geração**, TP-expert congelado. A revisão também identificou
> duplicação de ssm_out no prefill com GDN_SPLIT=1; baseline usa flag=0.
> Este prompt permanece apenas como histórico da tarefa anterior.

Copie o bloco abaixo como primeira mensagem do agente amanhã.

---

Retome o trabalho de TP do Qwen exatamente de onde paramos (sessão de
14–15/09/2026). Leia primeiro, nesta ordem:

1. `docs/handoffs/HANDOFF-2026-09-14-qwen-tp-crash-override-first-run.md`
2. `docs/audits/AUDIT-2026-09-14-v20-driver-crash-arena-copy.md`
3. `plan_qwen.md` §§143.49–143.52
4. `docs/handoffs/SESSION_STATE-2026-09-14-qwen-tp-integral.md`

**Estado congelado:** binário `8f0756bb4149e7a9` nos DOIS ranks
(líder `/home/terminator/ds4/ds4`, worker `/home/giancarlo/ds4/ds4`,
backup no worker `ds4.52e87818.bak`); packs reais no worker em
`/home/giancarlo/ai_models/Qwen3.8-Flash-Next/packs` (sha256
`pack.r0 5edcf815…`, `pack.r1 c74124f1…`); defaults promovidos: QSA
batched em sessão TP, router F32 toktile na cadeia TP, kslice down rows4,
override GTT-only via `DS4_VK_MEM_NO_DEVICE_LOCAL=1`.

**Protocolo obrigatório (não pule):**
- Antes de QUALQUER teste Vulkan/GPU:
  `scripts/vk-session-snapshot.sh <arquivo> "<label>"` e um probe do
  worker (`ssh root@10.10.10.2` meminfo+GPU); pareie com dmesg pós-run.
- Antes de rodada pesada, drene os pools TTM dos dois nós (o
  `GPUReclaim` do `/proc/meminfo` está em kB e não drena sozinho):
  `docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912/drain_local.sh 62000`
  e `.../drain_worker.sh 44000`.
- O harness aborta se `MemAvailable` do líder < 60 GiB ou do worker
  < 38 GiB; o wrapper `run_with_monitor.sh` deve ser invocado da raiz do
  repo (ele usa `./ds4`).

**Comandos de referência (par Qwen, story2k, ctx 4096, N=32):**
```bash
cd /home/terminator/ds4
ART=docs/handoffs/artifacts/qwen-tp-v2-output-split-20260911/v4-20260912
[ -s /tmp/story2k.txt ] || head -c 9060 tests/long_context_story_prompt.txt > /tmp/story2k.txt
# EP (default de produção):
PCT=50 CTX=4096 N=32 \
TPENV="DS4_VK_MEM_NO_DEVICE_LOCAL=1 DS4_QWEN_EXPERT_MODE=ep DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4" \
TPENV_WORKER="DS4_VK_MEM_NO_DEVICE_LOCAL=1 DS4_QWEN_EXPERT_MODE=ep DS4_QWEN_RDMA_FAST_MAX_ROWS=64 DS4_QWEN_RDMA_FAST_RING=4" \
"$ART/run_with_monitor.sh" <label> /tmp/story2k.txt
# TP-expert (packs):
#   troque EXPERT_MODE para tp e no worker acrescente
#   DS4_QWEN_PACK_DIR=/home/giancarlo/ai_models/Qwen3.8-Flash-Next/packs
# Matriz 5x EP vs TP com defaults + drenagem dupla + snapshot por rodada:
bash "$ART/run_matrix_v41.sh"
```

**Última medição (matriz v41, 10/10 rc=0, zero faults, 5/5
determinístico):** EP pair 58,35/14,34; TP pair 51,29/14,42; single-node
de referência 52,42/15,11. O par já supera o single no prefill (+11,3%
EP); **falta o decode (~5% abaixo)**, porque só o MoE está dividido e
GDN/QSA/HC seguem replicados.

**Tarefa de hoje — P3 GDN-24 (decode):** particionar o GDN do decode
(`batch_gdn_m1_qkv`, `_control`, `_recurrence`, `_ssm_out`; ~21 ms/token
no single) pela dimensão de valores (24 values por rank; Q/K replicados;
metades [0,24)/[24,48), nunca Q/K contíguos em uma metade). Já existem:
o particionador `ds4_qwen_gdn_head_partition_contiguous`
(`ds4_qwen4exp.c`), o hello bit do split, e o kslice q6_k/q8_k do
`ssm_out` prefill (`DS4_QWEN_TP_GDN_SPLIT=1`, opt-in, determinismo 3/3,
custo 7,6% prefill). Falta o wiring do decode (M=1) e a validação de
determinismo/qualidade. Meta: ~10 ms/token de ganho para passar o single
também no decode. Depois P4 QSA-heads e P5 HC.

**Restrições permanentes:** DeepSeek intocado (grep de guarda
`cuda_tp_ep|metal_graph_cuda|dist_session|deepseek4` vazio a cada rodada);
sem defaults novos sem evidência; `make ds4` non-Vulkan segue quebrado
pré-sessão (não reabrir); nativo F32 rows4 suspeito; não commitar (worktree
+ handoffs); não rodar dois processos grandes ao mesmo tempo (lock
`/tmp/ds4.lock`).

---

## Anexo A — EP pair × TP pair (explicação simples)

- **EP pair** (`DS4_QWEN_EXPERT_MODE=ep`, default): cada nó guarda
  **metade dos experts** (rank 0: experts 1–256; rank 1: 257–512) e carrega
  os tensores normais do GGUF. Para cada token, o roteador escolhe os 10
  experts globais; cada rank calcula **só os experts dele** entre os 10 e o
  resultado parcial da camada é somado pela rede. Não precisa de packs.
- **TP pair** (`DS4_QWEN_EXPERT_MODE=tp`, opt-in): cada nó guarda
  **metade de cada expert** num pack (`pack.r0`/`pack.r1`): o gate/up de
  cada expert é cortado em linhas (metade do miolo por rank) e o down é
  cortado nos blocos de K. Para cada expert selecionado, **os dois ranks
  calculam juntos** a metade deles e somam. Exige os packs nos dois nós
  (`DS4_QWEN_PACK_DIR`).
- **Quando rodar normal (sem flag), vale o EP.** O TP só liga com
  `DS4_QWEN_EXPERT_MODE=tp` explícito. Hoje o EP é mais rápido no prefill
  (58,4 vs 51,3) e levemente melhor no decode; o TP existe para o dia em
  que a memória por nó for o limite (packs menores/ortogonais ao layout
  do GGUF).
