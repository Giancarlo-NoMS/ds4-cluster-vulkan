# Session checkpoint — 2026-09-14 — Qwen TP-integral 25GbE (auditoria → P2.5 grouped + P0 ref)

> **Checkpoint histórico.** A direção vigente está na
> [referência de scaling EP de 15/09](../audits/REFERENCE-2026-09-15-qwen-scaling-ep-25gbe.md)
> e plan_qwen.md §143.55: EP como linha principal, TP-expert congelado,
> meta do usuário **1,2×–1,5× em prefill e geração**. Não executar a fila
> de retomada antiga abaixo sem essa atualização.

Date: 2026-09-14 (UTC-3, América/São_Paulo).
Workspace: `/home/terminator/ds4`. Worker: `root@10.10.10.2`, `/home/giancarlo/ds4`.
Status: **auditoria AUDIT-2026-09-14 executada até P2.5 grouped + referência P0;
DEPOIS a revisão `AUDIT-2026-09-14-qwen-tp-integral-revisao-p0-p2.md` foi
EXECUTADA (§143.49, handoff `HANDOFF-2026-09-14-qwen-tp-integral-revisao-p0p2.md`):
correções R01–R12, engine TP-expert atrás de `DS4_QWEN_EXPERT_MODE=tp`, EP
intacto, 9 ilhas verdes e `make vulkan` OK. Binário local
`9f376065f9162130` NÃO sincronizado com o worker; nenhum `ds4` nos dois nós.**
Nada foi commitado (convenção do repo: worktree + handoffs; HEAD `c50e4d4` não
identifica a implementação).

## 1. Binários e backups (identidade)

- Líder + worker: `ds4` = `0e097ca1c1cc3c8e2a16e257f1315691ad5247e3508178e6aa83c98c8c89a273`
  (link Vulkan 14/09; inclui fiação subgroup-control + operador kslice, ambos inertes nos paths EP).
- Backups líder: `ds4.0e097ca1.bak` (= atual, nome correto), `ds4.33e71895.bak` (**atenção:** nome herdado errado — o `cp` rodou após o link, então contém `0e097ca1`, não o `33e71895` original; o binário `33e71895` original foi perdido, superseded pelo atual que é superconjunto), `ds4.395ea3eb.bak` (14:15, pré-sessão).
- Backups worker: `ds4.c3638167.bak` = `c36381679af0f6e5` (último build validado em par, §143.38), `ds4.395ea3eb.bak`, `ds4.0553d526.bak`, `ds4.0c86d38e.bak`, `ds4.493efcd5.bak`, `ds4.4fb71cb6.bak`.
- Worker: up >6h, GTT 42 GiB (`45097156608`), 44 GiB livres, sem `ds4`. Líder: 88 GiB livres, sem `ds4`. Swap 1,3/91 GiB (incidente resolvido, §4).

## 2. Fontes tocadas nesta sessão (sha-12 na hora do save)

- `def4bbc1bebf ds4_tp.h`, `ff23dbd195ea ds4_tp.c`, `cb03b5b60268 ds4.c`
- `da299cec8a1f ds4_qwen4exp.h`, `453d1f674e57 ds4_qwen4exp.c`
- `80c9af4cc4e0 ds4_qwen_pack.h`, `067b8c5fd72b ds4_qwen_pack.c`
- `1a584a22b88c ds4_gpu.h`, `39153273e952 ds4_vulkan.c`
- `d95968bd8b92 vulkan/vk_setup.c`, `ed24b575d2ab vulkan/vk_setup.h`
- `85298bdbc8dd vulkan/shaders/vk_matvec_iq4_nl_f32_selected_kslice_wave32.comp`
- `4381aef22320 tests/test_iq4_kslice.c`, `19092660a875 tests/test_qwen_pack_loader.c`
- `8360d1263f23 tests/test_qwen_pack_manifest.c`, `df693a66f227 tests/test_qwen_pack_tool.c`
- `cb8392c4bb94 tests/test_qwen_heads_partition.c`, `20f196c5eb89 tools/qwen_tp_pack.c`
- `7c71ce66d7a0 Makefile`, `c704128a28a0 docs/AGENT.md`, `027ef02072b9 plan_qwen.md`
- DeepSeek intacto (verificado a cada rodada): `git diff -U0 ds4_tp.c ds4_tp.h ds4.c | grep -E "^[+-].*(cuda_tp_ep|metal_graph_cuda|dist_session|deepseek4)"` → vazio.

## 3. Fechado nesta sessão (plan_qwen.md §§143.39–143.47)

| Item | Resultado |
|---|---|
| P0/P1 fundação (§143.39) | splits unificados, header exato, `fast_limits`/`fragments`, descritor de coletiva, manifesto 3-partes, hatch QSA |
| P2-scaffold (§143.40) | modos expert/dense/HC + hello bits + rejeição simétrica; partições GDN/QSA + ilha; contadores big-gate |
| P2 pack-contract (§143.41) | DS4QPACK1 + validador + ilha |
| P2 packer streaming (§143.42) | `tools/qwen_tp_pack` (+`--verify`, tabela de tipos completa) + ilha GGUF sintético |
| P2 packs reais (§143.43) | `pack.r0`/`pack.r1` 23.797.432.320 B cada (22,16 GiB, 144 entradas), ~55 s/rank, FNV OK, byte-check vs GGUF True |
| P2 loader (§143.44) | `ds4_qwen_pack_loader` (mmap, abre 22 GiB em 1 ms) + ilha |
| P2.5 operador+ilha (§143.45) | kslice IQ4 Wave32 + `test_iq4_kslice` 8/8 (achado RADV Wave64 documentado) |
| P2.5 grouped (§143.46) | ilha 12/12 (ntok até 17) |
| P0 referência (§143.47) | single 52,42/15,11 (`02139cf8`), par EP 47,91/14,93 (`956b2bb2`), manifests |

Ilhas verdes (7 + state RC=0): iq4-kslice, pack-loader/manifest/tool, heads-partition, q5/q6-kslice.

## 4. Incidentes e pré-existências (não mexer sem motivo)

1. **Swap (sessão):** primeiro checker Python leu GGUFs inteiros na RAM. Packer é inocente (streaming). Disciplina: só seek+janelas ≤64 KiB; mmap no loader.
2. **`make ds4` non-Vulkan quebrado pré-sessão:** dump de debug anterior usa membros Vulkan fora do guard (`qwen_debug_dump_batch_router`, ~ds4.c:55187). Objetos Vulkan OK. Não mexido.
3. **Nativo F32 rows4 suspeito:** compila Wave32 neste RADV (NIR `api_subgroup_size: 32`, zero `exec_hi`) e cobre metade do K em silêncio (`DS4_QWEN_IQ4_NATIVE=1`). Não mexido (opt-in experimental).
4. **Armadilhas de ilha:** model-map once-per-process; fork herda `g_failures` (reset no filho); halves ímpares `[0,b)+[b,N)`; ativação por slot; pesos window-local no kslice; strides em bytes (linhas 192 B ≠ múltiplo de 18 B).

## 5. Artefatos

- Packs: `/home/terminator/ai_models/Qwen3.8-Flash-Next/packs/` (`pack.r0/r1` + `.manifest` sha `7a53aabcd1b48107`/`d9d981902d8f3448` + `pack-r{0,1}.log`).
- Runs: `docs/handoffs/artifacts/qwen-tp-integral-p0/v19-single-r1.*` (−snap-before, log, stdout, dmesg); par v19 na campanha `.../v4-20260912/` (`v19-base-story2k-r1-*` + driver log + manifest).
- Handoffs da sessão: `HANDOFF-2026-09-14-qwen-tp-integral-p0p1.md`, `-p2scaffold.md`, `-p2pack.md`, `-p2packer.md`, `-p2pack-real.md`, `-p2dot5.md`, `-p2dot5-grouped.md`, `-p0ref.md`.
- /tmp é tmpfs e efêmero: `story2k.txt` regenerável (`head -c 9060 tests/long_context_story_prompt.txt`); scripts `/tmp/*.py`, `/tmp/dbg*`, `/tmp/test_loader_real*` são descartáveis (lógica vive nos testes commitados no worktree).

## 6. Retomada (ordem)

1. **NOVO (revisão executada §143.49):** correções R01–R12 + engine TP-expert
   + operador Q8_0 strided + ilha de cadeia completa (sintético e packs
   reais). Antes do par: sincronizar o binário `9f376065` (backup + sha nos
   2 ranks), atualizar `run_with_monitor.sh` no nó para registrar a linha
   `ds4: Qwen TP effective:` (R07), e rodar a matriz causal 5× intercalada
   EP vs TP com a meta final **≥1,5× single-node** no decode.
2. Depois P3 GDN-24 (particionador pronto, §143.40), P4 QSA-heads, P5 HC
   condicional, P6 gates.
3. Protocolo de par: snapshot pré-voo, backup+sync com hash igual,
   manifests, dmesg, `run_with_monitor.sh` (worker: up ≥2 min, GTT 42 GiB,
   sem `ds4`); `tpenv=` carrega os forwards (ler com `effective_*`).
4. Restrições permanentes: DeepSeek intacto (grep de guarda), sem defaults
   novos, HC replicado, sem `FAST_MAX_ROWS=128` sem fragmentação, sem
   leitura integral de arquivo grande.

## 7a. Incidente pós-handoff: crash do driver no v20 (19:52)

- O par v20 (`9f376065`, EP controle, story2k, ctx 4096, pct 50) foi a
  primeira rodada pesada do binário novo. O worker sincronizou às 19:46
  (`ds4.0e097ca1.bak`) e o snapshot pré-voo foi feito às 19:48.
- Às 19:52:01 o líder morreu em `amdgpu: Not enough memory for command
  submission!` durante a fase `model arena copy`/`page touch`; Xorg/xfwm4
  caíram junto (sessão X reiniciada, sem reboot). Snapshot pós-crash às
  19:58. Detalhes e evidência:
  `docs/audits/AUDIT-2026-09-14-v20-driver-crash-arena-copy.md`.
- Leitura: carveout de VRAM de 2 GiB saturado (2,13 GiB usados) — não é
  memória de sistema nem GTT. v19 já rodava com ~6 MB livres; o v20 perdeu a
  corrida. Antes de repetir teste pesado: usar o snapshot sempre e qualificar
  um override opt-in GTT-only (`DS4_VK_MEM_NO_DEVICE_LOCAL=1`).

## 7. Revisão P0–P2 executada (14/09/2026, pós-checkpoint)

- Handoff dedicado: `docs/handoffs/HANDOFF-2026-09-14-qwen-tp-integral-revisao-p0p2.md`;
  plano §143.49; auditoria-mãe da revisão
  `docs/audits/AUDIT-2026-09-14-qwen-tp-integral-revisao-p0-p2.md`.
- Fontes tocadas: `ds4.c`, `ds4_tp.c/.h`, `ds4_qwen_pack.c/.h`, `ds4_gpu.h`,
  `ds4_vulkan.c`, `vulkan/vk_setup.c`, `vulkan/vk_pipeline.c/.h`, shader novo
  do kslice Q8_0 (+ spv/h), `tests/test_iq4_kslice.c`,
  `tests/test_iq4_kslice_q8.c` (novo), `tests/test_qwen_pack_manifest.c`,
  `tests/test_qwen_pack_tool.c`, `tests/test_tp_expert_chain.c` (novo),
  `tools/qwen_tp_pack.c`, `Makefile`, docs.
- 9 ilhas PASS; `make vulkan` OK; guarda DeepSeek vazia; binário local
  `9f376065f9162130` (worker ainda com `0e097ca1`).
