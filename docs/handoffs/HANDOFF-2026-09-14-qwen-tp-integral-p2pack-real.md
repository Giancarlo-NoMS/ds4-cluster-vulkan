# HANDOFF — 2026-09-14 — TP-integral P2 pack real + loader runtime (DeepSeek intacto)

Status: **packs reais gerados, byte-conferidos e carregáveis em runtime; execução inalterada; DeepSeek v4 TP-EP intacto.** Continua §143.42 (packer).

## 0. Incidente de memória (registrado por exigência do usuário)

O primeiro script de verificação Python leu janelas inteiras dos GGUFs (50 GB/29 GB) em RAM e estourou o swap; o usuário parou a sessão. **Causa: ferramenta de checagem, não o packer** (que é streaming, pré-alloc ≤1 GiB/blob, nunca segurou o modelo). Sistema confirmado saudável depois (88 GiB livres). Disciplina adotada: toda leitura de arquivo grande via seek+window (≤64 KiB nos checkers; mmap no loader).

## 1. Garantia DeepSeek

- `git diff -U0 ds4_tp.c ds4_tp.h ds4.c | grep -E "^[+-].*(cuda_tp_ep|metal_graph_cuda|dist_session|deepseek4)"` → vazio.
- Em arquivos existentes nesta rodada: `ds4_qwen_pack.*` (loader novo), `Makefile` aditivo, docs. Nenhum default/gate/kernel; zero chamadores na execução.

## 2. O que foi feito

- **Pack real** (`/home/terminator/ai_models/Qwen3.8-Flash-Next/packs/`): `pack.r0`/`pack.r1`, 23.797.432.320 B cada (22,16 GiB), 144 entradas (gate/up/down × 48 camadas, 512 experts), alinhamento 64. Geração 57 s / 54 s; `--verify` FNV full OK (~20 s cada). Manifesto com origem multipart 78.869.128.864 B.
- **Byte-check contra GGUF** (janelas pequenas): gate L0/L23/L47 expert0 — `rank0[0,320)+rank1[320,640) == full` **True**; down L0/L47 e0 row0 — `180B+180B == 360B` **True**, pad zero **True**. Dois falsos negativos iniciais eram do checker (data_start por-tensor) e do L47 comparado contra a entrada UP — o packer estava correto; provado com needle `d40c246a…` em delta 0.
- **Ferramenta:** tabela de tipos completa (espelho do engine: Q4_K/IQ2_XS/etc.) + modo `--verify MANIFEST PACK`.
- **Loader runtime:** `ds4_qwen_pack_loader` (mmap PROT_READ + WILLNEED, `find(kind,layer)`, `entry(i)`, `expert_offset(i,expert)` com cheques). Ilha real: abre 22 GiB em **1 ms**, offsets exatos, rejeições corretas.
- **Ilha permanente:** `tests/test_qwen_pack_loader` PASS (writer sintético → open+verify → find/offset/round-trip → rank errado FAIL).

Arquivos: `ds4_qwen_pack.h/.c`, `tests/test_qwen_pack_loader.c`, `tools/qwen_tp_pack.c`, `Makefile`, `plan_qwen.md` §143.43–§143.44, `docs/AGENT.md`, este handoff.

## 3. Validação

- 6 ilhas PASS (loader/manifest/tool/heads/Q5/Q6); `test_qwen4exp_state` RC=0; objetos Vulkan OK; memória estável. Sem GPU/modelo em execução.

## 4. Próximos

Kernels TP-expert K=320 (selected M=1 → grouped) sobre o loader + ilhas dos 2 shards sem rede → par EP-controle → decisão P2. Depois P3 GDN-24 (particionador já pronto). Sem defaults novos; HC replicado (A6).
