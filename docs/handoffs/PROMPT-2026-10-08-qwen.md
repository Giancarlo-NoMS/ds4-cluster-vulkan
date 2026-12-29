# Retomada — Qwen do audit §8: #2 e #5 fechados; próximo #3 GDN/QSA por heads (2026-10-08)

Primeiro ler `docs/handoffs/RESUME.md`, executar `scripts/pi-resume.sh`,
ler `docs/AGENT.md`, o
[HANDOFF-2026-10-08-qwen-moe-t4.md](HANDOFF-2026-10-08-qwen-moe-t4.md) e o
[PLAN-2026-10-08-qwen-heads-split.md](PLAN-2026-10-08-qwen-heads-split.md).

Estado: **#2 T4 PROMOVIDO** (default ON, bit-exato E2E, prefill
11.93–12.15 → 14.33 t/s, binário `f4ae51b903974bc8` L+W) e **#5 PLE
medido e fechado sem ganho** (reader escondido; ≤0,5% E2E).  O perfil
pós-T4 mostra **GDN+QSA = 1409,6 ms/M64 no worker (31,8%)** e 372,6 no
líder — o maior alvo restante.

Próxima campanha: **#3 GDN/QSA por heads 50/50**, seguindo o plano:
1. contrato Q8_0 do split (row-split das projeções + `ssm_out` K-slice),
   sem reusar cegamente os knobs Q5_K/Q6_K×Q8_K;
2. GDN 36 camadas: QKV/control/recurrence com estado local + gate
   ATTENTION por camada antes do HC (HC segue replicado);
3. QSA 12 camadas: 12/24 query heads, 1/2 KV heads, indexer global;
4. protótipo de mecanismo + paridade antes de integrar; A/B E2E só com
   a flake de digest controlada (same-arm, por camada).

Alternativa menor se o #3 não avançar: **#6 router F32 token-tile**
(50–90 ms/M64 L), sensível a ties/digest.

Regras: fila destacada, Xorg, admissão real, guard 82 GiB/5000 MiB,
drenagem dos dois ranks, split 50/50, bit-exatidão quando possível,
nada commitado sem pedido.
