# DeepSeek Q4_K M=1 Q8_K packed/DP4 — CONCLUÍDO e PROMOVIDO (2026-10-08)

Primeiro ler `docs/handoffs/RESUME.md`, executar `scripts/pi-resume.sh`,
ler `docs/AGENT.md` e o
[HANDOFF-2026-10-08-deepseek-q4k-m1-q8k.md](HANDOFF-2026-10-08-deepseek-q4k-m1-q8k.md).

Os passos deste prompt foram executados: a fila de performance ABBA
fechou 6/6 OK com **geração 1.51 → 6.29 t/s (4.17×)** e prefill neutro, o
M1 Q8_K foi **promovido a default** (kill switch
`DS4_VK_MOE_Q4K_M1_Q8K=0`) no binário `f4e15a68a04d4ec4` L+W, paridade
pós-promoção 62/0 (M1) e 37/0 (kill switch) no líder e no worker, e o
aceite E2E sem env/kill switch deu 6.27/1.50 t/s (2/2 OK, zero ring
resets).  Detalhes, hashes e artefatos no handoff.

Próximo passo: escolher a campanha seguinte do
[AUDIT-2026-10-07](../audits/AUDIT-2026-10-07-finais-performance-readonly.md)
§8 com o usuário — candidatas #2 (Qwen Q8 batch expert-major T4) e #3
(GDN/QSA por heads 50/50).  Não retomar filas antigas PENDING do
`pi-resume`; rodar sempre por fila destacada, Xorg, admissão real,
guard 82 GiB/5000 MiB e drenagem dos dois ranks.  Nada commitado.
