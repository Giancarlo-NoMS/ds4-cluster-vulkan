# HANDOFF — 2026-09-14 — TP-integral P2.5 grouped prefill na ilha (DeepSeek intacto)

Status: **kslice validado também em M>1; 12/12 PASS; produção e DeepSeek v4 TP-EP intactos.** Continua §143.45 (operador + ilha M=1).

## 0. Garantia DeepSeek e escopo

- Só `tests/test_iq4_kslice.c` (ilha) + 2 linhas de docs; nenhum fonte de produção tocado nesta rodada.
- Memória estável (88 GiB livres, janelas pequenas / tensores de ilha).

## 1. O que foi feito

- Ilha parametrizada em `n_tok`: `flat = token*nslots+slot` (o kernel já suportava; grid `gy = n_tok*nslots`), ativação e `selected` por flat, referência CPU-double por (token,slot), escalas por flat.
- 4 geometrias agrupadas novas: (640,2560,ntok=5), (640,2560,nslots=2,ntok=3), (128,256,nslots=2,ntok=4), (64,64,ntok=17).
- Corrigido de passagem: args `model_size` obsoletos (`wb+2*cb`) unificados em `mapb` em todos os dispatches da ilha.

## 2. Validação

- `test_iq4_kslice` 12/12 PASS (8 M=1 + 4 grouped); demais ilhas (pack-loader/manifest/tool/heads/Q5/Q6) PASS; `test_qwen4exp_state` RC=0.

## 3. Próximos

A/B EP-controle no par (cluster via `ssh root@10.10.10.2` se preciso) para a decisão P2 (ganho incremental do TP-expert vs EP sob mesmo denso); depois P3 GDN-24. Sem defaults novos.
