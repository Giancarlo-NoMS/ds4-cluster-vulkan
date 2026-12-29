# Worker hang #2 (2026-09-20 ~11:20 leader time)

A célula EP `s10-auto-8k128` falhou com `Qwen TP-EP routed batch exchange
failed at layer 0 (rows=64)` / `worker failed during prefill sync` e o
worker ficou inacessível (connection refused).  Mesma classe do hard-hang
documentado em 2026-09-19/20: sem linhas de falha no kernel.

Capturado antes de qualquer teste no boot novo:
- `journal-prev-boot-kernel.log` (journalctl -b -1 -k)
- `journal-prev-boot-full.log` (journalctl -b -1) — última entrada
  11:16:54 (sessão SSH do líder); nenhuma linha amdgpu/mlx5/OOM/panic/EIO.
