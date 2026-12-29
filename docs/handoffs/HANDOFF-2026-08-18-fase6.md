# HANDOFF — Sessão 2026-08-18 (fase 6): F1–F5 do audit RDMA implementados e validados no par; F6 fechado por perfil; docs organizadas em docs/

> **Estado final:** o caminho RDMA do par ficou **mais rápido que o TCP em
> toda a distribuição** (audit `17-rdma-rc-vs-tcp-ineficiencias` F1-F5
> implementados): **sync de status eliminado no sucesso (0 RTT)**, 602
> gates `sync=0`, 0 falhas, tokens **8/8 == solo**, geração **11.33 t/s**
> (~1.4× solo). **F6 fechado por evidência** (perfil por token:
> GPU-bound; candidatos de serialização são dead-ends estruturais). Docs
> consolidadas em `docs/`.

---

## 1. O que esta sessão fez

| Item | Estado |
|---|---|
| **F1-F5** do `AUDIT-2026-08-17-rdma-rc-vs-tcp-ineficiencias` | Implementados em `ds4_tp.c` + `ds4_vulkan.c` (proto **v8**). Detalhes em `docs/resolutions/RESOLUTION-2026-08-17-rdma-rc-vs-tcp-ineficiencias.md` |
| F1 piggyback/abort (0 RTT) | round OK em RC = **zero bytes TCP**; falha = byte ABORT + sync 4-msg + fallback |
| F2 sync 1-RTT (UC) | colapso echo/ack só quando ambos os rounds OK |
| F3 fast-path de socket | send/recv `MSG_DONTWAIT` primeiro, poll só em EAGAIN |
| F4 cache de getenv | `GATE_TRACE/PROFILE` + timeouts cacheados (era por-gate) |
| F5 instrumentação | trace `row gate … round=%.3fms sync=%.3fms` (decompõe como os big gates) |
| **RC default (2026-08-18)** | o EINVAL de 14/08 era retry-attrs na RTR (corrigido 17/08, policy na RTS) e o RC foi validado no par ⇒ **RC agora é o default** quando `--transport rdma`. UC legado via `DS4_TP_RDMA_UC=1` (ou `DS4_TP_RDMA_RC=0`). Commands do par ficam sem o env |
| **Validação local** | `test_vk_tp` (RC/UC, full, hook assimétrico, legado), `test_tp_rdma_bulk`, `test_tp_decode_gates`, `test_tp_arrival_slots`, parity **1793/0** |
| **Validação no par** (2026-08-18) | 602 gates: `sync=0.000ms` nos DOIS lados, 0 fallback; leader round média **42.6 µs**, worker **143.5 µs**; EUDMA agora **abaixo do TCP em todos os percentis**; tokens **8/8 == solo** (drift médio ~2e-3); geração **11.33 t/s** |
| **F6 fechado por perfil** | `AUDIT-2026-08-18-fase6-perfil-token.md`: encode 0.7% / execute 98% (GPU-bound); fusão de gates e overlap são impossíveis pelos dados (dependência `A_attn→combine→A_ffn→combine`, FFN não-linear); split ~irrelevante (+1.5%); 1.5× real = nó líder igual ao worker |
| Docs | TODOS os `.md` de desenvolvimento + logs consolidados em **`docs/`** (ver §4) |

## 2. Binários validados (par usa os MESMOS md5)

```
ds4  = 7e9a0ad2b9cae2e30405b85c2fe34ab3   (make vulkan-shaders && make vulkan)
ds4-server / ds4-bench = da mesma build
harness /tmp/logits_dump = db382fb813e03cffffe192ccb84acf38
```

⚠ **Cuidado de build desta sessão (NÃO repetir):** reconstruir os `.o`
com `make -B … VULKAN_CFLAGS=…` **quebra a build** — as regras usam
`$(CFLAGS)`, não `VULKAN_CFLAGS` (o `ds4.o` perdia `-DDS4_VULKAN_BUILD`,
o check `vulkan_like_cuda` do TP bind falhava em "requires the Metal or
Vulkan backend"). Usar sempre `make vulkan-shaders && make vulkan`.

## 3. Comandos do par (modo CLI interativo — "conversar com o modelo")

**Worker (10.10.10.2), SEMPRE com log em ~ (não /tmp). RC é default — sem env:**
```bash
cd ~/ds4 && rm -f ~/worker.log && \
nohup ./ds4 --cuda --role worker --tensor-parallel \
  --coordinator 10.10.10.1 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 60 -m ds4flash.gguf -c 512 > ~/worker.log 2>&1 &
```
**Líder (esta máquina), CLI interativo (rodar em foreground):**
```bash
cd /home/terminator/ds4 && \
./ds4 --cuda --role coordinator --tensor-parallel \
  --listen 0.0.0.0 50052 \
  --transport rdma --rdma-device rocep1s0f0 --rdma-gid-index 4 \
  --tp-expert-percent 60 -m ds4flash.gguf -c 512
```
- Sem `-p`/`-n` → entra no REPL interativo (digita o prompt, modelo responde).
- RC é o default; UC legado (Thunderbolt) via `DS4_TP_RDMA_UC=1` (ou `DS4_TP_RDMA_RC=0`); `DS4_TP_RDMA_RC=1` continua aceito.
- `--tp-expert-percent 60` deve concordar nos dois lados.
- Teste rápido one-shot: acrescentar `-p "Hello there" -n 8 --seed 42`.
- Memória: antes de cada run pesado, `free -g` ≥ 86-88 livres; one run por vez.

## 4. Organização de docs (nova)

- **`docs/`** = índice (`docs/README.md`) + `plan.md`, `plan_ot.md`,
  `AGENT.md`, `CONTRIBUTING.md`, `QA_BEFORE_RELEASES.md`, `STRIXHALO.md`,
  `MODEL_CARD.md`, PDFs de referência.
- `docs/audits/` (18), `docs/handoffs/` (7), `docs/measurements/`,
  `docs/resolutions/`, `docs/studies/`, `docs/logs/` (LOGS-2NODE-*).
- Raiz do projeto: só `README.md` + `LICENSE` + código.
- `log/` (raiz) continua sendo o diretório **vivo** de runtime (referenciado
  pelos comandos de evidência dos audits).

## 5. Pendências (curtas)

1. `~/worker.log` do par para arquivo (opcional — já pareado na análise).
2. Se quiser squeeze: A/B split 54/46 (~1.5%, configuração; o fit gate do
   worker protege a RAM). Decisão: não justifica run agora.
3. O 1.5× real exige nó líder igual ao worker (upgrade 96 GB) — sem código
   a fazer no transporte/maquinário (fechado por evidência).
