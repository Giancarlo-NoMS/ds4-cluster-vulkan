# HANDOFF — 2026-09-14 — TP-integral P0 referência build 0e097ca1 (DeepSeek intacto)

Status: **controle single-node + par base reproduzidos no build atual; DeepSeek intacto (rodada só-medicao, nenhum fonte mudado).**

## 0. Garantia DeepSeek e protocolo

- Nenhum arquivo-fonte alterado nesta rodada (só rebuild+link do `ds4` Vulkan, docs e artefatos).
- Snapshot pré-voo (`vk-session-snapshot.sh`), backup dos binários antes do sync (`ds4.33e71895.bak` líder, `ds4.c3638167.bak` worker), binários idênticos `0e097ca1` nos 2 ranks (verificado por sha256), manifests por run, dmesg pós-run limpo (só UFW), sem processos concorrentes, memória folgada (88/44 GiB livres).

## 1. Medições (story2k ≈2012 tok, c4096, n32, greedy, seed 42)

| Run | Binário | Prefill t/s | Geração t/s | SHA stdout |
|---|---|---:|---:|---|
| `v19-single-r1` (integral-p0/) | 0e097ca1 | 52,42 | 15,11 | `02139cf8…` (125 B) |
| `v19-base-story2k-r1` (par EP, all-fast 64/4, rdma) | 0e097ca1 ×2 | 47,91 | 14,93 | `956b2bb2…` |

Leitura: ambas as trajetórias históricas reproduzidas (v17 52,51/15,20 e v18 53,04/15,48 single; v18 par 48,05/14,94). **Sem regressão da fiação subgroup-control** (single e par). Zero erros/desync no par.

## 2. Manifesto

3 partes GGUF (bytes+sha256) + total 78.869.128.864 B + config efetiva; `tpenv=` carrega os forwards (fast rows/ring chegam via TPENV do harness, não pelo env do wrapper — ler as duas linhas). Detalhe registrado para não confundir `effective_fast_rows=16` do wrapper com o 64 negociado.

## 3. Próximos

Isto é o **controle**, não a decisão: a matriz causal 5× intercalada fica para a véspera da P2 (o path TP-expert ainda aborta em bind — a integração no engine precede qualquer A/B EP-vs-TP). Depois P3 GDN-24.
