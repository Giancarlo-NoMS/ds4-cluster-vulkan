# HANDOFF — 2026-09-14 — TP-integral P2.5: operador IQ4 kslice Wave32 + ilha 8/8 (DeepSeek intacto)

Status: **operador K-window selected M=1 pronto como veículo de ilha; produção e DeepSeek v4 TP-EP intactos.** Continua §143.44 (loader).

## 0. Garantia DeepSeek e escopo

- `git diff -U0 ds4_tp.c ds4_tp.h ds4.c | grep -E "^[+-].*(cuda_tp_ep|metal_graph_cuda|dist_session|deepseek4)"` → vazio.
- Tocados: shader novo + wrapper + decl + ilha + `vulkan/vk_setup.c` (fiação de extensão) + `Makefile` aditivo + docs. Nenhum default/gate/path de produção; kernel novo sem chamadores na execução.
- `make ds4` (config non-Vulkan) já estava quebrado antes da sessão (dump de debug anterior fora do guard); objetos Vulkan e ilhas verdes. Fora de escopo.

## 1. O que foi feito

- **Operador** `ds4_gpu_matmul_iq4_nl_f32_selected_kslice_tensor` (IQ4_NL×F32, janelas de blocos de 32, M=1 primeiro): grid 1 WG/linha, 1 cadeia de acumulação, `subgroupAdd` convergido.
- **Contrato window-local** (pesos sempre densos na janela; só ativação carrega k_off) + **strides em bytes** (linhas 192 B = 10,67 blocos: stride-por-bloco não as expressa).
- **Ilha `tests/test_iq4_kslice`** (molde Q6, fork por geometria): CPU-double, determinismo em redispatch, halves compactas c/ stride do pack vs CPU e vs full, janelas desiguais, out ímpar, cancellation, TP-half standalone, NaN/Inf. **PASS 8/8** (K=640 real incluso).

## 2. Achados (o valor principal da rodada)

1. **Wave64 silenciosamente pela metade neste RADV:** o primeiro kslice (espelho rows4 Wave64) falhou tudo; prova aritmética `-39936/-104 = 384/640`, K=512→metade, K=256→ok. NIR: `api_subgroup_size: 32`, zero `exec_hi`, embora `requiredSubgroupSize=64` pedido — e um probe trivial com o mesmo getter reporte 64. Conclusão: ACO recusa Wave64 nesta classe de shader por motivo próprio; lane-layouts Wave64 são inseguros aqui.
2. **Kernel redesenhado Wave32** (1 linha/wave de 32 threads): correto para qualquer subgroup ≥ 32 por construção — alinha ao invariante documentado do backend ("dispatch geometry assumes 32-lane subgroup").
3. **`VK_EXT_subgroup_size_control` nunca habilitada no device** apesar de declarada requerida (extensão ausente de `ext_names`, feature FALSE): fiação completada (detecção + require alto + feature TRUE). Comportamento da frota Wave32 inalterado (era o default efetivo); pipelines required-32 agora garantidos.
4. **Path nativo F32 (`DS4_QWEN_IQ4_NATIVE=1`, experimental opt-in) calcula meia cobertura nesta máquina — SUSPEITO, não mexido** (fora de escopo; non-default). Requer ilha própria antes de qualquer uso.
5. **Armadilhas de ilha registradas:** model-map é once-per-process (remap quebra); fork herda `g_failures` (reset no filho); halves com blocos ímpares precisam `[0,b)+[b,N)` com strides próprios; ativação por slot para nslots>1.

Arquivos: `vulkan/shaders/vk_matvec_iq4_nl_f32_selected_kslice_wave32.comp`, `ds4_vulkan.c`, `ds4_gpu.h`, `vulkan/vk_setup.c/.h`, `tests/test_iq4_kslice.c`, `Makefile`, `plan_qwen.md` §143.45, `docs/AGENT.md`, este handoff.

## 3. Validação

- 7 ilhas PASS (iq4-kslice/manifest/tool/loader/heads/Q5/Q6); `test_qwen4exp_state` RC=0; memória estável (88 GiB livres, sem picos).

## 4. Próximos

Grouped prefill do kslice (M>1) → A/B EP-controle no par (P2 decisão) → P3 GDN-24. Ilha nativa F32 pendente (confirmar meia cobertura). Sem defaults novos.
