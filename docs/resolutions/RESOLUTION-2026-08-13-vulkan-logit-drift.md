# Resolução — Drift de logits CPU↔GPU e gate dos test-vectors — 2026-08-13

> Resolução da auditoria `AUDIT-2026-08-13-vulkan-logit-drift.md` (bug
> real, reproduzido e explicado lá). Decisão de projeto: **opção 3 da
> auditoria** — formalizar o gate tolerante (local-golden) como o gate de
> drift dos backends GPU e documentar o gate oficial (argmax exato vs API)
> como gate de referência CPU/API, informativo em GPU. Custo de
> performance: **zero** (nenhum kernel muda).

---

## 1. Veredito

- O bug é real: o backend Vulkan falha `short_code_completion` do gate
  oficial pre-0731 (`c`→`C` no step 1) enquanto o CPU passa.
- A causa não é um kernel com fórmula errada nem regressão de fase: é a
  **composição** de matemática GPU≠CPU na cadeia que escreve o cache KV
  com a **fronteira de arredondamento do FP8 (E4M3)**, que converte
  diferenças sub-tolerância em flips permanentes de 1 ULP, realimentados
  pela atenção ao longo das 43 camadas.
- **O problema NÃO é específico do Vulkan: o backend Metal (Apple), que é
  o blueprint, tem a mesma classe de drift** (§3). Por isso, perseguir
  paridade exata de token no Vulkan seria perseguir algo que nem o backend
  de referência garante.
- Decisão: **aceitar o drift documentado e trocar o gate** (opção 3).
  A opção 1 (cadeia KV bit-exata) foi avaliada e **rejeitada** (§4): custa
  performance na cadeia KV (~14% do tempo do token) e **não garante**
  paridade de token, porque a fonte dominante do drift não é a ordem de
  redução — é a diferença de matemática do matvec/norm (§2), que a opção 1
  nem endereça.

---

## 2. Mecanismo refinado (correção do §2.2 da auditoria)

A auditoria atribuiu o drift à "ordem de redução fp32 diferente do CPU".
A investigação desta resolução encontrou **duas diferenças de matemática
maiores que a ordem de redução**, ambas compartilhadas por Metal e Vulkan:

| Op da cadeia KV | Referência CPU (`ds4.c`) | Metal | Vulkan |
|---|---|---|---|
| qkv matvec (Q8_0) | **quantiza a ativação** para Q8_0 (`quantize_q8_0_activation`: scale f32 = amax/127, `lrintf` RNE), dot **int32 exato** por bloco, acumula `acc += f16(d)·xscale·(float)dot` **sequencial por bloco** | ativação **f32 crua**, dot f32 de 8 valores/lane, `sumf += sumq·d` por lane + **`simd_sum` (árvore)** | idêntico ao Metal (`subgroupAdd`) |
| qkv rms_norm | soma de x² **sequencial em double** (`rms_norm_weight`: `double ss`) | **f32** + `simd_sum` em árvore | f32 + `subgroupAdd`/shared em árvore |
| rope YaRN | elementwise (exp2/log2) | elementwise | elementwise (paridade 1e-6) |
| quantize E4M3 | busca binária no grid | mesmo algoritmo | mesmo algoritmo (bit-acurado, harness 1e-6) |

Consequências:

1. **A fonte dominante do drift pré-quantização é a quantização da
   ativação** (CPU) vs f32 cru (GPU): erro ~0.1–0.4% relativo por valor
   (`scale = amax/127` com `lrintf` — a grade Q8_0 tem passo ~0.8% do
   máximo). É uma diferença **de fórmula**, não de ordem.
2. A segunda fonte é o **rms_norm em double (CPU) vs f32 em árvore (GPU)**:
   ~1e-4 relativo em n=4096.
3. A ordem de redução (árvore vs sequencial) contribui ~1e-5..1e-4 — a
   menor das três.
4. O harness de paridade (`tests/test_vulkan_parity`, 1577/1577) valida o
   GPU contra um oráculo **f32 cru** (`dot_q8_0_row_ref`), não contra o
   caminho quantizado do engine — por isso ele passa e o gate de token
   exato falha. O harness mede a op isolada; o gate oficial mede a
   composição de 43 camadas com o cache FP8 no meio.

Todas as três fontes são **idênticas em Metal e Vulkan** (o port Vulkan é
mecânico, mesma geometria, mesmas precisões — `vk_matvec_q8_0.comp` é o
espelho de `kernel_mul_mv_q8_0_f32_impl`, `vk_qkv_rms_norm.comp` espelha o
norm f32 do Metal). A única diferença é a **árvore exata** da redução
(`simd_sum` da Apple vs `subgroupAdd` do RADV, wave32/64), que muda o
*padrão* dos flips, não a magnitude (~0.3–2.5 logits de drift).

---

## 3. O Metal tem o mesmo problema? — SIM

Evidências:

1. `ds4_metal.m` roteia o matvec Q8_0 do qkv para
   `kernel_mul_mv_q8_0_f32` (`metal/dense.metal`), que lê `src1` como
   `device const float *` — **ativação f32 crua**, igual ao Vulkan, e
   reduz com `simd_sum` (árvore). O CPU do engine quantiza a ativação e
   acumula sequencial — diferença de fórmula idêntica à do Vulkan.
2. `metal/norm.metal` (`kernel_rms_norm_fuse_impl`) acumula `float sumf`
   com `simd_sum` — f32 em árvore, não double sequencial como o CPU.
3. O quantize E4M3 do Metal (`metal/dsv4_kv.metal`) usa o mesmo algoritmo
   de busca binária — bit-acurado vs CPU dado o mesmo input, como o
   Vulkan.
4. O próprio projeto reconhece o drift de backend vs API desde maio/2026:
   o gate **local-golden** foi criado exatamente para "catch substantial
   backend drift that can keep the same greedy token while damaging the
   logits distribution" (`17502b9`), e o README dos test-vectors separa
   `official.vec` (API) de `local-golden.vec` (GGUF local).

Conclusão: o Metal passa (ou passou) casos do gate oficial em hardware
Apple por **casualidade do padrão de flips** (árvores de redução
diferentes, checkpoint/caso específico), não por uma diferença
fundamental. Não há como garantir argmax exato vs API em nenhum backend
GPU sem replicar a matemática quantizada+double do CPU na cadeia inteira
— e mesmo assim sobraria o drift do hidden state (softmax da atenção,
outras projeções), então a garantia continuaria não existindo.

---

## 4. Por que a opção 1 (cadeia KV bit-exata) foi rejeitada

A auditoria estimou o custo da opção 1 como "mensurável mas pequeno".
A análise desta resolução mostra que o custo real é maior e o benefício
não é o prometido:

- **A fonte dominante não é a ordem de redução.** A opção 1 da auditoria
  ("acumular na ordem sequencial do CPU — lane 0 sequencial com prefetch")
  ataca só a terceira fonte (árvore vs sequencial, ~1e-5). Para bit-exato
  de verdade seria preciso também:
  - replicar a **quantização Q8_0 da ativação** no GPU (passo extra de
    leitura+escrita de x, ~12 KB/token/camada) e o dot int-exato com
    acumulação `acc += f16(d)·xscale·(float)dot` em ordem de bloco
    (cadeia sequencial de 128 adds para in_dim=4096 por linha);
  - replicar o **rms_norm em double sequencial** (4096 adds double
    dependentes por linha — inviável em RDNA3, fp64 a 1/16 da taxa, e a
    cadeia não é escondível com occupancy para 1 token).
- **Não garante o gate.** Mesmo com a cadeia KV bit-exata, o input do qkv
  (hidden state) continua driftando (softmax da atenção, outras projeções,
  reduções em árvore) → flips residuais ~1e-5/camada → drift residual
  estimado 0.01–0.05 logit. O caso que falha tem margem de 0.49 no token
  decisivo: continuaria podendo flipar. A própria auditoria diz "não
  garante zero".
- **Custo de performance**: cadeia KV ≈ 14% do tempo do token
  (q_path 21.6 ms de 166.8 ms eager na medição da fase 5); os dots
  sequenciais + a quantização extra custariam uma fração real desse tempo
  — contraria o requisito de custo zero.

A opção 2 (bit-exato em tudo) é impraticável (MoE/attn são o grosso do
tempo). A opção 4 (mudar o oráculo CPU para uma ordem canônica comum)
arrisca quebrar a paridade CPU→API que hoje existe (o CPU passa o gate
oficial) — o oráculo é o que valida o modelo, não o backend.

---

## 5. Política de gates formalizada

| Gate | Fixture | Critério | Quem garante | Status no Vulkan |
|---|---|---|---|---|
| `--logprob-vectors` (oficial) | `official.vec` (API DeepSeek) | **argmax exato** por step + top-20 presentes + delta logprob ≤ 4.0 | Referência **CPU** do engine e API | **Informativo** (pode flipar tokens de margem estreita por drift documentado de cache FP8; falha não é regressão de backend) |
| `--local-golden-vectors` (drift) | `local-golden.vec` (GGUF local) | top1 exato, top5_overlap ≥ 4, top20_overlap ≥ 15, top64_overlap ≥ 40, top20_max_abs ≤ 8.0 | Qualquer backend | **Gate de drift dos backends GPU** (pre-0731: caso `long_story_4096`, margem top1 = 36.5 vs 18.6 — imune ao drift medido de 0.3–2.5) |

Notas:

- O fixture pre-0731 do box (modelo sem data, `ds4flash.gguf`) usa
  `tests/test-vectors/flash-pre-0731/`; o modelo 0731 usa
  `flash-0731/`. Cruzar checkpoints invalida o teste.
- O harness sintético `tests/test_vulkan_parity` (1577/1577) continua
  sendo o gate **por op** (tolerância 5e-4/2e-3): ele garante que nenhum
  kernel individual regride. O local-golden garante que a composição não
  deriva além do tolerável.
- Se no futuro a paridade CPU↔GPU token-a-token for meta de produto, o
  caminho é a opção 4 (ordem canônica comum CPU/GPU), nunca a opção 1 —
  e ela exige aceitar o risco de tocar o oráculo.

---

## 6. Itens implementados nesta resolução

1. `RESOLUTION-2026-08-13-vulkan-logit-drift.md` (este documento).
2. `AUDIT-2026-08-13-vulkan-logit-drift.md` — seção de resolução
   apensada (§8).
3. `tests/test-vectors/README.md` — política de gates por backend.
4. `QA_BEFORE_RELEASES.md` — gate oficial informativo em GPU; gate de
   drift = local-golden.
5. `tests/ds4_test.c` — ao falhar o gate oficial, imprime nota única
   apontando para a política (local-golden como gate de drift).
6. `plan.md` — status + §7.8 com a resolução.

Nenhum kernel, shader ou caminho de performance foi alterado. Verificação:
harness de paridade 1577/1577 (sem modelo) verde após as mudanças.
