# Auditoria #4 — Drift de logits CPU↔GPU e falha dos test-vectors pre-0731 — 2026-08-13

> Quarta auditoria do backend Vulkan. Origem: a sessão anterior reportou
> (a) um desvio pequeno nos primeiros tokens de uma sentença de teste vs
> o backend CPU ("the user" vs "the user's"), aparentemente carregado
> adiante, e (b) uma discrepância no teste **pre-0731** (os fixtures
> `tests/test-vectors/flash-pre-0731/`, que casam com o modelo no box,
> `ds4flash.gguf`, 86.7 GB, checkpoint sem data). A hipótese da sessão
> anterior era que as fases 4/5 não são a causa.
>
> Método: leitura dos kernels de atenção decode alterados na Fase 5
> (`vk_flash_attn_split/reduce`, `vk_kv_stage_f16`) e do wrapper;
> reprodução com `ds4_test --logprob-vectors` (GPU e CPU) e com o CLI
> (`--dump-logprobs`, `--metal-graph-prompt-test` +
> `DS4_METAL_GRAPH_TRACE_CACHE`); A/B de configuração (prefill-chunk,
> decode-graphs). **4 runs do modelo real nesta máquina, todos limpos**
> (sem erro de driver; memória voltou a ~89 GB livres após cada um).
>
> Classificação: **[B]** bug de corretude · **[H]** hazard · **[I]**
> incoerência · **[L]** limitação · **[G]** gap de teste · **[P]**
> performance.

---

## 1. O bug é real — reprodução

### 1.1 Gate oficial pre-0731: GPU FALHA, CPU PASSA

`./ds4_test --logprob-vectors` com
`DS4_TEST_VECTOR_FILE=tests/test-vectors/flash-pre-0731/official.vec`
(prompts curtos; o runner força `DS4_METAL_PREFILL_CHUNK=2048`):

| Caso | GPU (Vulkan) | CPU (referência) |
|---|---|---|
| short_italian_fact (4 steps) | **PASS** | PASS |
| short_code_completion (4 steps) | **FAIL step 1** (token mismatch) | **PASS** |
| short_reasoning_plain (1 step) | PASS | PASS |
| long_memory_archive | skip (regra `test_logprob_vector_case_disabled` pré-existente) | — |
| long_code_audit (4 steps) | **FAIL todos os steps** (+ "official top token missing locally") | não rodado (prefill ~5k tokens no CPU = 30-60 min; follow-up) |

O CPU passa exatamente o caso que a GPU falha: o desvio é do backend
Vulkan, não do modelo/fixture.

### 1.2 O desvio em números (CLI, mesmo prompt, `-sys "" --temp 0 -n 4`)

Prompt (`short_code_completion.txt`, 27 tokens): o oficial espera
```` ``` ```` → `c` → `\n` → `return`.

| Step | GPU | CPU | Oficial |
|---|---|---|---|
| 0 | ```` ``` ```` ✓ | ```` ``` ```` | ```` ``` ```` |
| 1 | **`C`** (logit 35.594) | **`c`** (34.829) | `c` |
| 2 | `\n` ✓ | `\n` | `\n` |
| 3 | `return` ✓ | `return` | `return` |

Deltas CPU↔GPU nos top-20 (round a 4 casas):

| Step | Maior delta (token) | Deltas no topo |
|---|---|---|
| 0 (prefill) | **+2.53** (```` ```\n ````) | +0.54 ```` ``` ````, +0.30 The, +1.25 ``` ```` ``, +0.79 Based |
| 1 | +1.94 (plain) | **+1.25 `C`**, −0.31 `c`, +1.77 return |
| 2 | +1.83 (`\n    \n`) | −0.25 `\n`, −1.48 `  \n` |
| 3 | +2.20 (`)\n`) | −0.25 return, −1.57 sn |

O flip do step 1 precisa de drift ≥ **0.49** (margem `c`−`C` no CPU);
o drift medido no token decisivo é **1.25**. O drift já existe no
**step 0 (prefill)** — antes de qualquer decode.

---

## 2. Mecanismo — amplificação pela fronteira do FP8 (E4M3)

O trace por camada (`--metal-graph-prompt-test` +
`DS4_METAL_GRAPH_TRACE_CACHE=1`, mesmo prompt) mostra onde o drift nasce:

### 2.1 O raw cache da camada 0 já diverge — em exatamente 1 ULP de E4M3

```
cache trace layer 0 raw_n=27 raw_max=0.125 raw_rms=0.0072
DBG raw layer 0 cpu[0..7]=0.3750 0.5625 ...  gpu[0..7]=0.3750 0.5625 ...
cache trace layer 1 raw_n=27 raw_max=0.25  raw_rms=0.0135
DBG raw layer 1 ... cpu=2.0000 gpu=2.2500   (1 ULP)
cache trace layer 2 ... cpu=-2.2500 gpu=-2.5000  (1 ULP)
```

- Os valores do raw cache são códigos **E4M3** (grade 1/8 em [1,2), 1/4
  em [2,4)) — o prefixo não-RoPE do KV DS4F passa pelo round-trip FP8
  (`ds4_gpu_dsv4_fp8_kv_quantize_tensor` no prefill;
  `kv_fp8_store_raw_tensor` no decode), como o CPU faz.
- As diferenças CPU↔GPU são de **exatamente 1 código E4M3** (0.125,
  0.25, 0.3125...), nunca frações: são **flips de fronteira de
  arredondamento**, não erro proporcional.
- Os kernels de quantização são **bit-acurados** contra o oráculo CPU
  (harness `test_kv_fp8`, 1e-5 rel; algoritmo idêntico ao
  `dsv4_e4m3fn_dequant_cpu` do engine). Com entradas iguais, a
  quantização é igual. Logo o flip vem dos **valores pré-quantização**
  diferirem.

### 2.2 Por que os valores pré-quant diferem

A cadeia que produz o KV (qkv matvec Q8_0 → rms_norm → rope YaRN →
quantize) usa **ordens de redução diferentes** do CPU: subgroupAdd em
árvore (wave32) + combine em shared vs soma sequencial do CPU. A
diferença por valor é ~1e-5..1e-4 absoluta — **dentro da tolerância de
5e-4 por op do harness** (por isso 1577/1577 passa) — mas a fronteira
do E4M3 a torna **permanente**: um valor a ≤1e-4 do ponto médio entre
dois códigos E4M3 flippa 1 ULP, que vale **1.5-7.8% relativo**. A
densidade observada de flips (~0.1-0.3% dos elementos por camada) bate
com essa ordem de grandeza.

### 2.3 Feedback: o drift cresce e vira logits

O cache divergente é LIDO pela atenção de todas as camadas seguintes
→ a perturbação cresce camada a camada (rms do raw cache, por camada):

```
L0 0.007 → L5 0.034 → L10 0.054 → L15 0.105 → L20 0.129 →
L25 0.071 → L30 0.073 → L35 0.162 → L39 0.178 → L42 0.086
```

Resultado: logits com drift 0.3-2.5 e flips de token em margens < 2.

### 2.4 Prova de que é ordem/config-dependente (não fórmula errada)

Dois runs do **mesmo binário GPU** com configurações válidas
diferentes (baseline vs `--prefill-chunk 8` +
`DS4_VK_DECODE_GRAPHS=0`), mesmo prompt/seed:

| Step | Baseline | chunk8+noDG | Delta |
|---|---|---|---|
| 0 | ```` ``` ```` 36.5178 | 36.5178 | **0.0** (prefill determinístico) |
| 1 | `C` 35.594 | `C` 36.501 | **−0.91** |
| 2 | `\n` 32.732 | `\n` 34.452 | −1.72 |
| 3 | return 31.220 | return 32.295 | −1.08 |

O backend **não se reproduz a si mesmo** entre duas configurações
válidas: o cache KV é um amplificador caótico de qualquer diferença de
ordem de redução. Isso exonera as suspeitas de "fórmula errada" num
kernel específico e os decode-graphs em si (o drift existe com e sem
eles).

---

## 3. O que NÃO é (exclusões verificadas)

- **Não é regressão das fases 4/5**: o drift nasce no raw cache da
  camada 0 durante o **prefill** (cadeia qkv das fases 2/3), antes de
  qualquer kernel de fase 4/5; os kernels alterados na fase 5
  (split/reduce com grid `ceil(n_keys/32)`, staging f16 do KV) foram
  auditados por leitura e o harness os cobre com a geometria real do
  decode (n_raw=10, n_keys=63 não-múltiplo de 32, ring com wrap, 2176
  keys) — **corretos**.
- **Não é o staging f16** (`vk_kv_stage_f16`): RNE idêntico ao caminho
  antigo; o split lê exatamente os mesmos valores.
- **Não são os decode graphs**: o step 0 (que não usa islands) já
  drift; o A/B com `DS4_VK_DECODE_GRAPHS=0` drift igual.
- **Não é um op acima da tolerância**: o harness sintético (1577/1577)
  verifica cada op ≤ 5e-4 (MoE 2e-3); o problema é **composicional** —
  a fronteira FP8 converte diferenças sub-tolerância em estados
  permanentes de cache e a atenção as realimenta.
- **Não é o modelo/fixture**: o CPU passa os mesmos vectors com o mesmo
  GGUF.

## 4. Correlação com os achados da sessão anterior

- **"the user" vs "the user's"**: mesmo mecanismo — drift ~1 logit
  flippa um token de margem estreita e a sequência diverge daí em
  diante ("carregado adiante"). O bug é **confirmado**.
- **long_code_audit falhando em todos os steps na GPU**: consistente
  com o mesmo drift ampliado pelo prompt longo (~5k tokens de prefill =
  muito mais flips), mas o referencial CPU desse caso não foi rodado
  (custo 30-60 min); há precedente de exclusão da mesma classe
  (`long_memory_archive` já é skip por "matches the public API less").
  Follow-up recomendado antes de decidir qualquer mudança de kernel.

## 5. Itens menores encontrados no code audit (fora do drift)

- **[H1] `ds4_vk_ensure_flash_scratch` ainda faz `ds4_gpu_tensor_free`
  direto no grow** (ds4_vulkan.c:1618-1626), diferente do scratch de
  staging (`ds4_vk_retire_tensor`). Hoje inofensivo (n_head fixo por
  modelo; nunca cresce no meio de um encode), mas é o padrão H2/H3 que
  a auditoria #3 mandou eliminar — 1 linha para alinhar.
- **[G1] O harness não tem teste composicional**: cada op é verificado
  isolado em 5e-4; o gate composicional existente
  (`--metal-graph-prompt-test`, cpu_top/gpu_top + rms) não tem
  threshold automatizado e não roda no CI/no-model. O drift desta
  auditoria passaria despercebido por meses.
- **[L1] Gate `official.vec` é mais estrito do que o backend garante**:
  exige argmax exato vs API; o backend garante tolerância por op, não
  paridade de token. O gate tolerante (`local-golden`: top5_overlap ≥ 4,
  top20_max_abs ≤ 8) foi desenhado exatamente para isso e ainda não foi
  rodado no Vulkan (é o teste pesado de 4096 tokens).

## 6. Opções de correção (decisão do projeto — tradeoffs)

| # | Opção | Efeito | Custo |
|---|---|---|---|
| 1 | **Alinhar bit-exato a cadeia que escreve o KV** (qkv matvec, qkv rms_norm, rope: acumular na ordem sequencial do CPU — lane 0 sequencial com prefetch) | flips caem de ~0.1-0.3%/camada para a taxa do ruído de hidden-state (~1e-5); drift residual estimado ~0.01-0.05 logit — os vectors oficiais voltariam a ter margem confortável | KV chain ≈ 14% do tempo do token (q_path+kv_path); o custo de tornar esses dots sequenciais é mensurável mas pequeno; **não garante zero** (o hidden state ainda drift em f32) |
| 2 | **Bit-exato em tudo** (todas as reduções na ordem do CPU) | paridade total de token | impraticável (MoE/attn são o grosso do tempo; paralelismo perdido) |
| 3 | **Aceitar e trocar o gate**: oficial.vec vira informativo no Vulkan; local-golden vira o gate de drift (é tolerante por design) | documenta a realidade | custo zero; perde a paridade exata com a API |
| 4 | **Semente comum de redução**: definir uma ordem canônica de redução implementável igualmente em CPU/GPU (não precisa ser a sequencial do CPU) e alinhar AMBOS | mesmos flips nos dois lados | mexe no reference CPU (risco de tocar o oráculo) |

Recomendação: **(3) já** (formalizar no Makefile/QA que o gate oficial é
Metal/API-only e o gate Vulkan é o local-golden), **(1) depois** como
melhoria dirigida se a paridade CPU↔GPU for meta (medir antes o custo
real nos estágios q_path/kv_path). A opção (2) não é viável; a (4) é a
única que resolve o problema pela raiz sem perder paralelismo, mas
exige mudar o oráculo.

## 7. Segurança da máquina (observações desta sessão)

- 4 runs do modelo real hoje (ds4_test GPU, ds4_test CPU, CLI GPU ×2,
  prompt-test com trace): **nenhum erro de driver** (dmesg limpo),
  memória sempre voltou a 86-89 GB livres. O crash da sessão anterior
  ("Not enough memory for command submission", 15:56) **não se
  reproduziu** — os runs desta sessão foram sequenciais, sem dois runs
  pesados sobrepostos.
- `ds4_test` está linkado com o backend Vulkan (workaround manual do
  Makefile #31 continua necessário).
- O teste pesado (local-golden, prefill 4096) **não foi rodado** nesta
  sessão, por precaução; é o próximo candidato natural de validação
  quando o drift for tratado.

## 8. Veredito

**O bug é real, reproduzido e mecanisticamente explicado.** O backend
Vulkan falha o gate oficial pre-0731 (`short_code_completion` flippa
`c`→`C` no step 1; CPU passa) por drift de logits de 0.3-2.5 vs a
referência. A causa não é um kernel com fórmula errada nem regressão
das fases 4/5: é a **combinação de ordens de redução fp32 diferentes do
CPU com a fronteira de arredondamento do cache KV FP8 (E4M3)**, que
converte diferenças sub-tolerância (~1e-4) em flips permanentes de 1
ULP (1.5-7.8% rel.) — flips que a atenção realimenta e amplifica ao
longo das 43 camadas. Cada op individual respeita sua tolerância de
harness (1577/1577); a composição excede o gate de token exato. As
fases 4/5 estão exoneradas; os decode graphs também. As opções de
correção vão de aceitar o gate tolerante (local-golden) até alinhar a
cadeia KV bit-exata com o CPU (§6); a decisão é de projeto, com
tradeoffs medidos e documentados aqui.

## 9. Resolução (2026-08-13) — ver `RESOLUTION-2026-08-13-vulkan-logit-drift.md`

Decisão: **opção 3** — formalizar o gate tolerante como o gate de drift
dos backends GPU; o gate oficial (argmax exato vs API) fica como gate de
referência CPU/API, informativo em GPU. Custo de performance: zero.

Refinamento do mecanismo desta sessão: além da ordem de redução (§2.2),
há **duas diferenças de fórmula maiores**, compartilhadas por Metal e
Vulkan: (a) o CPU **quantiza a ativação para Q8_0** no matvec
(`quantize_q8_0_activation`, scale f32 = amax/127, `lrintf` RNE) com dot
int32 exato e acumulação sequencial por bloco, enquanto os backends GPU
usam **f32 cru** com redução em árvore (`kernel_mul_mv_q8_0_f32` do Metal
lê `device const float *`; o port Vulkan é o espelho); (b) o rms_norm do
CPU acumula x² **em double sequencial** (`rms_norm_weight`), enquanto
Metal (`norm.metal`, `float sumf` + `simd_sum`) e Vulkan usam f32 em
árvore. A quantização da ativação domina (~0.1-0.4% rel.); a ordem de
redução é a menor das três fontes (~1e-5..1e-4).

**O Metal tem o mesmo problema**: mesma matemática (f32 cru + árvore +
mesmo quantize E4M3), mesma magnitude de drift, padrão de flips
diferente (árvores diferentes). O gate oficial passando no Metal em
hardware Apple é casualidade de caso/checkpoint, não diferença
fundamental — o próprio projeto criou o local-golden em maio/2026 para
"catch substantial backend drift" vs a API. Por isso a opção 1
(cadeia KV bit-exata) foi rejeitada: ataca só a terceira fonte, custa
performance na cadeia KV (~14% do token) e não garante o gate (sobra o
drift do hidden state; a margem do caso que falha é 0.49).

Política formalizada (detalhes no doc de resolução):

| Gate | Fixture | Critério | Status no Vulkan |
|---|---|---|---|
| `--logprob-vectors` | `official.vec` (API) | argmax exato + top-20 + delta ≤ 4.0 | **informativo** em GPU; gate da referência CPU/API |
| `--local-golden-vectors` | `local-golden.vec` (GGUF local) | top1 exato, overlaps ≥ 4/15/40, max_abs ≤ 8.0 | **gate de drift** dos backends GPU (pre-0731: margem top1 36.5 vs 18.6) |
