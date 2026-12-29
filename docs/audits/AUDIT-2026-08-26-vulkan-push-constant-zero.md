# AUDIT-2026-08-26 — Vulkan `push-constant block ... zero 64-bit word ... vk_rms_norm_spv` (cluster)

> **Mensagem observada no cluster (Vulkan/RADV):**
> ```
> ds4: push-constant block for pipeline 0x555f76301880 (vk_rms_norm_spv)
>      contains a zero 64-bit word at offset 8
>      (device-address 0 write risk, run-16 fault class)
>      qwords: ffff801048200000 0000000000000000 ffff801048200000 0000048000000200 00000000358637bd
> ```
> **Status:** **falso-positivo benigno do diagnóstico anti-fault (B6)** — não é bug de runtime, não corrompe KV nem gera `device lost`.
> Corrige-se silenciando o aviso quando `has_w==0` (abaixo) ou ignorando. Já mencionado na documentação
> anterior como “diagnóstico conhecido, benigno quando o campo é legitimately 0”.

---

## 1. O que a mensagem significa

O helper `vulkan/vk_pipeline.c:ds4_vk_dispatch()` (e `..._nobarrier`) tem um detector
**B6** (AUDIT-2026-08-15-fase6) que dispara **uma vez por processo** quando qualquer
`qword` (= 64 bits) nos primeiros 64 B do push-constant é zero:

```c
// push structs são pointer-first -> zero nos primeiros 64 B quase nunca é legítimo
// -> risco de kernel escrever via device-address 0 -> GPUVM fault classe run-16
```

`run-16` = classe de fault da GPU (escrita por endereço 0). O detector foi adicionado
para pegar `ds4_vk_addr_of()` retornando 0 (ponteiro não registrado em `vk_mem.c`,
use-after-free, `pad` desalinhado do `pair_args_t` que causou o stall da layer 4 em
2026-08-17). É um **net geral** — os pontos de escrita TP validam explícito; o resto
do backend usa este aviso.

Referências:

* `vulkan/vk_pipeline.c:487-517` e `585-587` — implementação do aviso
* `vulkan/vk_pipeline.h:23` — `DS4_VK_MAX_PUSH = 128`
* `docs/audits/AUDIT-2026-08-17-fase6-layer4-stall-closed.md` §5 — causa raiz `pad`/`push-constant misaligned`
* `docs/audits/AUDIT-2026-08-19-segundo-prompt-vazio-copia.md` §1 — já classifica este aviso como benigno quando legítimo

---

## 2. Decodificação do caso `vk_rms_norm_spv` reportado

Shader (`vulkan/shaders/vk_rms_norm.comp`):

```glsl
layout(push_constant, std430) uniform PC {
    RefF32   x;      // 8 B @0
    RefF32   w;      // 8 B @8   — peso aprendido, só lido se has_w!=0
    RefF32W  dst;    // 8 B @16
    uint n;          // 4 B @24
    uint rows;       // 4 B @28
    float eps;       // 4 B @32
    uint has_w;      // 4 B @36
} pc; // 40 B
```

Struct C espelhada (`ds4_vulkan.c:2012`):

```c
typedef struct { uint64_t x,w,dst; uint32_t n,rows; float eps; uint32_t has_w; } ds4_vk_rms_norm_args; // 40 B
```

Qwords do log (little-endian, 8 hex por qword):

| qword | bytes | campo | valor decodificado |
|-------|-------|-------|--------------------|
| `ffff801048200000` | @0 | `x` | `0xffff801048200000` — device address válido (arena vulkan) |
| `0000000000000000` | @8 | `w` | **0** — intencional quando `has_w==0` |
| `ffff801048200000` | @16 | `dst` | `0xffff801048200000` — in-place norm (mesmo que `x`, ok) |
| `0000048000000200` | @24 | `n`+`rows` | low=`0x00000200`=512 (`n`), high=`0x00000480`=1152 (`rows`) |
| `00000000358637bd` | @32 | `eps`+`has_w` | low=`0x358637bd`=`1e-6` (`eps`), high=`0x00000000`=0 (`has_w`) |

Conclusão: **`has_w==0` e `w==0` é o caminho `rms_norm_plain` (sem peso)**.
O shader guarda a leitura:

```glsl
if (pc.has_w != 0u) v *= pc.w.data[i];
```

`w==0` nunca é dereferenciado. É o mesmo padrão que o `AUDIT-2026-08-19 §1` descreve
como “stubs `not implemented yet` + push-constant zero — benigno quando o campo é
legitimately 0”.

O mesmo padrão aparece nos logs consolidados:

* `docs/logs/LOGS-DSPARK-2026-08-24/leader.log`, `worker.log`, `single-no-dspark.log`:
  `vk_rms_norm_spv` com `0000000000000000` em offset 8 — todos rodaram até o fim,
  sem `device lost`.

---

## 3. É um problema sério?

**Não, neste caso específico.**

* **Benigno:** `w` é read-only e gateado por `has_w`. O kernel não escreve via 0.
* **Quando SERIA sério:** se o zero estivesse em `dst` (offset 16), ou em `x` (offset 0),
  ou em `w` com `has_w==1`, o kernel escreveria/leria via `0x0` → `GPUVM fault`
  `page fault at 0x0`, `run-16`, e em seguida `device lost` / `mapping-error`
  (mesma classe que derrubou o parity pré-fork em `HANDOFF-2026-08-18-prefill-recuperacao.md`
  quando `skip_stat` deslocou o campo `n_q`).
  Outros kernels com ponteiro opcional (`ca`/`ma` do flash-attn quando `n_comp==0`,
  `comp_kv_f16` etc.) têm a mesma propriedade — zero só é ok quando o flag indica
  que o ponteiro não será usado; o host já valida `!ca && n_comp` etc. antes do dispatch.

O detector B6 é propositalmente conservador: prefere um falso-positivo no
`rms_norm_plain` a deixar passar um `dst==0` silencioso.

---

## 4. Como resolver / como silenciar

### 4.1 Fix no código (recomendado, já preparado)

`vulkan/vk_pipeline.c` — permitir `w==0` quando `has_w==0` para `vk_rms_norm_spv`
(40 B, `zero_idx==1`):

```c
static bool vk_push_zero_is_benign(const char *name, const void *push,
                                   uint32_t push_bytes, uint32_t zero_idx) {
    if (zero_idx==1 && push_bytes==40 && name && strstr(name,"vk_rms_norm"))
        if (((const uint32_t*)push)[9]==0) return true; // has_w @36
    return false;
}
```

O detector só loga se existir um zero **não-benigno** nos primeiros 64 B.
`dst==0` ou `has_w==1 && w==0` continuam sendo logados. O fix mantém o `once-per-process`
e não altera o caminho de dispatch.

Alternativa equivalente em `ds4_vulkan.c:rms_norm_common()` seria nunca passar `w==0`
(e.g. `w = has_w ? real : xa`), mas mascararia a semântica — preferível consertar o
diagnóstico.

### 4.2 Sem rebuild

* **Ignorar:** se o log mostra `vk_rms_norm_spv`, `offset 8` e `has_w==0` nas qwords
  (último qword high half `00000000`), é o falso-positivo acima. O run está correto.
* **Suprimir via env (se aplicável ao seu build):** `DS4_VK_DUMP_REGS=0` não afeta;
  o aviso é `fprintf(stderr)` incondicional — redirecione ou filtre:
  ```sh
  ./ds4 ... 2> >(grep -v "push-constant block for pipeline.*vk_rms_norm_spv.*offset 8" >&2)
  ```

### 4.3 Verificação

Após o fix, um run Vulkan no cluster não deve mais imprimir a linha para
`vk_rms_norm_spv` com `has_w==0`. Um `grep -c "push-constant block"` nos logs
do leader/worker deve voltar a `0`. Um caso real de `dst==0` (injetado via
`ds4_vk_addr_of` falhando) ainda deve logar exatamente uma vez.

---

## 5. Menção prévia na documentação

* **Já documentado como benigno:**
  `docs/audits/AUDIT-2026-08-19-segundo-prompt-vazio-copia.md` §1 — lista o aviso
  como “diagnóstico conhecido, benigno quando o campo é legitimately 0” ao lado
  dos stubs f16.
* **Mesma assinatura em logs consolidados:**
  `docs/logs/LOGS-DSPARK-2026-08-24/{leader,worker,single-no-dspark}.log`
  — todas as três topologias imprimem a mesma linha `vk_rms_norm_spv` offset 8
  e completam.
* **Contexto do detector:** `docs/audits/AUDIT-2026-08-17-fase6-layer4-stall-closed.md`
  e `HANDOFF-2026-08-16/17-fase6.md` — explicam por que o detector existe
  (`pad` em `pair_args_t` → `tp_base` lido como 0).

**O que faltava:** documentação voltada ao operador de cluster (este arquivo) e
o allowlist no código para não poluir o stderr em runs normais. Este audit
preenche a lacuna.

---

## 6. Checklist para o operador

- [ ] `grep push-constant ds4.log` → se só `vk_rms_norm_spv offset 8` com `has_w==0` → ignorar.
- [ ] Se `offset 0` ou `offset 16` zero, ou `vk_rms_norm_spv` com `has_w!=0` → **investigar**
      (provável `ds4_vk_addr_of` 0 → checar `vk_mem` spans, `DS4_VK_SKIP_MEM_GATE`,
      `free -g` e `dmesg` para `amdgpu`/`GPUVM`).
- [ ] Para silenciar o falso-positivo, atualizar para o commit com o allowlist
      em `vulkan/vk_pipeline.c` e rebuildar com `make vulkan -j$(nproc)`.

*Arquivo gerado em 2026-08-26 a partir da investigação do log do cluster
`qwords: ffff801048200000 0000000000000000 ... 0000048000000200 00000000358637bd`
(`n=512, rows=1152, eps=1e-6, has_w=0`).*
