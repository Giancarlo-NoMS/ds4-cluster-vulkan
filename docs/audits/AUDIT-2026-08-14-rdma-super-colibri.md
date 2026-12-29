# Auditoria — Transporte RDMA do super_colibri e aproveitamento na Fase 6 do DS4

**Data:** 2026-08-14
**Autor:** auditoria de código (sessão de agente)
**Escopo:** avaliar se a camada RDMA de `/home/terminator/super_colibri`
(`include/sc_rdma.h`, `src/rdma.c`, `src/rdma_test.c`, `src/rdma_stub.c`)
pode ser reaproveitada na Fase 6 do plano DS4 ("Expert-parallel RDMA, 2 nós,
Mellanox 25GbE"). Hardware dos 2 nós já instalado e conferido nesta máquina.

---

## 1. Veredito (sumário executivo)

**Sim, é reaproveitável — mas de forma seletiva, e não como bloco pronto.**

O que existe no super_colibri é um **transporte RDMA ponto-a-ponto pequeno e
bem-escrito** (~1.460 linhas incluindo teste e stub), com primitivas que o
`ds4_tp.c` **não tem**: conexão via `rdma_cm` (librdmacm) com QP RC, RDMA
Write with Immediate e CAS atômico. Essas três peças são exatamente o que a
Fase 6 precisa para o despacho remoto de experts (one-sided, sem round-trip
de CPU no nó remoto).

Porém, há três ressalvas que impedem o uso "como está":

1. **Nunca foi validado ponta-a-ponta nem integrado ao forward pass.** O
   `model.c` do super_colibri tem **zero referências** ao `scrdma_*`; o
   `plan/04_report.md` está com a tabela de medições **vazia** ("preencher
   após teste no servidor"). Os canais PP/EP_REQ/EP_RSP/CTRL são declarados
   no enum, mas nenhum consumidor existe. Ou seja: é transporte validado
   indiretamente por um ping (e há evidência de pelo menos um bring-up real
   em hardware, pelos fixes documentados nos comentários), mas **nunca
   carregou tráfego de modelo**.
2. **Faltam operações para o plano §2.5 do DS4:** não há `IBV_WR_RDMA_READ`
   (o plano quer fetch de pesos de expert remoto via RDMA READ) e o CAS
   registra/deregistra um MR **por chamada** (inaceitável no caminho quente).
3. **Filosofia de integração diferente:** o sc_rdma é uma lib genérica
   mestre/trabalhador; o DS4 já tem um protocolo de lockstep completo em
   `ds4_tp.c/h` (frames de controle, hello de identidade, `debug_hash`,
   slab de gates) que é o que a Fase 6 manda habilitar primeiro. O
   reaproveitamento correto é **por primitivas**, não por substituição do
   `ds4_tp.c`.

**Recomendação final:** manter o caminho principal da Fase 6 no `ds4_tp.c`
(transporte já integrado ao protocolo lockstep), e portar do super_colibri:
(a) o *bring-up* via `rdma_cm` como alternativa/simplificação para o par
Ethernet 25GbE, (b) o padrão de MR registry com `reg_mr` de buffers externos,
(c) Write+Imm e CAS como primitivas one-sided dentro do seam
`ds4_vk_router` (`REMOTE_RDMA`), (d) o `sc_rdma_ping` como **primeiro smoke
test** da Fase 6 nas duas máquinas, e (e) o playbook de armadilhas
(comentários) que já custou dias a alguém.

---

## 2. Material auditado

### 2.1 Arquivos (super_colibri — pasta mais recente, confirmado pelo usuário)

| Arquivo | Linhas | Papel |
|---|---|---|
| `include/sc_rdma.h` | 163 | API pública: `SCRdma` opaco, `SCRdmaMR`, lifecycle, MR, handshake, write+imm, poll, CAS |
| `src/rdma.c` | 865 | Implementação: rdma_cm (CM) + ibverbs (data path), QP RC, CQ compartilhada |
| `src/rdma_test.c` | 361 | `sc_rdma_ping`: mestre/trabalhador, latência p50/p90/p99 + integridade (memcmp) + modo banda |
| `src/rdma_stub.c` | 75 | Stubs de compilação quando libibverbs/librdmacm ausentes |
| `plan/04_report.md` | — | Tabela de metas do Gate D **sem preencher** |

### 2.2 Linhagem das duas pastas

- `~/super_colibri` (mais recente) e `~/super_colibri_rdma` (mais antigo)
  **compartilham o mesmo `rdma.c` byte-a-byte** (mesmo tamanho, mesma data:
  31.969 bytes, 13 jul 22:53) e o mesmo `sc_rdma.h`. A auditoria vale para
  ambos.
- A única diferença relevante no RDMA entre as pastas é o `rdma_test.c`: a
  versão antiga divide as latências por 1e3 (bug — reportava ~0.0 µs); a
  nova corrigiu. **A correção está na pasta mais recente** (`~/super_colibri`).
- O `Makefile` do super_colibri compila `src/rdma.o` dentro do binário
  (autodetect via `ldconfig -p | grep libibverbs`), mas **nenhum código o
  chama** — o objeto existe só para o `make sc_rdma_ping`.

---

## 3. Arquitetura do transporte sc_rdma

```
scrdma_open(dev, port, peer_ip, peer_port, is_master)
  ├─ rdma_create_event_channel → rdma_create_id (RDMA_PS_TCP)
  ├─ master: resolve_addr → resolve_route → alloc_pd → create_cq (única,
  │           send+recv) → rdma_create_qp (RC, sq_sig_all=0) → rdma_connect
  └─ worker: bind → listen → CONNECT_REQUEST → alloc_pd → create_cq →
              rdma_create_qp → rdma_accept
scrdma_alloc_mr / scrdma_reg_mr   → ibv_reg_mr + registro em lista p/ cleanup
scrdma_handshake(mine[], peers[]) → 1 SEND/RECV trocando raddr/rkey/len
scrdma_post_recv(mr, off, len)    → recv WR (obrigatório antes de Write+Imm)
scrdma_write(buf, remote, imm)    → IBV_WR_RDMA_WRITE_WITH_IMM (com/sem block)
scrdma_poll_cqe(imm_out, spin_us) → ibv_poll_cq + _mm_pause() backoff
scrdma_cas_flag(remote, exp, new) → IBV_WR_ATOMIC_CMP_AND_SWP
```

Decisões de design (documentadas no header):

- **D1** QP RC; **D2** uma CQ por thread consumidora (na prática: 1 CQ
  compartilhada send+recv por contexto); **D3** spin com `_mm_pause()`,
  sem syscall; **D4** MRs pré-registrados, vida fixa; **D5** backpressure
  por flag atômica via CAS.

### 3.1 Conhecimento embutido nos comentários (o ativo mais barato de portar)

O código registra quatro armadilhas reais de bring-up, cada uma com a
correção aplicada:

1. **CQ compartilhada obrigatória** — `rdma_create_qp` com CQs separadas
   fez o poll do handshake girar para sempre (o loop só conhecia a send_cq);
   corrigido com `send_cq = recv_cq` explícito.
2. **Recv antes de Write-with-Immediate** — sem um recv postado, o HW
   completa o WRITE mas descarta o immediate → `IBV_WC_LOC_LEN_ERR` e o
   receptor nunca acorda.
3. **Dereg de MR em voo** — deregistrar o `tx_mr` do handshake antes do
   SEND completar causava `LOC_PROT_ERR` e o WC abortado *velho* era
   colhido pelo próximo poll e misreportado como WC do WRITE. Corrigido
   esperando send+recv antes de dereg.
4. **Endianness do imm_data** — `htonl` no emissor, `ntohl` no receptor.

Cada uma dessas é um bug que o bring-up da Fase 6 *vai* encontrar de novo
se implementado do zero — o ds4_tp.c tem seus próprios comentários
equivalentes (lado Thunderbolt), e os dois conjuntos se complementam.

---

## 4. Status de validação — o que é comprovado vs. prometido

| Item | Estado | Evidência |
|---|---|---|
| Transporte compila + linka | ✅ | `rdma.o` compilado, binário existe |
| Stub fallback sem libs | ✅ | `rdma_stub.c` + autodetect no Makefile |
| Bring-up real em HW (pelo menos 1 par) | ⚠️ provável | Comentário cita falha real "seen on Gate-D" (dereg crash) que foi corrigida — alguém rodou em hardware, mas sem registro de onde/quando |
| Ping de latência/bw rodou com números | ❌ | `plan/04_report.md`: tabela inteira vazia ("PREECHER APÓS TESTE NO SERVIDOR") |
| Metas Gate D (p50<5µs, p99<20µs @7KB; bw>20GB/s) | ❌ não medido | idem |
| CAS 100k ops sem erro | ❌ não medido | idem |
| Zero-copy end-to-end (checksum) | ❌ não medido | idem |
| Integração no forward pass (PP/EP) | ❌ inexistente | `grep scrdma src/model.c` → 0 ocorrências |
| Uso dos canais SC_CH_PP/EP_REQ/EP_RSP/CTRL | ❌ inexistente | enum declarado, zero consumidores |

**Conclusão:** "funcional" é verdade no sentido de *transport layer com
evidência de exercício em HW real*, mas **não** no sentido de *rede de
inferência validada*. A Fase 6 não herda nenhuma latência medida, nenhuma
taxa de transferência medida e nenhuma integração de protocolo. Herda
código maduro + playbook de bugs + ferramenta de diagnóstico pronta.

---

## 5. Estado do hardware dos 2 nós (conferido nesta máquina — 8600G/96GB)

```
NIC:        Mellanox ConnectX-4 Lx (vendor 0x02c9, board MT_2420110034)
Portas:     rocep1s0f0 → PORT_ACTIVE, link_layer Ethernet (RoCEv2)   [em uso]
            rocep1s0f1 → PORT_DOWN                                    [livre]
Netdev:     enp1s0f0np0 = 10.10.10.1/24, link 25 Gb/s UP
Peer:       10.10.10.2 REACHABLE (ping ~0,9 ms — ver §8.4)
GIDs:       idx 4/5 = ::ffff:10.10.10.1 (RoCE v1/v2) — RoCEv2 disponível
Libraries:  rdma-core 63.0-2.1; libibverbs.so + librdmacm.so instaladas
```

O cenário é exatamente o do plano ("2-node Mellanox 25GbE"): link direto
25G, GID IPv4-mapped presente, librdmacm disponível. **O `sc_rdma_ping`
pode rodar hoje, sem preparação adicional** (fora subir o worker no nó par).

---

## 6. O que a Fase 6 do DS4 exige (do `plan.md`) × o que o sc_rdma oferece

| Requisito da Fase 6 | Estado no DS4 | O que o sc_rdma oferece | Aproveitável? |
|---|---|---|---|
| (1) Habilitar transporte RDMA do `ds4_tp.c` e verificar contra buffers Vulkan | ✅ pronto (dlopen libibverbs, UC QP, SEND/RECV, slab registrado, lockstep + `debug_hash`) | — (é o próprio ds4_tp.c) | n/a — usar ds4_tp.c |
| (2a) `ibv_reg_mr` nos spans importados (model map ~80 GiB) | `ds4_vk_span_import` já produz ponteiros host estáveis; falta registrar | `scrdma_reg_mr(rdma, buf, len, access)` — API pronta p/ buffers externos | ✅ padrão direto |
| (2b) Buffers de troca alinhados a hugepages | vk_mem aloca arena host; falta alinhamento 2M | `scrdma_alloc_mr` usa `posix_memalign(4096)` — **insuficiente** (ver §8.2) | ⚠️ adaptar |
| (2c) `REMOTE_RDMA` no `ds4_vk_router` (fetch de expert remoto) | ❌ `vulkan/ds4_vk_router.cpp` **não existe ainda**; só o seam planejado | Write+Imm (ativo) + CAS (flag de slot) — mas **sem RDMA READ** | ⚠️ parcial (faltam ~30 linhas) |
| (3) `debug_hash` cross-node a cada N tokens | ✅ existe em `ds4_tp.h` (`ds4_tp_hash_check`) | — | n/a |
| Exit: parity 2 nós vs 1 nó + t/s documentado | a medir | — | n/a |

---

## 7. Matriz de aproveitamento (componente a componente)

| Componente | Veredito | Adaptações necessárias |
|---|---|---|
| **`rdma_cm` bring-up (master/worker, RC)** | ✅ **Portar.** Elimina a máquina de estados INIT→RTR→RTS manual + canal TCP lateral que o ds4_tp.c usa (herança do Thunderbolt). No par RoCEv2 Ethernet direto, `resolve/connect/accept` é muito mais simples e o rc_* da CX-4 é sólido. | Nenhuma funcional; dlopen p/ seguir convenção ds4 (ver §8.3) |
| **`scrdma_reg_mr` + registry de MRs (lifetime, cleanup)** | ✅ **Portar padrão.** É o ponto de contato natural com os spans do `vk_mem` e o modelo do ds4 já é "MR pré-registrado, vida fixa" (D4 = mesma decisão do ds4_tp.c). | Trocar a busca O(n_mrs) de lkey por ponteiro por hash/índice (o ds4 vai registrar dezenas de spans do model map, não 4 canais) |
| **RDMA Write with Immediate** | ✅ **Portar.** Primitiva one-sided que o ds4_tp.c não tem; ideal para o nó remoto "postar recv e dormir" e o local despachar expert/ativação com notificação zero-copy. | Nada (o cuidado recv-antes-do-write já vem documentado) |
| **CAS atômico (flag de slot)** | ⚠️ **Portar a ideia, reescrever a implementação.** A versão atual faz `ibv_reg_mr`/`dereg` de um buffer TLS **por chamada** — custo de setup de MR por op atômica no caminho quente é proibitivo. | Pré-registrar 1 slot de resultado por contexto no `scrdma_open` |
| **RDMA READ (fetch de pesos de expert)** | ❌ **Não existe — escrever.** O plano §2.5 quer postar `RDMA READ` das linhas de peso do expert remoto para o buffer de troca. É o WR mais simples de todos: SGE local + `remote_addr/rkey`, opcode `IBV_WR_RDMA_READ`, poll. | ~30 linhas novas seguindo o esqueleto do `scrdma_write` |
| **`sc_rdma_ping`** | ✅ **Usar imediatamente.** É o Gate D do plano do super_colibri e o primeiro passo da Fase 6 do DS4: valida HW, CM, GID, CQ e mede p50/p99/bw antes de qualquer código de modelo. | Só trocar `dev="mlx5_0"` hardcoded por `rocep1s0f0`/autodetect |
| **Handshake SEND/RECV de MRs** | ✅ Reutilizável no bring-up; o ds4 já tem o próprio via frame `DS4_TP_FRAME_RDMA_INFO` no canal de controle | Se adotarmos rdma_cm, o handshake do sc_rdma dispensa o canal TCP p/ params (não p/ o lockstep) |
| **Stub fallback / autodetect de build** | ✅ Padrão idêntico ao do ds4 (dlopen) e ao `HAS_RDMA` do Makefile | Manter convenção ds4: dlopen, sem dependência de link |

---

## 8. Riscos e pontos de atenção

### 8.1 A validação ausente é o risco nº 1
Nenhum número do super_colibri é herdável: latência, banda, e comportamento
sob carga do par CX-4 nunca foram registrados. O plano do DS4 exige
"documented t/s scaling" — toda essa medição começa do zero. **Mitigação:**
rodar `sc_rdma_ping` nas duas máquinas como marco zero da Fase 6 (comandos
no §10) antes de tocar no engine.

### 8.2 Alinhamento de página insuficiente
`scrdma_alloc_mr` usa `posix_memalign(4096)`. O plano §2.5 do DS4 pede
hugepages de 2 MiB para os buffers de troca (page tables da NIC caem ~500×,
transferências MTU-alinhadas). **Mitigação:** no port, alocar via
`mmap(MAP_HUGETLB)`/`memfd` + `ibv_reg_mr` sobre o buffer externo (o
`scrdma_reg_mr` já aceita buffer externo — é só mudar o alocador).

### 8.3 Convenção de build do DS4: dlopen, não link
`ds4_tp.c` dlopena só libibverbs para builds/máquinas sem RDMA compilarem e
rodarem (convenção do projeto; AGENT.md é estrito). O sc_rdma linka
`-libverbs -lrdmacm` estaticamente. **Mitigação:** ou dlopen também
`librdmacm` (mais superfície: ~10 símbolos), ou portar o bring-up do
sc_rdma para verbs puro + troca de params via o canal de controle já
existente no ds4 (caminho que o ds4_tp.c já trilha). Ambas são viáveis; a
segunda reusa mais código ds4 existente.

### 8.4 PFC/lossless não configurado
`ethtool -S enp1s0f0np0` não mostra contadores PFC; RoCE sem PFC em 25GbE
descarta pacotes sob congestão (→ retransmissão RC, spikes de latência).
Para um par direto com um único fluxo isso costuma ser aceitável, mas é
preciso **verificar PFC/ECN nos dois lados** durante o bring-up. O ping de
~0,9 ms RTT para link direto também merece uma olhada (pode ser só o driver
ou configuração de coalescing do NIC; se persistir, afeta a meta de p50<5µs
de one-sided — embora one-sided não pague RTT de CPU, o RTT do cabo importa
para o handshake de despacho).

### 8.5 O seam C++ não existe
`vulkan/ds4_vk_router.cpp` (planejado na Fase 1, R4) ainda não foi criado —
a Fase 6 precisa criá-lo *e* popular o `REMOTE_RDMA` com as primitivas
one-sided. É trabalho novo, não reaproveitado. AGENT.md proíbe C++; o R4 do
plano já documenta a exceção quarantinada (`extern "C"`).

### 8.6 Protocolo PP/EP do super_colibri é aspiração, não referência
Os canais SC_CH_PP/EP_REQ/EP_RSP/CTRL e o esquema mestre→trabalhador de
expert-parallel **nunca foram implementados** no super_colibri. Não há
protocolo de EP para portar — só o transporte. O protocolo de referência
para a Fase 6 continua sendo o lockstep do `ds4_tp.c/h` (que já resolve
sessão, sequência, gates, batch e hash check).

---

## 9. Recomendação de integração (Fase 6, em passos)

**Passo 0 — Marco zero (hoje, sem código no engine):**
compilar `make sc_rdma_ping` em `/home/terminator/super_colibri` (já tem o
fix de µs), rodar worker no nó par e master aqui, registrar latência/bw.
Isso valida HW+CM+GID+CQ e dá os primeiros números da Fase 6.

**Passo 1 — Habilitar o transporte do `ds4_tp.c` no par 25GbE**
(como manda o plano, item 1 da Fase 6). O caminho UC+SEND/RECV já está
integrado ao lockstep e ao `debug_hash`; verificar se o UC funciona bem na
CX-4 (no Thunderbolt era obrigatório; na CX-4 funciona, mas RC seria
melhor — avaliar trocar o `IBV_QPT_UC` por RC via flag, já que no verbs puro
a troca de params já acontece no frame RDMA_INFO).

**Passo 2 — Registrar os spans Vulkan no NIC**
usando o padrão `scrdma_reg_mr` (ou o reg_mr do próprio ds4_tp.c) sobre os
ponteiros de `ds4_vk_span_import` + buffers de troca hugepage (alocador
2 MiB, não o `posix_memalign(4096)` do sc_rdma).

**Passo 3 — Criar `vulkan/ds4_vk_router.cpp`** com o enum do plano
(`LOCAL_VULKAN | REMOTE_RDMA`) e portar para dentro dele as primitivas
one-sided: Write+Imm (do sc_rdma, quase verbatim), CAS com slot
pré-registrado (reescrita), e **RDMA READ novo** para o fetch de linhas de
peso do expert remoto — SGE local + `remote_addr/rkey` do MR remoto
(conhecidos via handshake), opcode `IBV_WR_RDMA_READ`, poll.

**Passo 4 — Lockstep:** rodar `ds4_tp_hash_check` a cada N tokens durante o
bring-up (já existe) e comparar parity 2 nós vs 1 nó; documentar t/s.

**O que NÃO portar:** o esquema mestre/trabalhador do `rdma_test.c` como
protocolo de serviço (o ds4 já tem o seu), o CAS reg-per-call, o alocador
4096, o hardcode `mlx5_0`, e a ilusão de que o EP do super_colibri está
pronto (não está — só o transporte).

---

## 10. Comandos do marco zero (Passo 0)

```bash
# Nó par (8700G): worker
cd ~/super_colibri && make sc_rdma_ping
taskset -c 0 ./tools/sc_rdma_ping --role worker --port 9400

# Esta máquina (8600G): master
cd /home/terminator/super_colibri && make sc_rdma_ping
taskset -c 0 ./tools/sc_rdma_ping --role master \
    --target 10.10.10.2:9400 --size 7168 --count 1000
# alvos (Gate D do super_colibri): p50 < 5 µs, p99 < 20 µs @ 7 KB
# banda:  --size 65536 --count 1000 --bw  →  alvo > 20 GB/s

# Conferência do par (esta máquina):
ibv_devinfo | head            # rocep1s0f0 ACTIVE (já conferido)
ethtool -S enp1s0f0np0 | grep -i pfc   # checar PFC nos DOIS lados
```

> Nota: o `sc_rdma_ping` hardcoda `dev="mlx5_0"`; nesta máquina o
> dispositivo verbs chama-se `rocep1s0f0`. Ajustar o nome (ou tornar
> autodetect) antes de rodar — 1 linha no `rdma_test.c`.

---

## 11. Conclusão

O super_colibri entrega um **transporte RDMA limpo, pequeno e com o
conhecimento de bring-up mais caro já documentado** (4 armadilhas reais
resolvidas), mas **não entrega uma rede de inferência validada**: sem
números, sem integração com o modelo, sem RDMA READ, com CAS inviável no
caminho quente e sem protocolo PP/EP. O aproveitamento correto para a Fase
6 do DS4 é cirúrgico: portar o bring-up rdma_cm (ou seu equivalente verbs
puro), as primitivas one-sided (Write+Imm, CAS reescrito, READ novo), o
padrão de MR registry sobre buffers externos — e rodar o `sc_rdma_ping`
**hoje** como primeiro artefato medido do par 25GbE. O protocolo de
sincronização, o lockstep, o slab e o `debug_hash` permanecem 100% no
`ds4_tp.c/h`, que continua sendo a espinha dorsal da Fase 6.
