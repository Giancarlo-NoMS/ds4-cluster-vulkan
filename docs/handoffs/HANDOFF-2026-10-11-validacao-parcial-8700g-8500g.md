# Handoff — E2E parcial no par 8700G/8500G — 2026-10-11

Leia primeiro [RESUME.md](RESUME.md). O relatório completo está em
[AUDIT-2026-10-11-validacao-parcial-8700g-8500g.md](../audits/AUDIT-2026-10-11-validacao-parcial-8700g-8500g.md),
com evidências em `docs/audits/artifacts/partial-8700g-8500g-20261011/`.

A campanha concluiu 47 execuções no líder 8700G/780M e worker 8500G/740M,
com TP v14 idêntico, split 50/50, contexto 2048, gate de memória ativo,
RDMA e Xorg vivo. Todas terminaram com exit 0; um erro amdgpu de submissão
do kernel ocorreu durante `n1-on-6`, por isso N1 permanece indicativo.

- N1 `output_a` tile64: prefill +0,78% em 4+4; excluindo a amostra durante
  o evento, 3 ON vs. 4 OFF dá +0,75%. Textos iguais e dumps 2+2 byte-exatos.
  Repetir no par homogêneo usando o gate atualizado.
- N2 T4 grid bound: +1,76% de prefill; stdout igual e dumps 2+2 byte-exatos.
- QSA tail M83: +1,86% de prefill; o comparador aceita o near-tie, com drift
  selecionado 0,377 e top-20 máximo 0,728. Não é comparação bit-exata.
- REPL M20: três turnos completaram e cada braço repetiu stdout exatamente.
  Entre braços, a primeira divergência ocorre no token 14, num near-tie de
  margem 0,01 e drift prévio 0,168, aceito pelo gate. Os turnos seguintes
  continuam a partir de históricos diferentes.
- Fallback RDMA single-fragment/cap64: trajetória contra M128 passou 32/32,
  top-8 8/8 e drift 0,000.

O erro do kernel coincidiu com `n1-on-6`; GTT máxima medida foi 80,48 GiB,
MemAvailable mínimo 8.071 MiB e não houve ring reset. O kernel não identifica
o PID. O `scripts/tp-final-run.sh` agora compara contadores do kernel nos dois
hosts e falha o veredito se a contagem aumentar. A sintaxe passou `bash -n`,
mas o novo gate ainda não foi exercitado por outra campanha.

O executável ativo do worker foi alinhado ao SHA256
`304029cf8aa2233dac024cf405482818c020023f54d925765a7d76087accd5b2` (TP v14).
O anterior está preservado em `/root/ds4-cluster/ds4.pre-audit-v14-20261011`
(SHA256 `7aa75a3d41244c3f28c1ba731a0abbccee7170cd3664dc30926b217290d1c799`).
O worker continua sendo 8500G.

Próximo marco de desempenho: após a troca do worker pelo 8700G, repetir os
A/B no par homogêneo com os mesmos prompts, seed, split e guard. Permanecem
pendentes a repetição limpa de N1, a injeção RDMA malformada real e o
histograma global das rotas. Nada foi commitado.
