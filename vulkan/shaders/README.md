# Vulkan shader artifacts

The Vulkan backend has three dSpark recovery-critical shader families that are
part of the source tree:

- `vk_matvec_q8_0_dual.comp`
- `vk_matvec_q8_0_dual_tiled.comp`
- `vk_pack_slot_rows.comp`

`gen_spv.sh` compiles every checked-in `.comp` source with
`glslangValidator -V --target-env vulkan1.3 -Os -I vulkan/shaders` and embeds
the resulting SPIR-V with `xxd`. The generated `.spv` and `.spv.h` files are
kept with the sources so a checkout without a shader compiler can still build
the backend; `make vulkan-shaders` regenerates them when the sources are newer.

The recovery artifacts were regenerated and hash-checked with
`glslangValidator 16.3.0`. Record `glslangValidator --version` and the exact
flags above in any release/worker handoff; a compiler upgrade requires another
hash comparison before deployment.

The other shader families are independent experiments and are intentionally
not promoted by this recovery gate.
