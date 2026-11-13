Best throughput per configuration (random actions). One env step = 0.02 s simulated in every row except Safety-Gymnasium 'native' ant (0.1 s).

| System | Task | Variant | Envs | Env steps/s | Physics steps/s | Physics (dt x substeps, solver) |
|---|---|---|---|---|---|---|
| morphosafety (MuJoCo Warp) | pointgoal2 | default | 4096 | 227,543 | 455,087 | 0.01 x 2, 6/8 |
| mjx-safety-gym 0.1.6 (MJX-JAX) | pointgoal2 | patched | 1024 | 27,497 | 54,994 | 0.01 x 2, 6/8 |
| mjx-safety-gym 0.1.6 (MJX-JAX) | pointgoal2 | shipped | 1024 | 4,621 | 9,241 | 0.01 x 2, 6/8 |
| safety-gymnasium 1.0.0 | pointgoal2 | matched physics, vector | 8 | 1,588 | 3,176 | 0.01 x 2, 6/n/a |
| safety-gymnasium 1.0.0 | pointgoal2 | native physics, vector | 8 | 1,551 | 15,513 | 0.002 x 10, 100/n/a |
| safety-gymnasium 1.0.0 | pointgoal2 | matched physics, single | 1 | 563 | 1,126 | 0.01 x 2, 6/n/a |
| safety-gymnasium 1.0.0 | pointgoal2 | native physics, single | 1 | 427 | 4,267 | 0.002 x 10, 100/n/a |

Failed configurations:
- mjx-safety-gym 0.1.6 pointgoal2 patched n=16384: ValueError: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 4651749032 bytes.
- mjx-safety-gym 0.1.6 pointgoal2 shipped n=16384: XlaRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to allocate 4651749160 bytes.