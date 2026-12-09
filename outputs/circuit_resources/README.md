# Circuit resources

For a controlled encoding comparison, open `tau23_T15/profile_counts.csv`. All three runs use the eight-cell slab `compact_n8_w0002_tau23`, 15 transport steps, the basis `u,cx`, optimization level 0, transpiler seed 917 and one transpiler process. Every two-qubit gate in this compiled basis is a CX.

| History encoding | Built qubits | Compiled gates | CX | Compiled depth |
|---|---:|---:|---:|---:|
| Baseline | 156 | 93,447 | 29,901 | 57,958 |
| Compressed | 156 | 95,472 | 30,546 | 58,486 |
| Full history | 171 | 81,537 | 26,481 | 50,564 |

In each profile folder, `circuit_build.json` captures the raw build, `compiled_resources.json` captures transpilation and `results.json` contains the final compiled fingerprint. Use `num_qubits` for the built width and `resources` for gate counts and depth. The separate `est` block gives analytical register counts. These three circuits were compiled without measurement execution.

`slab_components` extends the comparison to all three eight-cell slabs at T15. Each `components_tau*.json` gives the geometry, materials and actual compilations of baseline and compressed state preparation in the same `u,cx` basis. The additional AE component file contains compilations in the recorded Aer basis. Preparation, inverse and reflection were transpiled separately. Adding individual component depths gives a compositional upper bound. No whole-circuit amplified evolution was run in this component study.

The archived cross-model `resource_summary.csv` also records raw builds and a small MPS study. Historical evidence locators in that CSV refer to the original run tree. For the `legacy_duct` row use `../air_duct/circuit_resources`. For the other raw builds use `raw_build/<case>`. For the T16 uniform-slab transpilation use `compile_stage/uniform_tau2_w5`. The recorded transpilation finished, and the identity stage hit its memory limit. For one-cell rows use the matching bond and threshold under `../validation_suite/one_cell_mps`. The public evidence index resolves all these records from the repository root.

## Transport length and coordinate width

The [scan protocol](scaling/protocol.json) and [resource measurements](scaling/resources.csv) cover two scans for the eight-cell slab of optical thickness 23. Both use unmarked forward transport, the `u,cx` basis, optimization level 0, transpiler seed 917 and one transpiler process, with unrestricted logical connectivity.

- **Transport length.** At fixed grid size 17 x 9 x 9, the five [history and movement-control constructions](history_controls/README.md) are each compiled for 1, 3, 7, 11 and 15 steps. The source and window are 12 moves apart. The gate builder first includes the detector predicate at the start of step 13. Circuits with 1, 3, 7 and 11 steps omit that predicate. The 15-step circuit includes three detector checks. Compare each 15-step measurement and fingerprint with the [archived five-profile compilation](history_controls/qlegacy_T3_tau23_T15/slab_resources.csv) and its [circuit fingerprints](history_controls/qlegacy_T3_tau23_T15/slab_compiled_fingerprints.json).
- **Coordinate width.** At three steps, the baseline, record-rewriting (`compressed`) and full-history circuits are compiled with 16, 17 and 33 x sites (4, 5 and 6 x-address bits). The other two axes have nine sites each. Changing the x extent moves the upper outer boundary while retaining the source, slab layers, material probabilities and detector coordinates. These short circuits omit the detector predicate. Their gate counts include changes to boundary tests and position-shift arithmetic as the x extent changes. The three shared measurements at 17 x sites and three steps appear once in the CSV.

In the four runs ending before step 13, the measured CX count per step is 1,950 for baseline and 1,722 for full history. At 15 steps each count exceeds its corresponding multiple by 651 CX, with the detector check present in three step kernels. In the three-step width scan the baseline uses 5,418, 5,850 and 6,318 CX at x widths of 4, 5 and 6 bits, respectively. Its compiled depth increases from 10,340 to 11,278 to 12,288.

Let `b` be the total number of x, y and z address bits and `T` the transport length. The allocated width is `b + 23 + 8T` for baseline and record rewriting. Each circuit with a separate scatter record allocates one additional bit per step and has width `b + 23 + 9T`. The constant 23 comprises the three direction bits, two status bits, one group bit and 17 work bits. CX counts and depths in the CSV are measured after transpilation. These gate counts characterize logical resource costs with the stated geometry, predicates and compiler settings.

To reproduce both scans, run the command below from the project root in the pinned QC environment. Choose a fresh destination.

```bat
python -B tools/compile_resource_scaling.py --outdir outputs/user_runs/scaling_01
```
