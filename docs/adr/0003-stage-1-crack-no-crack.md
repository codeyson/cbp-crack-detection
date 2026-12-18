---
status: accepted
supersedes: part of ADR-0001 and ADR-0002 (Acceptance Gate on the CICS test set; Type A/B/C in stage 1)
---

# Stage 1 learns crack / no crack; Type A/B/C is learned and judged only on rig photos

Stage 1 used CICS tiles labelled Type B or C by the U-Net's measured crack length. Those labels were wrong. Of the 30 test tiles labelled B, about 22 show a crack clearly longer than 1/3 of the tile, 4 are correct and 4 are too faint to tell (checked by eye, 2026-12-18). The U-Net was trained only on DeepCrack and finds only parts of many cracks. All 59 B labels in validation and test change when its threshold moves from 0.5 to 0.3 or 0.7.

So stage 1 now has two classes from the CICS publisher's own folders: no crack, and crack (simple and multibranched together). Stage 2 replaces the output layer with Type A/B/C and fine-tunes on rig crops of whole blocks, with crack lengths measured by hand. The Acceptance Gate, the choice of Variants and the trade-off all use stage 2 results.

## Consequences

- No design has a Type result until the rig photos exist, and Type B blocks are needed most.
- The rig test set is small, so differences between designs must be reported with their spread over seeds.
- Results from the old labels are invalid and must not be cited: 10.62 / 11.36 / 13.01% (D1/D2/D3), and the older 2.07 / 3.44 / 3.90% and "14 of 81 Type C predicted as B" in ADR-0001 and ADR-0002.
- The U-Net must be fine-tuned and checked on our own blocks before its crack lengths are used in the system.

## Considered Options

- Relabel the CICS cracked tiles by hand. Rejected: too few real Type B tiles remain, and a tile has no block side to apply the rule to.
- Change the U-Net threshold. Rejected: 0.3 often measures too long.
- Weighted loss for Type B. Rejected: it makes the designs learn the wrong labels harder.
