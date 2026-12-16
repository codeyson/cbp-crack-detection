---
status: superseded in part by ADR-0002 (all three designs are now the researchers' own; the trade-off picks the Selected Design)
---

# Proposed Design is MSA-MobileNet, chosen before the trade-off and gated by an Ablation

The study needs a classifier the researchers designed, not only off-the-shelf models. We name the Proposed Design before the trade-off: MSA-MobileNet, which is MobileNetV3-Large plus Crack Spatial Attention on an early high-resolution stage and a Multi-Scale Fusion Head. It takes slot D1 in the 3-design trade-off against D2 (slim EfficientNet-B0) and D3 (slim ResNet18). The two additions map onto the 1/3 crack rule: fine detail shows that a thin crack exists, and global features show how far it extends. Plain MobileNetV3's weakest point is exactly that call: 14 of 81 Type C test crops were predicted as B.

The Proposed Design is kept only if it passes the Acceptance Gate against plain MobileNetV3 (the Base Model): mean misclassification on the CICS test set no worse, and inference time at most +20%. Means come from 3 seeds per Ablation row. The Ablation has 4 rows: Base, + attention, + fusion, + both. Each row is trained through both stages, CICS then rig fine-tune. Rig-test results are reported but not gated, because that set is too small. If MSA-MobileNet fails the gate, at most 3 Variants are tried, the Variant is picked on validation accuracy and never on test, and every Variant is reported. Plain MobileNetV3 appears only in the Ablation, not in the trade-off. The trade-off uses seed 0, so it stays comparable to the D2/D3 runs.

## Considered Options

- Modify the trade-off winner after the trade-off. Rejected: the panel could ask whether the changed model would still win.
- Apply the same modification to all three designs. Rejected: no single design would be the researchers' own.
- Feed a U-Net crack mask in as an extra input channel. Rejected: adds a second network's inference time and is likely to break the speed limit.
- Train from scratch with no ImageNet backbone. Rejected: about 4k training crops is too few, so it would likely lose the reliability lead.
