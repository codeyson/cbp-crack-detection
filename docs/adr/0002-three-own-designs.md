---
status: accepted
supersedes: part of ADR-0001 (D1 as the only own design, chosen before the trade-off)
---

# All three Design Alternatives are the researchers' own; the trade-off picks the Selected Design

The thesis rules require every Design Alternative to be the researchers' own. Fairness also requires it: modifying only D1 would set an improved model against plain ones and make the trade-off look rigged. So each design keeps its Base Model and gets its own crack-specific modification, tied to the 1/3 rule:

- D1 MSA-MobileNet: Crack Spatial Attention plus a Multi-Scale Fusion Head (unchanged from ADR-0001).
- D2 CA-EfficientNet: Coordinate Attention, which says where along the block's length and width a crack runs.
- D3 FPN-ResNet: a Feature Pyramid Head, which gives fine layers deep context.

D2 and D3 keep their slimming, and every modification is zero-initialised, so each design starts as its Base Model.

All three designs get identical treatment:

- an Ablation against their own Base Model with 3 seeds: 4 rows for D1 (it has two parts), 2 rows each for D2 and D3;
- the same Acceptance Gate against their own Base Model;
- the same budget of up to 3 Variants.

D1 is the hypothesized Selected Design. Its Base Model is already the strongest: 2.07% misclassification, against 3.44% for D2's and 3.90% for D3's. Still, the trade-off decides, and the paper reports whichever design wins.

## Considered Options

- The same MSA modules on all three designs. Rejected: then all three rest on one idea, and "what differs between your designs?" has no answer beyond the backbone.
- Declare D1 the winner whatever the trade-off says. Rejected: it invalidates the comparison.
- Tune D2/D3 without adding layers. Rejected: fails the rule that every design is the researchers' own.
