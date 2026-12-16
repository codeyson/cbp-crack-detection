# CBP Crack Detection

Grades concrete paving blocks (CBPs) as Type A, B or C from cracks, weight and dimensions, and compares candidate classifier designs against the thesis design constraints.

## Classifier designs

**Proposed Design**:
The researchers' own classifier, named **MSA-MobileNet** (Multi-Scale Attention MobileNet): MobileNetV3-Large plus Crack Spatial Attention and a Multi-Scale Fusion Head, chosen before the trade-off and occupying slot D1.
_Avoid_: main design, final design, modified D1, our model

**Crack Spatial Attention**:
A layer in the Proposed Design that weights each location of an early, high-resolution feature map by how crack-like it is, so thin cracks survive downsampling.
_Avoid_: attention module, CBAM (it is only the spatial branch)

**Multi-Scale Fusion Head**:
The Proposed Design's classifier, which combines early fine-detail features with final global features, matching the 1/3 rule's need for both crack presence and crack extent.
_Avoid_: custom head, skip connection

**Variant**:
One tried configuration of the Proposed Design (e.g. a different tap stage); at most three are tried and all are reported.
_Avoid_: version, attempt

**Alternative Design**:
A classifier the Proposed Design is compared against in the trade-off (D2 slim EfficientNet-B0, D3 slim ResNet18).
_Avoid_: baseline, competitor

**Base Model**:
The unmodified pretrained network a design is built on (for the Proposed Design: plain MobileNetV3-Large).
_Avoid_: backbone (when meaning the whole model), vanilla model

**Ablation**:
The comparison of the Proposed Design against its Base Model under identical training, showing what the added layers contribute.
_Avoid_: before/after test

**Acceptance Gate**:
The rule the Proposed Design must pass against its Base Model to be kept: misclassification no worse, inference time no more than 20% slower.
_Avoid_: threshold, pass criteria
