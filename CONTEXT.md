# CBP Crack Detection

Grades concrete paving blocks (CBPs) as Type A, B or C from cracks, weight and dimensions, and compares three classifier designs of the researchers' own against the thesis design constraints.

## Classifier designs

**Design Alternative**:
One of the three classifiers the researchers designed and compare in the trade-off, named D1, D2 and D3. Each is a pretrained Base Model with its own crack-specific modification.
_Avoid_: Design A/B/C (clashes with crack Type A/B/C), proposed design, alternative (alone), baseline

**Selected Design**:
The Design Alternative that wins the trade-off. D1 is the hypothesized Selected Design, but only the trade-off decides.
_Avoid_: proposed design, final design, winner (in the paper)

**MSA-MobileNet**:
D1: MobileNetV3-Large plus Crack Spatial Attention and a Multi-Scale Fusion Head.
_Avoid_: Multi-Scale Attention MobileNet (spell it out once only), modified D1

**CA-EfficientNet**:
D2: slim EfficientNet-B0 plus Coordinate Attention.
_Avoid_: modified D2

**FPN-ResNet**:
D3: slim ResNet18 plus a Feature Pyramid Head.
_Avoid_: modified D3

**Base Model**:
The unmodified pretrained network a Design Alternative is built on: plain MobileNetV3-Large for D1, slim EfficientNet-B0 for D2, slim ResNet18 for D3.
_Avoid_: backbone (when meaning the whole model), vanilla model

## Crack-specific modifications

**Crack Spatial Attention**:
A D1 layer that weights each location of an early, high-resolution feature map by how crack-like it is, so thin cracks survive downsampling.
_Avoid_: attention module, CBAM (it is only the spatial branch)

**Multi-Scale Fusion Head**:
D1's classifier, which combines early fine-detail features with final global features, matching the 1/3 rule's need for both crack presence and crack extent.
_Avoid_: custom head, skip connection

**Coordinate Attention**:
A D2 layer that weights features by row and by column separately, so the network knows where a crack runs along the block's length and width.
_Avoid_: CA block, SE attention

**Feature Pyramid Head**:
D3's classifier, which passes deep context back down to the fine layers before classifying, so a crack is told apart from texture with context but located at fine resolution.
_Avoid_: FPN (alone), multi-scale head (that is D1's)

## Evaluation

**Ablation**:
The comparison of each Design Alternative against its Base Model under identical training, showing what the added layers contribute.
_Avoid_: before/after test

**Pre-training**:
Stage 1: a design learns crack versus no crack on public CICS photos. It gives no Type.
_Avoid_: CICS classifier, stage 1 results (as Type results)

**Fine-tuning**:
Stage 2: the pre-trained design learns Type A/B/C on the researchers' own rig photos. Only these results decide the Acceptance Gate and the Selected Design.
_Avoid_: retraining

**Acceptance Gate**:
The rule each Design Alternative must pass against its own Base Model to be kept: misclassification no worse, inference time no more than 20% slower.
_Avoid_: threshold, pass criteria

**Variant**:
One tried configuration of a Design Alternative (e.g. a different insertion point). Each design gets at most three, and all are reported.
_Avoid_: version, attempt
