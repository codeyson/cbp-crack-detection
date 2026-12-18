"""
designs.py - the 3 Design Alternatives compared in the trade-off, each the researchers' own (docs/adr/0002):
an ImageNet-pretrained Base Model + a crack-specific modification, block crop -> Type A/B/C.
All three use this same training and prediction code, so only the architecture differs.

    D1 MSA-MobileNet    4.26M params  224 px  MobileNetV3-Large + Crack Spatial Attention + Multi-Scale Fusion Head
    D2 CA-EfficientNet  2.9M params   160 px  slim EfficientNet-B0 + Coordinate Attention
    D3 FPN-ResNet       2.8M params   224 px  slim ResNet18 + Feature Pyramid Head
    (params with the 3-class head; exact counts: python evaluation/ablation.py --selftest)

Why each modification (the 1/3 crack rule: is there a crack, and how long is it against the block side?):
    D1  Plain MobileNetV3 classifies only from its last 7x7 map, where thin cracks are mostly gone. At the 28x28 stage
        (features[:TAP]) Crack Spatial Attention re-weights each location before it goes deeper, and the Multi-Scale
        Fusion Head classifies from [late 960-ch mean, early 40-ch max].
    D2  Coordinate Attention (Hou et al., 2021) after the 20x20 x 40-ch stage weights rows and columns separately, so
        the network keeps where along the block's length and width a crack runs, which ordinary pooling throws away.
    D3  The Feature Pyramid Head (Lin et al., 2017) sends layer3's context back down to layer2 (28x28) and layer1
        (56x56) and classifies from [layer3 mean, P2 max, P1 max]: crack vs texture is decided with deep context but
        located at fine resolution.
Every modification is zero-initialised, so each design starts as exactly its Base Model (ablation.py --selftest).

Base Models (slim D2/D3 so all three run at about the same speed: memory is mostly model size, inference time is
depth x input size; input sizes picked on CPU as the largest that keeps each about as fast as D1: D1 224 px 23.2 ms,
D2 160 px 24.5 ms, D3 224 px 22.8 ms; full D2/D3 at 192 px were slower, 29.5 / 25.0 ms, and not more accurate):
    d1_base  MobileNetV3-Large
    d2_base  EfficientNet-B0, stage 7 and the 1280-ch head conv removed
    d3_base  ResNet18, last residual stage (layer4) removed
Ablation rows (ablation.py): d1_base, d1_att, d1_fuse, d1 | d2_base, d2 | d3_base, d3. Base Models are not in the
trade-off.

    train("d1", "dataset_crack", epochs=30, out="models")   # stage 1, CICS {train,val}/{crack,no_crack}/
    train("d1", "rig_split", epochs=30, out="models_rig", lr=1e-4, init="models/d1_msa_mobilenet.pth")  # stage 2, A/B/C
    predict = load("d1", "models_rig/d1_msa_mobilenet.pth")
    predict(cv2.imread("crop.png"))                               # -> "A"

Maintainability of a design = this file + the part of its torchvision architecture file it uses (see source_code()).
"""
import ast
import os
import sys

import cv2
import torch
import torchvision.models
from torch import nn
from torch.nn import functional as F
from torchvision import datasets, models, transforms

DESIGNS = dict(d1="msa_mobilenet", d2="ca_efficientnet", d3="fpn_resnet")                 # the trade-off
ABLATION = dict(d1_base="mobilenet_v3_large", d1_att="msa_attention_only", d1_fuse="msa_fusion_only",
                d2_base="efficientnet_b0_slim", d3_base="resnet18_slim")
ALL = {**DESIGNS, **ABLATION}
BASE = dict(d1="mobilenet_v3_large", d2="efficientnet_b0", d3="resnet18")   # torchvision constructor per design family
TAP = 7      # D1: features[:7] of MobileNetV3-Large = 28x28 x 40 ch at 224 px   } a Variant (ADR 0001/0002)
CA_AT = 4    # D2: Coordinate Attention before features[4] = after 20x20 x 40 ch } changes only these
FPN_WIDTH = 64
SOURCE = {d: dict(d1="mobilenetv3.py", d2="efficientnet.py", d3="resnet.py")[d[:2]] for d in ALL}  # torchvision/models/
IMGSZ = {d: dict(d1=224, d2=160, d3=224)[d[:2]] for d in ALL}               # input px per design (see top)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]                   # ImageNet
GRAY = transforms.Grayscale(3)   # CICS is grayscale, rig crops are colour: every design sees gray in train and predict


def widen(fc, extra):
    """fc with `extra` more inputs at zero weight: same output as fc until training moves them."""
    new = nn.Linear(fc.in_features + extra, fc.out_features)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:, :fc.in_features] = fc.weight
        new.bias.copy_(fc.bias)
    return new


def zero_conv(c_in, c_out, k=1):
    conv = nn.Conv2d(c_in, c_out, k, padding=k // 2)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class SpatialAttention(nn.Module):
    """D1 Crack Spatial Attention: a 7x7 conv scores each location from the channel mean and max (CBAM spatial
    branch), output = x * 2 sigmoid(score). Zero conv: score 0 -> x * 1."""

    def __init__(self):
        super().__init__()
        self.conv = zero_conv(2, 1, 7)

    def forward(self, x):
        return x * 2 * torch.sigmoid(self.conv(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)))


class MSAMobileNet(nn.Module):
    """D1: MobileNetV3-Large split at TAP: early (fine) -> [attention] -> late (global) -> head [+ early max]."""

    def __init__(self, base, attention=True, fusion=True, tap=TAP):
        super().__init__()
        self.early, self.late = base.features[:tap], base.features[tap:]
        self.attention = SpatialAttention() if attention else nn.Identity()
        self.fusion, self.classifier = fusion, base.classifier
        if fusion:
            self.classifier[0] = widen(self.classifier[0], base.features[tap - 1].out_channels)

    def forward(self, x):
        e = self.attention(self.early(x))
        f = self.late(e).mean((2, 3))
        if self.fusion:   # max, not mean: a thin crack covers few pixels and a mean would dilute it
            f = torch.cat([f, e.amax((2, 3))], 1)
        return self.classifier(f)


class CoordinateAttention(nn.Module):
    """D2 Coordinate Attention (Hou et al., 2021): pool along width -> one value per row, along height -> one per
    column; a shared 1x1 conv mixes them, then x * 2 sigmoid(row weights) * 2 sigmoid(column weights).
    Zero convs on the two outputs: both factors start at 1."""

    def __init__(self, c, reduction=8):
        super().__init__()
        mid = max(8, c // reduction)
        self.mix = nn.Sequential(nn.Conv2d(c, mid, 1), nn.BatchNorm2d(mid), nn.SiLU())
        self.rows, self.cols = zero_conv(mid, c), zero_conv(mid, c)

    def forward(self, x):
        h, w = x.shape[2:]
        y = self.mix(torch.cat([x.mean(3, keepdim=True), x.mean(2, keepdim=True).transpose(2, 3)], 2))
        yr, yc = y.split([h, w], 2)
        return x * 2 * torch.sigmoid(self.rows(yr)) * 2 * torch.sigmoid(self.cols(yc.transpose(2, 3)))


def ca_efficientnet(base, at=CA_AT):
    """D2: slim EfficientNet-B0 with Coordinate Attention inserted before features[at]."""
    f = base.features
    base.features = nn.Sequential(*f[:at], CoordinateAttention(f[at - 1][-1].out_channels), *f[at:])
    return base


class FPNResNet(nn.Module):
    """D3: slim ResNet18 + Feature Pyramid Head. P3 = lat(layer3); P2 = lat(layer2) + up(P3); P1 = lat(layer1) +
    up(P2) (top-down, Lin et al., 2017); classify from [layer3 mean, P2 max, P1 max]."""

    def __init__(self, base, width=FPN_WIDTH):
        super().__init__()
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.layer2, self.layer3 = base.layer1, base.layer2, base.layer3
        self.lat1, self.lat2, self.lat3 = nn.Conv2d(64, width, 1), nn.Conv2d(128, width, 1), nn.Conv2d(256, width, 1)
        self.fc = widen(base.fc, 2 * width)

    def forward(self, x):
        c1 = self.layer1(self.stem(x))
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        p2 = self.lat2(c2) + F.interpolate(self.lat3(c3), size=c2.shape[2:])
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[2:])
        return self.fc(torch.cat([c3.mean((2, 3)), p2.amax((2, 3)), p1.amax((2, 3))], 1))


MODIFY = dict(d1=MSAMobileNet, d1_att=lambda b: MSAMobileNet(b, fusion=False),
              d1_fuse=lambda b: MSAMobileNet(b, attention=False), d2=ca_efficientnet, d3=FPNResNet)


def build_base(family, n_classes=3, pretrained=True):
    """The Base Model of design family d1/d2/d3, with an n_classes head."""
    model = getattr(models, BASE[family])(weights="DEFAULT" if pretrained else None)
    if family == "d2":         # slim: drop stage 7 and the 1280-channel head conv, stage 6 gives 192 channels
        model.features = model.features[:7]
        model.classifier[-1] = nn.Linear(192, n_classes)
    elif family == "d3":       # slim: drop the last residual stage, layer3 gives 256 channels
        model.layer4 = nn.Identity()
        model.fc = nn.Linear(256, n_classes)
    else:                      # MobileNetV3-Large: last layer of the classifier
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, n_classes)
    return model


def build(design, n_classes=3, pretrained=True):
    base = build_base(design[:2], n_classes, pretrained)
    return MODIFY[design](base) if design in MODIFY else base


def weights_path(design, out="models"):
    return os.path.join(out, f"{design}_{ALL[design]}.pth")


def train(design, data_dir, epochs=30, imgsz=None, out="models", batch=32, lr=1e-3, seed=0, pretrained=True, init=None):
    """init: weights of an earlier train() run to start from (fine-tune CICS -> rig) instead of ImageNet. If its classes
    differ from the data's (crack/no_crack -> A/B/C), the output layer starts fresh."""
    imgsz = imgsz or IMGSZ[design]
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]   # inputs go gray first (GRAY), see load()
    train_ds = datasets.ImageFolder(f"{data_dir}/train", transforms.Compose(
        [GRAY, transforms.RandomResizedCrop(imgsz, scale=(0.8, 1.0)), transforms.RandomHorizontalFlip(),
         transforms.RandomVerticalFlip()] + norm))
    val_ds = datasets.ImageFolder(f"{data_dir}/val", transforms.Compose([GRAY, transforms.Resize((imgsz, imgsz))] + norm))
    train_dl = torch.utils.data.DataLoader(train_ds, batch, shuffle=True, num_workers=2)
    val_dl = torch.utils.data.DataLoader(val_ds, batch, num_workers=2)

    model = build(design, len(train_ds.classes), pretrained and not init).to(device)
    if init:
        ckpt = torch.load(init, map_location=device)
        sd, new = ckpt["state_dict"], model.state_dict()
        if ckpt["classes"] != train_ds.classes:   # CICS crack/no_crack -> rig A/B/C: new output layer, keep the rest
            sd.update({k: new[k] for k in list(new)[-2:]})   # the output layer (weight, bias) is last in every design
        model.load_state_dict(sd)
    opt = torch.optim.Adam(model.parameters(), lr)
    loss_fn = nn.CrossEntropyLoss()
    path, best = weights_path(design, out), -1.0
    os.makedirs(out, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        for x, y in train_dl:
            opt.zero_grad()
            loss_fn(model(x.to(device)), y.to(device)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            correct = sum((model(x.to(device)).argmax(1).cpu() == y).sum().item() for x, y in val_dl)
        acc = correct / len(val_ds)
        print(f"{design} epoch {epoch + 1}/{epochs}  val_acc {acc:.3f}")
        if acc > best:   # keep the best epoch on val, never on test
            best = acc
            torch.save(dict(state_dict=model.state_dict(), classes=train_ds.classes, imgsz=imgsz), path)
    return path


def load(design, weights=None, imgsz=None):
    """weights=None: untrained model, only for timing/memory before the dataset exists."""
    ckpt = torch.load(weights, map_location="cpu") if weights else dict(classes=["A", "B", "C"], imgsz=imgsz or IMGSZ[design])
    classes, imgsz = ckpt["classes"], ckpt["imgsz"]
    model = build(design, len(classes), pretrained=False)
    if weights:
        model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)

    def predict(img_bgr):
        rgb = cv2.cvtColor(cv2.cvtColor(cv2.resize(img_bgr, (imgsz, imgsz)), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)
        x = (torch.from_numpy(rgb).permute(2, 0, 1).float() / 255 - mean) / std
        with torch.no_grad():
            return classes[model(x[None]).argmax(1).item()]
    return predict


def source_code(design):
    """The code a future researcher maintains for this design: [this file, the used part of its torchvision file].
    Used = every top-level class/function of the torchvision file with a line that runs while the model is built and
    predicts once, plus the imports. The rest of the file (other family members, e.g. ResNet50-152 in resnet.py, and
    the pretrained-weight metadata classes) is left out."""
    arch = os.path.join(os.path.dirname(torchvision.models.__file__), SOURCE[design])
    ran = set()

    def trace(frame, event, arg):
        if frame.f_code.co_filename == arch:
            ran.add(frame.f_lineno)
            return trace

    sys.settrace(trace)
    try:
        with torch.no_grad():
            build(design, pretrained=False).eval()(torch.zeros(1, 3, IMGSZ[design], IMGSZ[design]))
    finally:
        sys.settrace(None)
    with open(arch, encoding="utf-8") as f:
        src = f.read()
    lines, used = src.splitlines(), []
    for node in ast.parse(src).body:
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        if isinstance(node, (ast.Import, ast.ImportFrom)) or any(start <= n <= node.end_lineno for n in ran):
            used.append("\n".join(lines[start - 1:node.end_lineno]))
    with open(__file__, encoding="utf-8") as f:
        return [f.read(), "\n\n".join(used)]
