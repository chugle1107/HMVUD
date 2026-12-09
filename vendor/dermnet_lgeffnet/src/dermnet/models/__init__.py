from dermnet.models.baselines import ResNet18Meta, ResNet18Scratch, SimpleCNN
from dermnet.models.dermnet import DermNet
from dermnet.models.lgeffnet import LGEffNet

MODELS = {
    "simplecnn": SimpleCNN,
    "resnet18": ResNet18Scratch,
    "resnet18meta": ResNet18Meta,
    "resnet34meta": lambda num_classes, **kw: ResNet18Meta(num_classes, arch="resnet34", **kw),
    "effb0meta": lambda num_classes, **kw: ResNet18Meta(num_classes, arch="efficientnet_b0", **kw),
    "mnv3meta": lambda num_classes, **kw: ResNet18Meta(num_classes, arch="mobilenet_v3_large", **kw),
    "dermnet": DermNet,
    "lgeffnet": LGEffNet,  # mô hình 2: EfficientNet-B2 + mask-guided SE (E18)
}


def build_model(cfg: dict, num_classes: int):
    name = cfg["name"]
    if name not in MODELS:
        raise ValueError(f"Model '{name}' không tồn tại. Có: {list(MODELS)}")
    kwargs = {k: v for k, v in cfg.items() if k != "name"}
    return MODELS[name](num_classes=num_classes, **kwargs)
