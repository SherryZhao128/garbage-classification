from garbage_cv.common import ROOT
import torch
from torch import nn
from torchvision import models, transforms

__all__ = ["MODEL_NAMES", "make_model", "make_transform"]
MODEL_NAMES = ["resnet18", "resnet50", "densenet121", "mobilenet_v3_large", "efficientnet_b0"]

def make_model(name, classes, pretrained=True):
    if name not in MODEL_NAMES:
        raise ValueError(name)
    model = getattr(models, name)(weights="DEFAULT" if pretrained else None)
    if name.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, classes)
    elif name == "densenet121":
        model.classifier = nn.Linear(model.classifier.in_features, classes)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, classes)
    return model

def make_transform(training=False, strong=False, size=224):
    operations = []
    if training:
        operations += [transforms.RandomResizedCrop(size, scale=(0.7, 1.0)),
                       transforms.RandomHorizontalFlip()]
        if strong:
            operations += [transforms.ColorJitter(0.3, 0.3, 0.2, 0.05),
                           transforms.RandomRotation(15)]
    else:
        operations += [transforms.Resize(round(size * 256 / 224)), transforms.CenterCrop(size)]
    operations += [transforms.ToTensor(),
                   transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    if training and strong:
        operations += [transforms.RandomErasing(p=0.25, scale=(0.02, 0.12))]
    return transforms.Compose(operations)