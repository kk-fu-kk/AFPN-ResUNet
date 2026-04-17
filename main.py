import os
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models.resnet import ResNet, Bottleneck
import torchvision.transforms.functional as TF

warnings.filterwarnings("ignore")
# ==========================================
# 1. 全局配置参数
# ==========================================
CONFIG = {
    # 路径设置
    "dataset_root": "dataset",
    # 日志与模型保存
    "save_dir": "checkpoints_resunet_cbam_afpn",
    "log_dir": "logs_resunet_cbam_afpn",
    "model_name_final": "resunet_cbam_afpn_final.pth",
    "model_name_best": "resunet_cbam_afpn_best.pth",
    # 训练超参数
    "batch_size": 4,
    "lr": 1e-4,
    "epochs": 150,
    "save_interval": 10,
    "num_classes": 5,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    # --- 类别权重 ---
    "class_weights": [1.5, 3.76, 0.8, 1.0, 1.0]
}

COLOR_MAP = {
    (216, 38, 40): 0,  # Sandstone
    (115, 193, 90): 1,  # Mudstone
    (136, 189, 215): 2,  # Sky
    (161, 161, 161): 3,  # Debris
    (235, 237, 143): 4  # Vegetation
}
CLASS_NAMES = ["Sandstone", "Mudstone", "Sky", "Debris", "Vegetation"]


# ==========================================
# 2. 基础模块 RE-CBAM
# ==========================================
# CBAM 注意力机制
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class CBAM(nn.Module):
    def __init__(self, planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class CBAMBottleneck(Bottleneck):

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(CBAMBottleneck, self).__init__(inplanes, planes, stride, downsample, groups,
                                             base_width, dilation, norm_layer)
        self.cbam = CBAM(planes * self.expansion)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)

        out = self.cbam(out)

        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


def resnet50_cbam(pretrained=True):
    model = ResNet(CBAMBottleneck, [3, 4, 6, 3])
    if pretrained:
        print("Loading standard ResNet50 weights into CBAM-ResNet50...")
        state_dict = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).state_dict()
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        print(f"Loaded {len(pretrained_dict)}/{len(model_dict)} keys. (CBAM layers initialized randomly)")
    return model


# ==========================================
# 3. AFPN 核心模块 (渐进特征金字塔)
# ==========================================
def BasicConv(filter_in, filter_out, kernel_size, stride=1, pad=None):
    if not pad: pad = (kernel_size - 1) // 2 if kernel_size else 0
    return nn.Sequential(OrderedDict([
        ("conv", nn.Conv2d(filter_in, filter_out, kernel_size=kernel_size, stride=stride, padding=pad, bias=False)),
        ("bn", nn.BatchNorm2d(filter_out)),
        ("relu", nn.ReLU(inplace=True)),
    ]))


class BasicBlock(nn.Module):
    def __init__(self, filter_in, filter_out):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(filter_in, filter_out, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(filter_out, momentum=0.1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(filter_out, filter_out, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(filter_out, momentum=0.1)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out


class Upsample(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super(Upsample, self).__init__()
        self.upsample = nn.Sequential(
            BasicConv(in_channels, out_channels, 1),
            nn.Upsample(scale_factor=scale_factor, mode='bilinear')
        )

    def forward(self, x): return self.upsample(x)


class Downsample_x2(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Downsample_x2, self).__init__()
        self.downsample = nn.Sequential(BasicConv(in_channels, out_channels, 2, 2, 0))

    def forward(self, x): return self.downsample(x)


class Downsample_x4(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Downsample_x4, self).__init__()
        self.downsample = nn.Sequential(BasicConv(in_channels, out_channels, 4, 4, 0))

    def forward(self, x): return self.downsample(x)


class Downsample_x8(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Downsample_x8, self).__init__()
        self.downsample = nn.Sequential(BasicConv(in_channels, out_channels, 8, 8, 0))

    def forward(self, x): return self.downsample(x)


class ASFF_2(nn.Module):
    def __init__(self, inter_dim=512):
        super(ASFF_2, self).__init__()
        self.inter_dim = inter_dim
        compress_c = 8
        self.weight_level_1 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_2 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_levels = nn.Conv2d(compress_c * 2, 2, kernel_size=1, stride=1, padding=0)
        self.conv = BasicConv(self.inter_dim, self.inter_dim, 3, 1)

    def forward(self, input1, input2):
        level_1_weight_v = self.weight_level_1(input1)
        level_2_weight_v = self.weight_level_2(input2)
        levels_weight_v = torch.cat((level_1_weight_v, level_2_weight_v), 1)
        levels_weight = F.softmax(self.weight_levels(levels_weight_v), dim=1)
        fused_out_reduced = input1 * levels_weight[:, 0:1, :, :] + input2 * levels_weight[:, 1:2, :, :]
        return self.conv(fused_out_reduced)


class ASFF_3(nn.Module):
    def __init__(self, inter_dim=512):
        super(ASFF_3, self).__init__()
        self.inter_dim = inter_dim
        compress_c = 8
        self.weight_level_1 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_2 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_3 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_levels = nn.Conv2d(compress_c * 3, 3, kernel_size=1, stride=1, padding=0)
        self.conv = BasicConv(self.inter_dim, self.inter_dim, 3, 1)

    def forward(self, input1, input2, input3):
        level_1_weight_v = self.weight_level_1(input1)
        level_2_weight_v = self.weight_level_2(input2)
        level_3_weight_v = self.weight_level_3(input3)
        levels_weight_v = torch.cat((level_1_weight_v, level_2_weight_v, level_3_weight_v), 1)
        levels_weight = F.softmax(self.weight_levels(levels_weight_v), dim=1)
        fused_out_reduced = input1 * levels_weight[:, 0:1, :, :] + input2 * levels_weight[:, 1:2, :,
                                                                            :] + input3 * levels_weight[:, 2:, :, :]
        return self.conv(fused_out_reduced)


class ASFF_4(nn.Module):
    def __init__(self, inter_dim=512):
        super(ASFF_4, self).__init__()
        self.inter_dim = inter_dim
        compress_c = 8
        self.weight_level_0 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_1 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_2 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_3 = BasicConv(self.inter_dim, compress_c, 1, 1)
        self.weight_levels = nn.Conv2d(compress_c * 4, 4, kernel_size=1, stride=1, padding=0)
        self.conv = BasicConv(self.inter_dim, self.inter_dim, 3, 1)

    def forward(self, input0, input1, input2, input3):
        level_0_weight_v = self.weight_level_0(input0)
        level_1_weight_v = self.weight_level_1(input1)
        level_2_weight_v = self.weight_level_2(input2)
        level_3_weight_v = self.weight_level_3(input3)
        levels_weight_v = torch.cat((level_0_weight_v, level_1_weight_v, level_2_weight_v, level_3_weight_v), 1)
        levels_weight = F.softmax(self.weight_levels(levels_weight_v), dim=1)
        fused_out_reduced = input0 * levels_weight[:, 0:1, :, :] + input1 * levels_weight[:, 1:2, :,
                                                                            :] + input2 * levels_weight[:, 2:3, :,
                                                                                          :] + input3 * levels_weight[:,
                                                                                                        3:, :, :]
        return self.conv(fused_out_reduced)


class BlockBody(nn.Module):
    def __init__(self, channels=[64, 128, 256, 512]):
        super(BlockBody, self).__init__()
        # Level 1
        self.blocks_scalezero1 = nn.Sequential(BasicConv(channels[0], channels[0], 1))
        self.blocks_scaleone1 = nn.Sequential(BasicConv(channels[1], channels[1], 1))
        self.blocks_scaletwo1 = nn.Sequential(BasicConv(channels[2], channels[2], 1))
        self.blocks_scalethree1 = nn.Sequential(BasicConv(channels[3], channels[3], 1))
        self.downsample_scalezero1_2 = Downsample_x2(channels[0], channels[1])
        self.upsample_scaleone1_2 = Upsample(channels[1], channels[0], 2)
        self.asff_scalezero1 = ASFF_2(channels[0])
        self.asff_scaleone1 = ASFF_2(channels[1])

        # Level 2
        self.blocks_scalezero2 = nn.Sequential(*[BasicBlock(channels[0], channels[0]) for _ in range(2)])
        self.blocks_scaleone2 = nn.Sequential(*[BasicBlock(channels[1], channels[1]) for _ in range(2)])
        self.downsample_scalezero2_2 = Downsample_x2(channels[0], channels[1])
        self.downsample_scalezero2_4 = Downsample_x4(channels[0], channels[2])
        self.downsample_scaleone2_2 = Downsample_x2(channels[1], channels[2])
        self.upsample_scaleone2_2 = Upsample(channels[1], channels[0], 2)
        self.upsample_scaletwo2_2 = Upsample(channels[2], channels[1], 2)
        self.upsample_scaletwo2_4 = Upsample(channels[2], channels[0], 4)
        self.asff_scalezero2 = ASFF_3(channels[0])
        self.asff_scaleone2 = ASFF_3(channels[1])
        self.asff_scaletwo2 = ASFF_3(channels[2])

        # Level 3
        self.blocks_scalezero3 = nn.Sequential(*[BasicBlock(channels[0], channels[0]) for _ in range(2)])
        self.blocks_scaleone3 = nn.Sequential(*[BasicBlock(channels[1], channels[1]) for _ in range(2)])
        self.blocks_scaletwo3 = nn.Sequential(*[BasicBlock(channels[2], channels[2]) for _ in range(2)])
        self.downsample_scalezero3_2 = Downsample_x2(channels[0], channels[1])
        self.downsample_scalezero3_4 = Downsample_x4(channels[0], channels[2])
        self.downsample_scalezero3_8 = Downsample_x8(channels[0], channels[3])
        self.upsample_scaleone3_2 = Upsample(channels[1], channels[0], 2)
        self.downsample_scaleone3_2 = Downsample_x2(channels[1], channels[2])
        self.downsample_scaleone3_4 = Downsample_x4(channels[1], channels[3])
        self.upsample_scaletwo3_4 = Upsample(channels[2], channels[0], 4)
        self.upsample_scaletwo3_2 = Upsample(channels[2], channels[1], 2)
        self.downsample_scaletwo3_2 = Downsample_x2(channels[2], channels[3])
        self.upsample_scalethree3_8 = Upsample(channels[3], channels[0], 8)
        self.upsample_scalethree3_4 = Upsample(channels[3], channels[1], 4)
        self.upsample_scalethree3_2 = Upsample(channels[3], channels[2], 2)
        self.asff_scalezero3 = ASFF_4(channels[0])
        self.asff_scaleone3 = ASFF_4(channels[1])
        self.asff_scaletwo3 = ASFF_4(channels[2])
        self.asff_scalethree3 = ASFF_4(channels[3])

        # Final Blocks
        self.blocks_scalezero4 = nn.Sequential(*[BasicBlock(channels[0], channels[0]) for _ in range(2)])
        self.blocks_scaleone4 = nn.Sequential(*[BasicBlock(channels[1], channels[1]) for _ in range(2)])
        self.blocks_scaletwo4 = nn.Sequential(*[BasicBlock(channels[2], channels[2]) for _ in range(2)])
        self.blocks_scalethree4 = nn.Sequential(*[BasicBlock(channels[3], channels[3]) for _ in range(2)])

    def forward(self, x):
        x0, x1, x2, x3 = x
        x0 = self.blocks_scalezero1(x0)
        x1 = self.blocks_scaleone1(x1)
        x2 = self.blocks_scaletwo1(x2)
        x3 = self.blocks_scalethree1(x3)

        scalezero = self.asff_scalezero1(x0, self.upsample_scaleone1_2(x1))
        scaleone = self.asff_scaleone1(self.downsample_scalezero1_2(x0), x1)
        x0 = self.blocks_scalezero2(scalezero)
        x1 = self.blocks_scaleone2(scaleone)

        scalezero = self.asff_scalezero2(x0, self.upsample_scaleone2_2(x1), self.upsample_scaletwo2_4(x2))
        scaleone = self.asff_scaleone2(self.downsample_scalezero2_2(x0), x1, self.upsample_scaletwo2_2(x2))
        scaletwo = self.asff_scaletwo2(self.downsample_scalezero2_4(x0), self.downsample_scaleone2_2(x1), x2)
        x0 = self.blocks_scalezero3(scalezero)
        x1 = self.blocks_scaleone3(scaleone)
        x2 = self.blocks_scaletwo3(scaletwo)

        scalezero = self.asff_scalezero3(x0, self.upsample_scaleone3_2(x1), self.upsample_scaletwo3_4(x2),
                                         self.upsample_scalethree3_8(x3))
        scaleone = self.asff_scaleone3(self.downsample_scalezero3_2(x0), x1, self.upsample_scaletwo3_2(x2),
                                       self.upsample_scalethree3_4(x3))
        scaletwo = self.asff_scaletwo3(self.downsample_scalezero3_4(x0), self.downsample_scaleone3_2(x1), x2,
                                       self.upsample_scalethree3_2(x3))
        scalethree = self.asff_scalethree3(self.downsample_scalezero3_8(x0), self.downsample_scaleone3_4(x1),
                                           self.downsample_scaletwo3_2(x2), x3)

        scalezero = self.blocks_scalezero4(scalezero)
        scaleone = self.blocks_scaleone4(scaleone)
        scaletwo = self.blocks_scaletwo4(scaletwo)
        scalethree = self.blocks_scalethree4(scalethree)

        return scalezero, scaleone, scaletwo, scalethree


class AFPN(nn.Module):
    def __init__(self, in_channels, out_channels=256):
        super(AFPN, self).__init__()
        self.hidden_dim = 128
        # 将 RCB-E1~E4 的不同通道数全部压缩到 128
        self.conv0 = BasicConv(in_channels[0], self.hidden_dim, 1)
        self.conv1 = BasicConv(in_channels[1], self.hidden_dim, 1)
        self.conv2 = BasicConv(in_channels[2], self.hidden_dim, 1)
        self.conv3 = BasicConv(in_channels[3], self.hidden_dim, 1)

        self.body = nn.Sequential(BlockBody([self.hidden_dim] * 4))

        # Output
        self.conv00 = BasicConv(self.hidden_dim, out_channels, 1)
        self.conv11 = BasicConv(self.hidden_dim, out_channels, 1)
        self.conv22 = BasicConv(self.hidden_dim, out_channels, 1)
        self.conv33 = BasicConv(self.hidden_dim, out_channels, 1)

    def forward(self, x):
        x0, x1, x2, x3 = x  # 对应 E1, E2, E3, E4
        # 降维
        x0 = self.conv0(x0)  # C1
        x1 = self.conv1(x1)  # C2
        x2 = self.conv2(x2)  # C3
        x3 = self.conv3(x3)  # C4
        # 融合
        out0, out1, out2, out3 = self.body([x0, x1, x2, x3])
        # 升维
        out0 = self.conv00(out0)  # P4
        out1 = self.conv11(out1)  # P3
        out2 = self.conv22(out2)  # P2
        out3 = self.conv33(out3)  # P1
        return out0, out1, out2, out3


# 解码器组件 (UpBlock)对应(Dec1 ~ Dec4)
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x): return self.conv(x)


class UpBlock(nn.Module):
    # 对应Dec1, Dec2, Dec3, Dec4。Up(上采样) -> Concat(拼接) -> Conv(卷积融合)
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        if x.size(2) != skip.size(2) or x.size(3) != skip.size(3):
            x = F.interpolate(x, size=(skip.size(2), skip.size(3)), mode='bilinear', align_corners=True)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class SymmetricResUNet_CBAM_AFPN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        # 1. 初始化带 Backbone
        base = resnet50_cbam(pretrained=True)
        # [IFES 模块]
        # 对应 ResNet 初始层: 7x7 Conv, stride 2 -> H/2
        self.ifes = nn.Sequential(base.conv1, base.bn1, base.relu)  # -> (B, 64, H/2, W/2)
        # 3x3 MaxPool, stride 2 -> H/4
        self.pool = base.maxpool
        self.enc1 = base.layer1  # -> (B, 256, H/4, W/4)  [含CBAM]
        self.enc2 = base.layer2  # -> (B, 512, H/8, W/8)  [含CBAM]
        self.enc3 = base.layer3  # -> (B, 1024, H/16, W/16) [含CBAM]
        self.enc4 = base.layer4  # -> (B, 2048, H/32, W/32) [含CBAM]

        # 2. AFPN 融合模块
        self.afpn = AFPN(in_channels=[256, 512, 1024, 2048], out_channels=256)

        # 3. Decoder
        self.dec1 = UpBlock(in_channels=256, skip_channels=256, out_channels=256)
        self.dec2 = UpBlock(in_channels=256, skip_channels=256, out_channels=128)
        self.dec3 = UpBlock(in_channels=128, skip_channels=256, out_channels=64)
        self.dec4 = UpBlock(in_channels=64, skip_channels=64, out_channels=64)

        # Final Output
        self.final_up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        # 1.Encoder(CBAM Refined)
        x_ifes = self.ifes(x)  # -> (B, 64, 256, 256) [IFES, H/2]

        x_down = self.pool(x_ifes)  # -> (B, 64, 128, 128) [Down, H/4]

        x1 = self.enc1(x_down)  # -> (B, 256, 128, 128) [RCB-E1]
        x2 = self.enc2(x1)  # -> (B, 512, 64, 64)   [RCB-E2]
        x3 = self.enc3(x2)  # -> (B, 1024, 32, 32)  [RCB-E3]
        x4 = self.enc4(x3)  # -> (B, 2048, 16, 16)  [RCB-E4]

        # 2.AFPN Fusion
        f1, f2, f3, f4 = self.afpn([x1, x2, x3, x4])

        # 3. Decoder
        d1 = self.dec1(f4, f3)  # -> (B, 256, 32, 32)
        d2 = self.dec2(d1, f2)  # -> (B, 128, 64, 64)
        d3 = self.dec3(d2, f1)  # -> (B, 64, 128, 128)
        d4 = self.dec4(d3, x_ifes)  # -> (B, 64, 256, 256)

        # 4.Output
        out = self.final_up(d4)  # -> (B, 64, 512, 512)
        out = self.final_conv(out)  # -> (B, num_classes, 512, 512)
        return out


# ==========================================
# 5. 辅助函数与训练流程
# ==========================================
class SimplifiedGeologicalLoss(nn.Module):
    def __init__(self, class_weights, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.ce = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, logits, targets, current_epoch=0):
        loss_ce = self.ce(logits, targets)
        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()
        intersection = (probs * targets_one_hot).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        dice_score = (2. * intersection + 1e-5) / (union + 1e-5)
        loss_dice = 1 - dice_score.mean()
        return loss_ce + 0.5 * loss_dice


def calculate_metrics(pred, target, num_classes):
    pred, target = pred.view(-1), target.view(-1)
    tp = torch.zeros(num_classes).to(pred.device)
    fp = torch.zeros(num_classes).to(pred.device)
    fn = torch.zeros(num_classes).to(pred.device)
    for c in range(num_classes):
        p_idx, t_idx = (pred == c), (target == c)
        tp[c] = (p_idx & t_idx).sum().float()
        fp[c] = (p_idx & ~t_idx).sum().float()
        fn[c] = (~p_idx & t_idx).sum().float()
    return tp, fp, fn


class ExperimentLogger:
    def __init__(self, log_dir, class_names):
        self.log_dir = log_dir
        self.excel_dir = os.path.join(log_dir, "excel_records")
        self.plot_dir = os.path.join(log_dir, "plots_summary")
        self.class_plot_dir = os.path.join(self.plot_dir, "class_specific_f1")

        os.makedirs(self.excel_dir, exist_ok=True)
        os.makedirs(self.plot_dir, exist_ok=True)
        os.makedirs(self.class_plot_dir, exist_ok=True)

        self.class_names = class_names

        # 初始化训练/验证历史记录
        self.history = {
            "epoch": [], "lr": [],
            "train_loss": [], "train_acc": [], "train_miou": [], "train_litho_miou": [],
            "val_loss": [], "val_acc": [], "val_miou": [], "val_litho_miou": []
        }

        # 初始化每个类别的详细指标记录
        for phase in ["train", "val"]:
            for name in class_names:
                self.history[f"{phase}_{name}_f1"] = []
                self.history[f"{phase}_{name}_precision"] = []
                self.history[f"{phase}_{name}_recall"] = []
                self.history[f"{phase}_{name}_iou"] = []
                self.history[f"{phase}_{name}_dsc"] = []

        # 初始化测试集历史记录
        self.test_history = {
            "loss": [], "acc": [], "miou": [], "litho_miou": []
        }

        for name in class_names:
            self.test_history[f"{name}_f1"] = []
            self.test_history[f"{name}_precision"] = []
            self.test_history[f"{name}_recall"] = []
            self.test_history[f"{name}_iou"] = []
            self.test_history[f"{name}_dsc"] = []

    def update(self, epoch, lr, train_metrics, val_metrics):
        self.history["epoch"].append(epoch)
        self.history["lr"].append(lr)
        self.history["train_loss"].append(train_metrics["loss"])
        self.history["train_acc"].append(train_metrics["acc"])
        self.history["train_miou"].append(train_metrics["miou"])
        self.history["train_litho_miou"].append(train_metrics["lithology_miou"])

        self.history["val_loss"].append(val_metrics["loss"])
        self.history["val_acc"].append(val_metrics["acc"])
        self.history["val_miou"].append(val_metrics["miou"])
        self.history["val_litho_miou"].append(val_metrics["lithology_miou"])

        for i, name in enumerate(self.class_names):
            tp, tr, tf1, tiou, tdsc = train_metrics["class_scores"][i]
            self.history[f"train_{name}_precision"].append(tp)
            self.history[f"train_{name}_recall"].append(tr)
            self.history[f"train_{name}_f1"].append(tf1)
            self.history[f"train_{name}_iou"].append(tiou)
            self.history[f"train_{name}_dsc"].append(tdsc)

            vp, vr, vf1, viou, vdsc = val_metrics["class_scores"][i]
            self.history[f"val_{name}_precision"].append(vp)
            self.history[f"val_{name}_recall"].append(vr)
            self.history[f"val_{name}_f1"].append(vf1)
            self.history[f"val_{name}_iou"].append(viou)
            self.history[f"val_{name}_dsc"].append(vdsc)

    def save_excel(self):
        pd.DataFrame(self.history).to_excel(os.path.join(self.excel_dir, "training_log.xlsx"), index=False)

    def save_test_excel(self, test_metrics):
        self.test_history["loss"].append(test_metrics["loss"])
        self.test_history["acc"].append(test_metrics["acc"])
        self.test_history["miou"].append(test_metrics["miou"])
        self.test_history["litho_miou"].append(test_metrics["lithology_miou"])

        for i, name in enumerate(self.class_names):
            p, r, f1, iou, dsc_val = test_metrics["class_scores"][i]
            self.test_history[f"{name}_precision"].append(p)
            self.test_history[f"{name}_recall"].append(r)
            self.test_history[f"{name}_f1"].append(f1)
            self.test_history[f"{name}_iou"].append(iou)
            self.test_history[f"{name}_dsc"].append(dsc_val)
        pd.DataFrame(self.test_history).to_excel(os.path.join(self.excel_dir, "test_log.xlsx"), index=False)

    def plot_curves(self):
        epochs = self.history["epoch"]
        if not epochs: return

        plt.figure(figsize=(18, 5))

        # Loss Curve
        plt.subplot(1, 3, 1)
        plt.plot(epochs, self.history["train_loss"], 'r-', label='Train')
        plt.plot(epochs, self.history["val_loss"], 'b--', label='Val')
        plt.title('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Accuracy Curve
        plt.subplot(1, 3, 2)
        plt.plot(epochs, self.history["train_acc"], 'r-', label='Train')
        plt.plot(epochs, self.history["val_acc"], 'b--', label='Val')
        plt.title('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # mIoU Curve
        plt.subplot(1, 3, 3)
        plt.plot(epochs, self.history["train_litho_miou"], 'r-', label='Train Litho')
        plt.plot(epochs, self.history["val_litho_miou"], 'b*-', label='Val Litho')
        plt.title('mIoU')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(self.plot_dir, "training_metrics.png"), dpi=150)
        plt.close()

        # Class specific F1 Curves
        for name in self.class_names:
            plt.figure(figsize=(8, 6))
            plt.plot(epochs, self.history[f"train_{name}_f1"], 'r-')
            plt.plot(epochs, self.history[f"val_{name}_f1"], 'b*-')
            plt.title(f'F1: {name}')
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(self.class_plot_dir, f"f1_curve_{name}.png"), dpi=100)
            plt.close()


def rgb_to_mask_robust(img_np):
    h, w, _ = img_np.shape
    mask = np.zeros((h, w), dtype=np.int64)
    img_np = img_np.astype(np.int16)
    for rgb, class_id in COLOR_MAP.items():
        diff = np.abs(img_np - np.array(rgb, dtype=np.int16)).sum(axis=-1)
        mask[diff < 30] = class_id
    return mask


class LithologyDataset(Dataset):
    def __init__(self, root_split_dir, mode='train'):
        self.img_dir = os.path.join(root_split_dir, "images")
        self.mask_dir = os.path.join(root_split_dir, "masks")
        self.mode = mode
        self.file_list = [f for f in os.listdir(self.img_dir) if f.lower().endswith(('.png', '.jpg'))]
        self.normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.color_jitter = transforms.ColorJitter(0.3, 0.3, 0.2, 0.1)

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_name = self.file_list[idx]
        mask_name = os.path.splitext(img_name)[0] + ".png"
        if not os.path.exists(os.path.join(self.mask_dir, mask_name)):
            mask_name = os.path.splitext(img_name)[0] + ".jpg"
        image = Image.open(os.path.join(self.img_dir, img_name)).convert("RGB")
        mask = Image.open(os.path.join(self.mask_dir, mask_name)).convert("RGB")
        if self.mode == 'train':
            if random.random() > 0.5: image = TF.hflip(image); mask = TF.hflip(mask)
            if random.random() > 0.5: image = TF.vflip(image); mask = TF.vflip(mask)
            image = self.color_jitter(image)
        return self.normalize(TF.to_tensor(image)), torch.from_numpy(rgb_to_mask_robust(np.array(mask))).long()


def run_epoch(model, dataloader, optimizer, criterion, device, num_classes, mode='train', epoch_idx=0):
    if mode == 'train':
        model.train()
    else:
        model.eval()

    total_loss, total_acc, total_pixels = 0, 0, 0
    epoch_tp = torch.zeros(num_classes).to(device)
    epoch_fp = torch.zeros(num_classes).to(device)
    epoch_fn = torch.zeros(num_classes).to(device)

    pbar = tqdm(dataloader, desc=mode.upper(), leave=False)
    for imgs, masks in pbar:
        imgs, masks = imgs.to(device), masks.to(device)
        if mode == 'train':
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, masks, epoch_idx)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                out = model(imgs)
                loss = criterion(out, masks, epoch_idx)

        total_loss += loss.item()
        preds = torch.argmax(out, dim=1)
        total_acc += (preds == masks).sum().item()
        total_pixels += masks.numel()

        with torch.no_grad():
            tp, fp, fn = calculate_metrics(preds, masks, num_classes)
            epoch_tp += tp
            epoch_fp += fp
            epoch_fn += fn
        pbar.set_postfix(loss=loss.item())

    eps = 1e-6
    class_iou = epoch_tp / (epoch_tp + epoch_fp + epoch_fn + eps)
    precision = epoch_tp / (epoch_tp + epoch_fp + eps)
    recall = epoch_tp / (epoch_tp + epoch_fn + eps)
    f1 = 2 * (precision * recall) / (precision + recall + eps)
    dsc = (2 * epoch_tp) / (2 * epoch_tp + epoch_fp + epoch_fn + eps)

    # 确保此处返回 5 个元素，和解包处完美对应
    class_metrics = [(precision[i].item(), recall[i].item(), f1[i].item(), class_iou[i].item(), dsc[i].item()) for i in
                     range(num_classes)]

    return {
        "loss": total_loss / len(dataloader),
        "acc": total_acc / total_pixels,
        "miou": class_iou.mean().item(),
        "lithology_miou": class_iou[[0, 1]].mean().item(),
        "class_scores": class_metrics
    }


# ==========================================
# 6. 主程序
# ==========================================
def main():
    os.makedirs(CONFIG["save_dir"], exist_ok=True)
    if not os.path.exists(CONFIG["dataset_root"]): return print("Dataset not found!")

    ds_train = LithologyDataset(os.path.join(CONFIG["dataset_root"], "train"), 'train')
    ds_val = LithologyDataset(os.path.join(CONFIG["dataset_root"], "val"), 'val')
    ds_test = LithologyDataset(os.path.join(CONFIG["dataset_root"], "test"), 'test')

    dl_train = DataLoader(ds_train, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True)
    dl_val = DataLoader(ds_val, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=2)
    dl_test = DataLoader(ds_test, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=2)

    print(f"Initializing Model on {CONFIG['device']}...")
    model = SymmetricResUNet_CBAM_AFPN(num_classes=CONFIG["num_classes"]).to(CONFIG["device"])
    criterion = SimplifiedGeologicalLoss(torch.tensor(CONFIG["class_weights"]).float().to(CONFIG["device"]),
                                         CONFIG["num_classes"])
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=1e-4)
    logger = ExperimentLogger(CONFIG["log_dir"], CLASS_NAMES)
    best_val_litho_miou = 0.0

    print(f"\n--- Start Training ({CONFIG['epochs']} Epochs) ---")
    for epoch in range(CONFIG["epochs"]):
        print(f"\n[Epoch {epoch + 1}/{CONFIG['epochs']}]")
        train_res = run_epoch(model, dl_train, optimizer, criterion, CONFIG["device"], CONFIG["num_classes"], 'train',
                              epoch)
        val_res = run_epoch(model, dl_val, None, criterion, CONFIG["device"], CONFIG["num_classes"], 'val', epoch)
        logger.update(epoch + 1, optimizer.param_groups[0]['lr'], train_res, val_res)

        print(f"  Train Loss: {train_res['loss']:.4f} | Litho mIoU: {train_res['lithology_miou']:.4f}")
        print(f"  Val   Loss: {val_res['loss']:.4f} | Litho mIoU: {val_res['lithology_miou']:.4f}")
        print("-" * 80)
        print(f"  {'Class':<12} | {'F1':<8} | {'IoU':<8} | {'DSC':<8}")
        print("-" * 80)
        for i, name in enumerate(CLASS_NAMES):
            _, _, f1, iou, dsc_val = val_res['class_scores'][i]
            print(f"  {name:<12} | {f1:.4f}   | {iou:.4f}   | {dsc_val:.4f}")
        print("-" * 80)

        if val_res['lithology_miou'] > best_val_litho_miou:
            best_val_litho_miou = val_res['lithology_miou']
            torch.save(model.state_dict(), os.path.join(CONFIG["save_dir"], CONFIG["model_name_best"]))
            print(f"  [*] Best Model Saved")

        if (epoch + 1) % CONFIG["save_interval"] == 0:
            logger.save_excel()
            torch.save(model.state_dict(), os.path.join(CONFIG["save_dir"], f"model_epoch_{epoch + 1}.pth"))

    torch.save(model.state_dict(), os.path.join(CONFIG["save_dir"], CONFIG["model_name_final"]))
    logger.save_excel()

    logger.plot_curves()

    print("\n--- Final Evaluation on Test Set ---")
    model.load_state_dict(torch.load(os.path.join(CONFIG["save_dir"], CONFIG["model_name_best"])))
    test_res = run_epoch(model, dl_test, None, criterion, CONFIG["device"], CONFIG["num_classes"], 'test')
    logger.save_test_excel(test_res)

    print(f"Final Litho mIoU: {test_res['lithology_miou']:.4f}")
    for i, name in enumerate(CLASS_NAMES):
        _, _, f1, iou, dsc_val = test_res['class_scores'][i]
        print(f"{name:<12}: F1={f1:.4f}, IoU={iou:.4f}, DSC={dsc_val:.4f}")
    print(f"\nTraining complete. Check logs in: {CONFIG['log_dir']}")


if __name__ == "__main__":
    main()