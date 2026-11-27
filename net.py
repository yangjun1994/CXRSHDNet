
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import SelectAdaptivePool2d

import timm
import timm.models.swin_transformer as swin
from torchvision import models
from timm.layers import SelectAdaptivePool2d
from torchvision.models import *

'''
class Resnet4_all(nn.Module):
    def __init__(self, dim = 64, num_classes= 8, freeze = False):
        super(Resnet4_all, self).__init__()
        self.model, _, preprocess = open_clip.create_model_and_transforms('RN50x4', pretrained='openai')
        self.mlp = nn.Sequential(nn.Linear(dim, 128),
                                  nn.ReLU(),
                                  nn.Linear(128, num_classes),
                                  nn.Softmax(dim=1))
        self.mlp  = nn.Sequential(
                                nn.Linear(1024, 512),
                                nn.ReLU(),
                                nn.Linear(512, num_classes))
    def forward(self, x):
        latent_x = self.model(x)
        pred = self.mlp(latent_x)
        return pred,latent_x

'''

'''
from torchvision.models.video import swin3d_t, swin3d_b,swin3d_s
from torchvision.models import vit_l_16,vit_b_16

class vit(nn.Module):
    def __init__(self,image_size=1024,num_classes = 4,image_name = 'vit_b_16'):
        super().__init__()
        if image_name == 'vit_b_16':
            self.vit = vit_b_16(image_size=image_size,num_classes = num_classes)
            self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        pred = self.vit(x.repeat(1,3,1,1))
        return pred

class swin(nn.Module):
    def __init__(self,video_name = 'swin3d_t',image_name = 'vit_b_16',num_classes = 10):
        super().__init__()
        if video_name == 'swin3d_t':
            self.vst = swin3d_t(num_classes = num_classes)
        if video_name == 'swin3d_s':
            self.vst = swin3d_s(num_classes = num_classes)
        if video_name == 'swin3d_b':
            self.vst = swin3d_b(num_classes = num_classes)
        if image_name == 'vit_b_16':
            self.vit = vit_b_16(image_size=256,num_classes = num_classes)
        self.mlp_lge = nn.Sequential(nn.Linear(30, 10),
                                  nn.ReLU(),
                                  nn.Linear(10, 10),
                                  nn.Sigmoid())

        self.mlp_cine = nn.Sequential(nn.Linear(30, 10),
                                  nn.ReLU(),
                                  nn.Linear(10, 10),
                                  nn.Sigmoid())
        self.mlp_co = nn.Sequential(nn.Linear(24, 100),
                                  nn.ReLU(),
                                  nn.Linear(100, 10),
                                  nn.Sigmoid())
        self.mlp = nn.Sequential(nn.Linear(10, 10),
                                  nn.ReLU(),
                                  nn.Linear(10, 2))
    def forward(self, x,y,z):
        fea_lge = []
        for i in range(3):
            fea_l = self.vit(x[:,:,i,:,:].repeat(1,3,1,1))
            fea_lge.append(fea_l)
            #print(torch.mean(x[:,:,i,::]))
            print(fea_l)
        fea_lge = torch.cat(fea_lge, dim=1)
        print(fea_lge)
        fea_lge = self.mlp_lge(fea_lge)

        # fea_cine = []
        # for i in range(3):
        #     fea_c = self.vst(y[:,:,:,5*i,:,:].repeat(1,3,1,1,1))
        #     fea_cine.append(fea_c)
        # fea_cine = torch.cat(fea_cine, dim = 1)
        # fea_cine = self.mlp_cine(fea_cine)
        # fea_co = self.mlp_co(z)
        #
        #
        # #feat = torch.cat((fea_lge, fea_cine, fea_co), dim=1)
        # feat = fea_cine
        feat = fea_lge
        pred = self.mlp(feat)
        return pred


class VST(nn.Module):
    def __init__(self, config,  img_size = 256, in_chans=1,patch_size=16, depth =3,  in_features = 5* 16 * 16 * 16):
        super(VST, self).__init__()
        self.VST = SwinTransformer3D(in_chans = 1,patch_size=(2, 16, 16))

        self.flatten = nn.Flatten()
        self.mlp = nn.Sequential(nn.Linear(20, 10),
                                  nn.ReLU(),
                                  nn.Linear(10, 2))

    def forward(self, input,y,z):
        fea= self.VST_LGE(input)
        pred =  self.mlp(fea)
        return pred
'''

'''
class vit(nn.Module):
    def __init__(self, dim=1000,num_classes = 10, freeze = False,train_classes=None):
        super(vit, self).__init__()
        self.model = create_model('vit_base_patch16_224', pretrained=False)
        self.mlp = nn.Sequential(nn.Linear(1000, 10),
                                  nn.ReLU(),
                                  nn.Linear(10, num_classes),
                                  nn.Softmax())
    def forward(self, x):
        x = x.repeat(1,3,1,1)
        latent_x = self.model(x)
        pred = self.mlp(latent_x)
        return pred, latent_x


class ResNet(nn.Module):
    def __init__(self, dim = 512, num_classes= 8, freeze = False,train_classes=None):
        super(ResNet, self).__init__()
        self.model = resnet152(spatial_dims =2, n_input_channels = 1, num_classes = dim)

        self.mlp = nn.Sequential(nn.Linear(dim, 128),
                                  nn.ReLU(),
                                  nn.Linear(128, num_classes))
    def forward(self, x):
        latent_x = self.model(x)
        pred = self.mlp(latent_x)
        return pred,latent_x
'''

'''
config = SwinConfig(
    image_size=224,
    num_labels=10,  # 你的分类数
    embed_dim=96,
    depths=[2, 2, 6, 2],
    num_heads=[3, 6, 12, 24],
    window_size=7,
    drop_path_rate=0.2,
)

# 初始化模型（不加载预训练权重）
model = SwinForImageClassification(config)
'''

'''
class FPNDecoder(nn.Module):
    def __init__(self, in_channels, out_channels=256):
        """
        in_channels: list, 每个 stage 的通道数 [C1,C2,C3,C4]
        out_channels: 统一输出的通道数
        """
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in in_channels
        ])
        self.fpn_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in in_channels
        ])

    def forward(self, features):
        # features: list of [B,C,H,W], 从 C1~C4
        laterals = [l_conv(f) for l_conv, f in zip(self.lateral_convs, features)]
        # 从深到浅逐层上采样 + 融合
        for i in range(len(laterals)-1, 0, -1):
            laterals[i-1] += F.interpolate(laterals[i], size=laterals[i-1].shape[-2:], mode="nearest")
        outs = [fpn_conv(l) for fpn_conv, l in zip(self.fpn_convs, laterals)]
        return outs  # list of [B,out,H,W]
'''


class ConvBlock(nn.Module):
    """传统 UNet 风格：Conv-BN-ReLU ×2"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class SwinUNetDecoder(nn.Module):
    def __init__(self, in_channels_list, decoder_channels=256, num_classes=1):
        super().__init__()
        assert len(in_channels_list) == 4
        C1, C2, C3, C4 = in_channels_list

        self.conv4 = ConvBlock(C4, decoder_channels)

        # 逐层上采样
        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv3 = ConvBlock(decoder_channels + C3, decoder_channels)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv2 = ConvBlock(decoder_channels + C2, decoder_channels)

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv1 = ConvBlock(decoder_channels + C1, decoder_channels)

        # --- 新增：从 E1 (56x56) 恢复到 224x224 ---
        # 由于 E1 通常是 4 倍下采样结果，我们需要上采样 4 倍
        self.final_up = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)

        # 最终分类头
        self.classifier = nn.Conv2d(decoder_channels, num_classes, kernel_size=1)

    def forward(self, features):
        E1, E2, E3, E4 = features  # 分辨率由高到低

        # 处理最深层
        x = self.conv4(E4)

        x = self.up3(x)
        x = torch.cat([x, E3], dim=1)
        x = self.conv3(x)

        x = self.up2(x)
        x = torch.cat([x, E2], dim=1)
        x = self.conv2(x)

        x = self.up1(x)
        x = torch.cat([x, E1], dim=1)
        x = self.conv1(x)

        x = self.final_up(x)
        seg_logits = self.classifier(x)
        return seg_logits

'''
class SwinTransformer(swin.SwinTransformer):
    def __init__(self, num_classes_list, projector_features=None, use_mlp=False, freeze_parts = None,
                 seg_classes = 0, seg_channels=256, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert num_classes_list is not None

        self.freeze_parts = freeze_parts if freeze_parts is not None else []
        self.projector = None
        if projector_features:
            encoder_features = self.num_features
            self.num_features = projector_features
            if use_mlp:
                self.projector = nn.Sequential(nn.Linear(encoder_features, self.num_features), nn.ReLU(inplace=True),
                                               nn.Linear(self.num_features, self.num_features))
            else:
                self.projector = nn.Linear(encoder_features, self.num_features)
        self.multi_heads = []
        for num_classes in num_classes_list:
            self.multi_heads.append(nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity())
        self.multi_heads = nn.ModuleList(self.multi_heads)
        self.global_pool =SelectAdaptivePool2d(1,flatten=True)
        # -------- 分割头 ----------
        self.seg_head = None
        if seg_classes > 0:
            # 用简单的 1x1 Conv + 上采样
            self.seg_head = nn.Sequential(
                nn.Conv2d(1024, seg_channels, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(seg_channels, seg_classes, kernel_size=1)
            )

        self.freeze_backbone()


    def freeze_backbone(self):
        if "all" in self.freeze_parts:
            for p in self.parameters():
                p.requires_grad = False
            return
        if "embed" in self.freeze_parts:
            for name, p in self.named_parameters():
                if name.startswith(("patch_embed", "absolute_pos_embed")):
                    p.requires_grad = False
        if "layers" in self.freeze_parts:
            for name, p in self.named_parameters():
                if name.startswith("layers"):
                    p.requires_grad = False
        if "norm" in self.freeze_parts:
            for name, p in self.named_parameters():
                if name.startswith("norm"):
                    p.requires_grad = False


        if "encoder" in self.freeze_parts:
            # 1. 先把所有参数都设为不训练
            for p in self.parameters():
                p.requires_grad = False

            # 2. 解锁 Swin encoder 的最后两个 stage
            #    这里假设 self.layers 是 nn.ModuleList([...])
            if hasattr(self, "layers"):
                for layer in self.layers[-1:]:
                    for p in layer.parameters():
                        p.requires_grad = True

            # 3. projector 保持可训练（MLP / Linear）
            if self.projector is not None:
                for p in self.projector.parameters():
                    p.requires_grad = True

            # 4. 分类头 multi_heads 保持可训练
            for head in self.multi_heads:
                for p in head.parameters():
                    p.requires_grad = True

            # 5. 分割头根据需要：一般希望它也是可训练的
            if self.seg_head is not None:
                for p in self.seg_head.parameters():
                    p.requires_grad = True

    def forward(self, x, head_n=None,return_seg=False):
        fea = self.forward_features(x)
        B, H, W, C = fea.shape
        k_feature = fea.view(B, H * W, C)
        x_cls = fea.permute(0, 3, 1, 2)
        x_cls = self.global_pool(x_cls)
        if self.projector:
            x_cls = self.projector(x_cls)
        if head_n is not None:
            #return x_cls, self.multi_heads[head_n](x_cls)
            cls_out = (x_cls, self.multi_heads[head_n](x_cls))
        else:
            #return k_feature, [head(x) for head in self.multi_heads]
            cls_out = (k_feature, [head(x_cls) for head in self.multi_heads])
        # ---- 分割分支 ----
        seg_out = None
        if return_seg and self.seg_head is not None:
            seg_feat = fea.permute(0, 3, 1, 2)  # [B,C,H,W]
            seg_out = self.seg_head(seg_feat)   # [B, seg_classes, H, W]
            # 上采样回输入大小
            seg_out = F.interpolate(seg_out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return cls_out, seg_out
    def generate_embeddings(self, x, after_proj=True):
        x = self.forward_features(x)
        if after_proj:
            x = self.projector(x)
        return x
'''

'''
class ViTTransformer(vit.VisionTransformer):
    """
    与你的 Swin 子类保持相似的使用方式：
    - num_classes_list: 多任务分类头的类别数列表（<=0 用 Identity）
    - projector_features: 若给定则将全局向量映射到该维度（线性或两层 MLP）
    - use_mlp: projector 是否使用 MLP
    - seg_classes/seg_channels: 分割头配置（简单 1x1 Conv + 上采样）
    - 其他 ViT 超参通过 *args, **kwargs 传给 VisionTransformer（如 img_size, patch_size, embed_dim, depth, num_heads 等）
    """
    def __init__(self, num_classes_list, projector_features=None, use_mlp=False,
                 freeze_parts = None, seg_classes=0, seg_channels=256, *args, **kwargs):
        super().__init__(*args, **kwargs)  # 调用 timm VisionTransformer 的构造
        assert num_classes_list is not None

        self.freeze_parts = freeze_parts if freeze_parts is not None else []
        # ViT 的主干特征维度
        encoder_features = self.num_features  # 通常等于 embed_dim
        self.projector = None
        self.num_features = encoder_features
        if projector_features:
            self.num_features = projector_features
            if use_mlp:
                self.projector = nn.Sequential(
                    nn.Linear(encoder_features, projector_features),
                    nn.ReLU(inplace=True),
                    nn.Linear(projector_features, projector_features)
                )
            else:
                self.projector = nn.Linear(encoder_features, projector_features)

        # 多任务分类头
        self.multi_heads = nn.ModuleList([
            nn.Linear(self.num_features, n) if n > 0 else nn.Identity()
            for n in num_classes_list
        ])

        # 分割头（把 patch tokens 还原为 [B,C,H,W] 后做 1x1 conv）
        self.seg_head = None
        if seg_classes > 0:
            self.seg_head = nn.Sequential(
                nn.Conv2d(encoder_features, seg_channels, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(seg_channels, seg_classes, kernel_size=1)
            )

        self.freeze_backbone()

    # ---------- 内部：拿到“规范化后的所有 tokens”（含 cls） ----------
    def _forward_tokens(self, x):
        """
        返回:
          x_all: [B, 1+N, C]，包含 cls token 的所有 tokens（已过 norm）
          grid:  (H, W) patch 网格大小
        """
        x = self.patch_embed(x)
        B, N, C = x.shape
        if self.cls_token is not None:
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x = torch.cat((cls_tokens, x), dim=1)
        if self.pos_embed is not None:
            # pos_embed: [1, 1+N, C] 或 [1, N, C]（timm 已处理形状，直接相加）
            x = x + self.pos_embed
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        grid = self.patch_embed.grid_size  # (H, W)
        return x, grid

    def freeze_backbone(self):
        if "all" in self.freeze_parts:
            for p in self.parameters():
                p.requires_grad = False
            return

        if "embed" in self.freeze_parts:
            for name, p in self.named_parameters():
                if name.startswith(("patch_embed", "pos_embed", "cls_token")):
                    p.requires_grad = False

        if "blocks" in self.freeze_parts:
            for name, p in self.named_parameters():
                if name.startswith("blocks"):
                    p.requires_grad = False

        if "norm" in self.freeze_parts:
            for name, p in self.named_parameters():
                if name.startswith("norm"):
                    p.requires_grad = False


    def forward(self, x, head_n=None, return_seg=False):

        x_all, (H, W) = self._forward_tokens(x)   # [B,1+N,C]
        B, L, C = x_all.shape
        assert L == 1 + H * W, "Token 数与网格不一致，请检查 img_size / patch_size"

        # cls 向量
        x_cls = x_all[:, 0, :]
        if self.projector is not None:
            x_cls_proj = self.projector(x_cls)
        else:
            x_cls_proj = x_cls

        patches = x_all[:, 1:, :]
        fea = patches.view(B, H, W, C)
        k_feature = fea.reshape(B, H * W, C)

        if head_n is not None:
            cls_out = (x_cls_proj, self.multi_heads[head_n](x_cls_proj))
        else:
            cls_out = (k_feature, [head(x_cls_proj) for head in self.multi_heads])

        seg_out = None
        if return_seg and self.seg_head is not None:
            seg_feat = patches.transpose(1, 2).reshape(B, C, H, W)  # [B,C,H,W]
            seg_out = self.seg_head(seg_feat)                       # [B,seg_classes,H,W]
            seg_out = F.interpolate(seg_out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return cls_out, seg_out
    def generate_embeddings(self, x, after_proj=True):
        """
        提取 embedding：
          - 默认返回 projector 后的 cls 向量（与 Swin 版本一致用“全局语义”）
          - 若 after_proj=False，可返回未投影的 cls 向量
        """
        x_all, _ = self._forward_tokens(x)  # [B,1+N,C]
        x_cls = x_all[:, 0, :]              # [B,C]
        if after_proj and self.projector is not None:
            x_cls = self.projector(x_cls)
        return x_cls
'''

'''
class ResNet(nn.Module):
    def __init__(self,
                 num_classes_list,
                 projector_features=None,
                 use_mlp=False,
                 seg_classes=0,
                 seg_channels=256,
                 resnet_name="resnet50",
                 pretrained=True):
        super().__init__()
        assert num_classes_list is not None

        backbone = self.build_resnet_backbone(resnet_name, pretrained=pretrained)
        self.conv1 = backbone["conv1"]
        self.bn1 = backbone["bn1"]
        self.relu = backbone["relu"]
        self.maxpool = backbone["maxpool"]
        self.layer1 = backbone["layer1"]
        self.layer2 = backbone["layer2"]
        self.layer3 = backbone["layer3"]
        self.layer4 = backbone["layer4"]

        # 不同 resnet 的最后通道数
        outc_map = {
            "resnet18": 512, "resnet34": 512,
            "resnet50": 2048, "resnet101": 2048, "resnet152": 2048,
        }
        if resnet_name not in outc_map:
            raise ValueError(f"Unsupported resnet_name: {resnet_name}")
        encoder_features = outc_map[resnet_name]

        # -------- 2) projector / 特征维度 --------
        self.num_features = encoder_features
        self.projector = None
        if projector_features:
            self.num_features = projector_features
            if use_mlp:
                self.projector = nn.Sequential(
                    nn.Linear(encoder_features, projector_features),
                    nn.ReLU(inplace=True),
                    nn.Linear(projector_features, projector_features),
                )
            else:
                self.projector = nn.Linear(encoder_features, projector_features)

        # -------- 3) 多分类头 --------
        self.multi_heads = nn.ModuleList([
            nn.Linear(self.num_features, ncls) if ncls > 0 else nn.Identity()
            for ncls in num_classes_list
        ])

        # -------- 4) 全局池化（等价于 SelectAdaptivePool2d(1, flatten=True)） --------
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # -------- 5) 分割头（可选）--------
        self.seg_head = None
        if seg_classes > 0:
            self.seg_head = nn.Sequential(
                nn.Conv2d(encoder_features, seg_channels, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(seg_channels, seg_classes, kernel_size=1),
            )

    # 冻结骨干
    def freeze_backbone(self):
        for name, p in self.named_parameters():
            if name.startswith(("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")):
                p.requires_grad = False

    # 主干特征
    def forward_features(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        return x  # [B,C,H,W]

    # 前向：与 Swin 子类的 forward 返回格式保持一致
    def forward(self, x, head_n=None, return_seg=False):
        feamap = self.forward_features(x)                 # [B,C,H,W]
        B, C, H, W = feamap.shape
        fea = feamap.permute(0, 2, 3, 1).contiguous()     # [B,H,W,C]（与 Swin 对齐）
        k_feature = fea.view(B, H * W, C)

        # 全局池化得到 cls 特征
        x_cls = self.global_pool(feamap).flatten(1)       # [B,C]
        if self.projector:
            x_cls = self.projector(x_cls)                 # [B,num_features]

        if head_n is not None:
            cls_out = (x_cls, self.multi_heads[head_n](x_cls))
        else:
            cls_out = (k_feature, [head(x_cls) for head in self.multi_heads])

        # 分割分支（可选）
        seg_out = None
        if return_seg and self.seg_head is not None:
            seg_out = self.seg_head(feamap)               # [B, seg_classes, H, W]
            seg_out = F.interpolate(seg_out, size=x.shape[-2:], mode="bilinear", align_corners=False)

        return cls_out, seg_out

    # 提取 embedding：保持语义与 Swin 版本一致；若 after_proj=True，返回 projector 后的全局向量
    def generate_embeddings(self, x, after_proj=True):
        feamap = self.forward_features(x)                 # [B,C,H,W]
        x_cls = self.global_pool(feamap).flatten(1)       # [B,C]
        if after_proj and self.projector is not None:
            x_cls = self.projector(x_cls)                 # [B,num_features]
        return x_cls if after_proj else feamap            # 与 Swin 版本思路一致

    # -------- helpers：构建 torchvision ResNet 并去掉 avgpool / fc --------
    @staticmethod
    def build_resnet_backbone(name: str, pretrained: bool = True):
        name = name.lower()
        def _load(mfn, weights_enum):
            try:
                return mfn(weights=weights_enum.DEFAULT if pretrained else None)
            except Exception:
                return mfn(pretrained=pretrained)
        if name == "resnet18":
            try:
                m = _load(models.resnet18, ResNet18_Weights)
            except Exception:
                m = models.resnet18(pretrained=pretrained)
        elif name == "resnet34":
            try:
                m = _load(models.resnet34, ResNet34_Weights)
            except Exception:
                m = models.resnet34(pretrained=pretrained)
        elif name == "resnet50":
            try:
                m = _load(models.resnet50, ResNet50_Weights)
            except Exception:
                m = models.resnet50(pretrained=pretrained)
        elif name == "resnet101":
            try:
                m = _load(models.resnet101, ResNet101_Weights)
            except Exception:
                m = models.resnet101(pretrained=pretrained)
        elif name == "resnet152":
            try:
                m = _load(models.resnet152, ResNet152_Weights)
            except Exception:
                m = models.resnet152(pretrained=pretrained)
        else:
            raise ValueError(f"Unsupported resnet_name: {name}")

        # -------- 修改 conv1，支持灰度输入 --------
        in_channels = 3
        if in_channels != 3:
            old_conv1 = m.conv1
            new_conv1 = nn.Conv2d(
                in_channels=in_channels,
                out_channels=old_conv1.out_channels,
                kernel_size=old_conv1.kernel_size,
                stride=old_conv1.stride,
                padding=old_conv1.padding,
                bias=old_conv1.bias is not None
            )
            # 如果用预训练权重，迁移一下
            with torch.no_grad():
                if pretrained:
                    if in_channels == 1:
                        # 灰度：取 RGB 权重均值
                        new_conv1.weight[:] = old_conv1.weight.mean(dim=1, keepdim=True)
                    elif in_channels > 3:
                        # 通道数大于3：重复填充
                        reps = (in_channels + 2) // 3
                        new_conv1.weight[:] = old_conv1.weight.repeat(1, reps, 1, 1)[:, :in_channels, :, :] * (
                                    3.0 / in_channels)
                    else:
                        # 其他情况随机初始化
                        nn.init.kaiming_normal_(new_conv1.weight, mode="fan_out", nonlinearity="relu")
                else:
                    nn.init.kaiming_normal_(new_conv1.weight, mode="fan_out", nonlinearity="relu")
            m.conv1 = new_conv1

        return {
            "conv1": m.conv1, "bn1": m.bn1, "relu": m.relu, "maxpool": m.maxpool,
            "layer1": m.layer1, "layer2": m.layer2, "layer3": m.layer3, "layer4": m.layer4,
        }
'''


'''
class SwinTransformer(swin.SwinTransformer):
    def __init__(self, num_classes_list, projector_features=None, use_mlp=False, freeze_parts = None,
                 seg_classes = 3, seg_channels=256, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert num_classes_list is not None

        self.freeze_parts = freeze_parts if freeze_parts is not None else []
        self.projector = None
        if projector_features:
            encoder_features = self.num_features
            self.num_features = projector_features
            if use_mlp:
                self.projector = nn.Sequential(nn.Linear(encoder_features, self.num_features), nn.ReLU(inplace=True),
                                               nn.Linear(self.num_features, self.num_features))
            else:
                self.projector = nn.Linear(encoder_features, self.num_features)
        ####################

        self.multi_heads = []

        C3_dim = self.embed_dim * 4
        self.head1_embedding = nn.Linear(num_classes_list[0], 32)
        self.head2_embedding = nn.Linear(num_classes_list[1], 32)
        self.head1 = nn.Linear(self.num_features, num_classes_list[0])
        self.head2 = nn.Linear(self.num_features + 32, num_classes_list[1])

        # Head 3 修改：引入 Stage 3 的池化特征 (局部信息补偿)
        # 输入维度 = 原始特征 + Head2 Embedding + Stage3局部特征
        self.head3_reduction = nn.Linear(C3_dim, 64)  # 对 Stage3 特征降维
        self.head3 = nn.Linear(self.num_features +32 + 64, num_classes_list[2])

        self.feature_refiner = nn.Sequential(
            nn.Linear(self.num_features, self.num_features // 16),
            nn.ReLU(inplace=True),
            nn.Linear(self.num_features // 16, self.num_features),
            nn.Sigmoid()
        )

        self.gate2 = nn.Linear(num_classes_list[0], self.num_features)
        self.gate3 = nn.Linear(num_classes_list[1], self.num_features)

        ####################################

        self.global_pool =SelectAdaptivePool2d(1,flatten=True)

        #segment
        C1 = self.embed_dim
        C2 = self.embed_dim * 2
        C3 = self.embed_dim * 4
        C4 = self.embed_dim * 8

        self.seg_head = SwinUNetDecoder(
            in_channels_list=[C1, C2, C3, C4],
            decoder_channels=seg_channels,
            num_classes=seg_classes
        )
        self.freeze_backbone()

    def freeze_backbone(self):
        if "encoder" in self.freeze_parts:
            for name, param in self.named_parameters():
                if (
                        name.startswith("patch_embed")
                        or name.startswith("layers")
                        or name.startswith("norm")
                        or name.startswith("absolute_pos_embed")
                ):
                    param.requires_grad = False

    def unfreeze_backbone(self):
        for name, param in self.named_parameters():
            if (
                    name.startswith("patch_embed")
                    or name.startswith("layers")
                    or name.startswith("norm")
                    or name.startswith("absolute_pos_embed")
            ):
                param.requires_grad = True

    def _forward_features_with_hooks(self, x):
        """
        调用 timm 原生 forward_features，同时在 self.layers 每个 stage 上挂 hook，
        拿到每个 stage 的输出，整理成 features list。
        """
        features = []
        hooks = []

        def make_hook():
            def hook(module, input, output):
                feat = output
                if isinstance(feat, (tuple, list)):
                    feat = feat[0]
                features.append(feat)
            return hook

        for layer in self.layers:
            h = layer.register_forward_hook(make_hook())
            hooks.append(h)

        final = super().forward_features(x)  # 这里不重写，完全按 timm 的来

        # 去掉 hooks，防止内存泄漏
        for h in hooks:
            h.remove()
        return features, final  # features: [stage1,...,stage4]，final 是最后 token

    def encoder(self, x, return_all_stages=False):

        features, final = self._forward_features_with_hooks(x)
        if return_all_stages:
            return features, final
        else:
            return final  # [B, L, C]，用于对比学习的池化


    def forward(self, x, head_n=None,return_seg=False,detach_hier=False):
        features, fea = self._forward_features_with_hooks(x)

        x_map = fea.permute(0, 3, 1, 2) if fea.dim() == 4 else fea
        x_cls = self.global_pool(x_map)
        if self.projector:
            x_cls = self.projector(x_cls)

        refined_feat_1 = x_cls * self.feature_refiner(x_cls)
        out1 = self.head1(refined_feat_1)

        out1_for_next = out1.detach() if detach_hier else out1
        out1_prob = torch.softmax(out1_for_next, dim=1)

        h1_emb = F.gelu(self.head1_embedding(out1_prob))
        gate1_val = torch.sigmoid(self.gate2(out1_prob))

        feat2 = x_cls * (1.0 + gate1_val)
        out2 = self.head2(torch.cat([feat2, h1_emb], dim=1))

        out2_for_next = out2.detach() if detach_hier else out2
        out2_prob = torch.softmax(out2_for_next, dim=1)  # 这里用 softmax 因为分类2也是多分类

        h2_emb = F.gelu(self.head2_embedding(out2_prob))
        gate2_val = torch.sigmoid(self.gate3(out2_prob))

        f3 = features[2]  # Stage 3 输出
        f3_local = f3.mean(dim=(1, 2)) if f3.dim() == 4 else f3.mean(dim=1)
        f3_local = F.gelu(self.head3_reduction(f3_local))

        feat3 = x_cls * (1.0 + gate2_val)
        out3 = self.head3(torch.cat([feat3, h2_emb, f3_local], dim=1))

        all_logits = [out1, out2, out3]
        if head_n is not None:
            cls_out = (x_cls, all_logits[head_n])
        else:
            cls_out = (k_feature, all_logits)


        if fea.dim() == 4:  # [B, H, W, C]
            B, H, W, C = fea.shape
            k_feature = fea.reshape(B, H * W, C)
            x_cls = fea.mean(dim=(1, 2))  # [B, C] 全局平均
        elif fea.dim() == 2:  # [B, C]
            x_cls = fea
            k_feature = None
        else:
            raise ValueError(f"Unexpected fea dim: {fea.shape}")

        x_map = fea.permute(0, 3, 1, 2)    # [B,C,H,W]
        x_cls = self.global_pool(x_map)    # [B,C]

        if self.projector:
            x_cls = self.projector(x_cls)
        refined_feat_1 = x_cls * self.feature_refiner(x_cls)
        out1 = self.head1(refined_feat_1)
        if detach_hier:
            out1_for_next = out1.detach()
        else:
            out1_for_next = out1
        out1_prob = torch.softmax(out1_for_next, dim=1)
        h1_emb = F.gelu(self.head1_embedding(out1_prob))
        gate1_val = torch.sigmoid(self.gate2(out1_prob))
        feat2 = x_cls * (1.0 + gate1_val)
        out2 = self.head2(torch.cat([feat2, h1_emb], dim=1))
        if detach_hier:
            out2_for_next = out2.detach()
        else:
            out2_for_next = out2
        out2_prob = torch.sigmoid(out2_for_next)
        h2_emb = F.gelu(self.head2_embedding(out2_prob))
        gate2_val = torch.sigmoid(self.gate3(out2_prob))
        feat3 = x_cls * (1.0 + gate2_val)
        f3 = features[2]
        f3_local = f3.mean(dim=(1, 2)) if f3.dim() == 4 else f3.mean(dim=1)
        f3_local = F.gelu(self.head3_reduction(f3_local))
        out3 = self.head3(torch.cat([feat3, h2_emb, f3_local], dim=1))

        # 适配输出
        all_logits = [out1, out2, out3]
        if head_n is not None:
            cls_out = (x_cls, all_logits[head_n])
        else:
            cls_out = (k_feature, all_logits)

        seg_out = None
        if return_seg and self.seg_head is not None:
            for i in range(len(features)):
                if features[i].dim() == 4 and features[i].shape[1] < features[i].shape[-1]:
                    features[i] = features[i].permute(0, 3, 1, 2).contiguous()
            seg_out = self.seg_head(features)   # [B, seg_classes, H, W]
            # 上采样回输入大小
            seg_out = F.interpolate(seg_out, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return cls_out, seg_out


    def generate_embeddings(self, x, after_proj=True):
        x = self.forward_features(x)
        if after_proj:
            x = self.projector(x)
        return x
'''

class SwinTransformer(swin.SwinTransformer):
    def __init__(self, num_classes_list, projector_features=None, use_mlp=False, freeze_parts=None,
                 seg_classes=3, seg_channels=256, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert num_classes_list is not None

        self.freeze_parts = freeze_parts if freeze_parts is not None else []

        # 1. Projector 设置
        self.projector = None
        if projector_features:
            encoder_features = self.num_features
            self.num_features = projector_features
            if use_mlp:
                self.projector = nn.Sequential(
                    nn.Linear(encoder_features, self.num_features),
                    nn.ReLU(inplace=True),
                    nn.Linear(self.num_features, self.num_features)
                )
            else:
                self.projector = nn.Linear(encoder_features, self.num_features)

        # 2. 多任务 Head 与 级联组件
        C3_dim = self.embed_dim * 4
        self.head1_embedding = nn.Linear(num_classes_list[0], 32)
        self.head2_embedding = nn.Linear(num_classes_list[1], 32)

        self.head1 = nn.Linear(self.num_features, num_classes_list[0])
        self.head2 = nn.Linear(self.num_features + 32, num_classes_list[1])

        # Head 3：结合原始特征 + Head2嵌入 + Stage3局部降维特征
        self.head3_reduction = nn.Linear(C3_dim, 64)
        self.head3 = nn.Linear(self.num_features + 32 + 64, num_classes_list[2])

        self.feature_refiner = nn.Sequential(
            nn.Linear(self.num_features, self.num_features // 16),
            nn.ReLU(inplace=True),
            nn.Linear(self.num_features // 16, self.num_features),
            nn.Sigmoid()
        )

        self.gate2 = nn.Linear(num_classes_list[0], self.num_features)
        self.gate3 = nn.Linear(num_classes_list[1], self.num_features)

        self.global_pool = SelectAdaptivePool2d(1, flatten=True)

        # 3. 分割头设置
        C1, C2, C3, C4 = self.embed_dim, self.embed_dim * 2, self.embed_dim * 4, self.embed_dim * 8
        self.seg_head = SwinUNetDecoder(
            in_channels_list=[C1, C2, C3, C4],
            decoder_channels=seg_channels,
            num_classes=seg_classes
        )

        # 初始冻结
        self.freeze_backbone()

    def freeze_backbone(self):
        if "encoder" in self.freeze_parts:
            for name, param in self.named_parameters():
                if any(kw in name for kw in ["patch_embed", "layers", "norm", "absolute_pos_embed"]):
                    param.requires_grad = False

    def unfreeze_backbone(self):
        for name, param in self.named_parameters():
            if any(kw in name for kw in ["patch_embed", "layers", "norm", "absolute_pos_embed"]):
                param.requires_grad = True

    def get_intermediate_layers(self, x):
        """
        鲁棒版特征提取：自动处理 3D (B, L, C) 和 4D (B, H, W, C) 维度的转换。
        """
        x = self.patch_embed(x)

        # 绝对位置编码处理
        if hasattr(self, 'absolute_pos_embed') and self.absolute_pos_embed is not None:
            x = x + self.absolute_pos_embed

        # Dropout 处理
        pos_drop = getattr(self, 'pos_drop', getattr(self, 'dropout', None))
        if pos_drop is not None:
            x = pos_drop(x)

        features = []
        for layer in self.layers:
            x = layer(x)  # 这里的 x 维度可能随 timm 版本变化

            # --- 核心修复逻辑 ---
            if x.dim() == 4:
                # 如果是 [B, H, W, C]，直接转为 [B, C, H, W]
                feat_map = x.permute(0, 3, 1, 2).contiguous()
            elif x.dim() == 3:
                # 如果是 [B, L, C]，根据序列长度还原 H, W
                B, L, C = x.shape
                H = W = int(L ** 0.5)
                feat_map = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
            else:
                raise ValueError(f"Unsupported feature shape: {x.shape}")
            features.append(feat_map)

        final_norm = self.norm(x)
        return features, final_norm

    def forward(self, x, head_n=None, return_seg=False, detach_hier=False):
        # 1. 显式获取特征（无 Hook，安全高效）
        features, fea = self.get_intermediate_layers(x)

        if fea.dim() == 3:
            # 情况 A: [B, L, C] -> 还原空间维度给全局池化
            B, L, C = fea.shape
            H_f = W_f = int(L ** 0.5)
            fea_map = fea.view(B, H_f, W_f, C).permute(0, 3, 1, 2).contiguous()
        elif fea.dim() == 4:
            # 情况 B: [B, H, W, C] -> 直接转为 [B, C, H, W]
            fea_map = fea.permute(0, 3, 1, 2).contiguous()
        else:
            raise ValueError(f"Unexpected fea dimension: {fea.dim()}")

        x_cls = self.global_pool(fea_map)
        if self.projector:
            x_cls = self.projector(x_cls)

        # 3. 级联分类逻辑
        # Head 1
        refined_feat_1 = x_cls * self.feature_refiner(x_cls)
        out1 = self.head1(refined_feat_1)

        # Head 2
        out1_active = out1.detach() if detach_hier else out1
        out1_prob = torch.softmax(out1_active, dim=1)
        h1_emb = F.gelu(self.head1_embedding(out1_prob))
        gate1_val = torch.sigmoid(self.gate2(out1_prob))

        feat2 = x_cls * (1.0 + gate1_val)
        out2 = self.head2(torch.cat([feat2, h1_emb], dim=1))

        # Head 3
        out2_active = out2.detach() if detach_hier else out2
        out2_prob = torch.softmax(out2_active, dim=1)
        h2_emb = F.gelu(self.head2_embedding(out2_prob))
        gate2_val = torch.sigmoid(self.gate3(out2_prob))

        # 提取 Stage 3 局部特征 (features[2] 已经是 [B, C, H, W])
        f3_local = features[2].mean(dim=(2, 3))
        f3_local = F.gelu(self.head3_reduction(f3_local))

        feat3 = x_cls * (1.0 + gate2_val)
        out3 = self.head3(torch.cat([feat3, h2_emb, f3_local], dim=1))

        # 4. 打包输出
        all_logits = [out1, out2, out3]
        if head_n is not None:
            cls_out = (x_cls, all_logits[head_n])
        else:
            # 返回原始 fea 序列和所有 logits，用于后续分析或对比学习
            cls_out = (fea, all_logits)

        # 5. 分割逻辑
        seg_out = None
        if return_seg and self.seg_head is not None:
            # 直接传入包含 4 个 [B, C, H, W] 特征图的列表
            seg_out = self.seg_head(features)
            # 上采样回输入图片大小
            seg_out = F.interpolate(seg_out, size=x.shape[-2:], mode="bilinear", align_corners=False)

        return cls_out, seg_out


def load_timm_pretrained_into_custom(model, timm_name, in_chans=3,show_process = True):
    # --- 修改部分开始 ---
    # 指定你手动下载的 bin 文件路径
    local_weights_path = "/home/cmr/ASD/log/best_weight/timm/" + timm_name + ".bin"

    # 创建模型，pretrained 设为 False
    timm_model = timm.create_model(timm_name, pretrained=False, num_classes=0, in_chans=3)

    # 从本地加载权重
    if os.path.exists(local_weights_path):
        if show_process == True:
            print(f"Loading weights from local: {local_weights_path}")
        sd = torch.load(local_weights_path, map_location='cpu')
        # 处理某些权重文件包含 'state_dict' 键的情况
        if 'state_dict' in sd: sd = sd['state_dict']
        timm_model.load_state_dict(sd, strict=False)
    else:
        raise FileNotFoundError(f"找不到本地权重文件: {local_weights_path}")

    sd = timm_model.state_dict()

    if in_chans == 1 and "patch_embed.proj.weight" in sd and sd["patch_embed.proj.weight"].shape[1] == 3:
        w = sd["patch_embed.proj.weight"]
        sd["patch_embed.proj.weight"] = w.mean(1, keepdim=True)

    my_sd = model.state_dict()
    load_sd = {k: v for k, v in sd.items() if k in my_sd and my_sd[k].shape == v.shape}
    my_sd.update(load_sd)
    if show_process == True:
        msg = model.load_state_dict(my_sd, strict=False)
        print("Loaded pretrained:", msg)
    return model



def build_model(args, num_classes_list, key=None):
    """
    统一构建 & 加载不同模型与权重。
    支持的 args 字段（建议）：
      - model_name: ["swin_base","swin_large","swin_large_384","swin_large_768","resnet18/34/50/101/152"]
      - projector_features, use_mlp
      - seg_classes=0, seg_channels=256
      - in_channels=3  (ResNet 用；Swin 通常不改输入通道)
      - resnet_pretrained=True/False
      - pretrained_weights: None / str / dict{model_name: path}
      - strict_load=False
    """
    seg_classes   = getattr(args, "seg_classes", 0)
    seg_channels  = getattr(args, "seg_channels", 256)
    projector_features = getattr(args, "projector_features", None)
    use_mlp = getattr(args, "use_mlp", False)
    pretrained = getattr(args, "resnet_pretrained", True)
    drop_path_rate = getattr(args, "drop_path_rate", 0.0)
    model_name    = args.model_name

    # 1) 构建模型本体
    if model_name == "swin_base":  # swin_base_patch4_window7_224
        # 1. 先用 timm 拿一个“同结构”的 Swin-B 模型（只是临时，用来对齐 key）
        '''
        timm_swin = timm.create_model(
            "swin_base_patch4_window7_224",
            pretrained=False,
            num_classes=0,
            in_chans=3  # 原版是 3 通道
        )

        # 2. 读本地 bin
        ckpt_path ="/home/cmr/ASD/log/best_weight/pytorch_model.bin"
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))

        # 如果你的 bin 其实就是 timm_swin 保存下来的，那这一步可以略过
        timm_msg = timm_swin.load_state_dict(state_dict, strict=False)
        print("load into timm swin:", timm_msg)

        # 3. 如果你自定义 SwinTransformer 的名字和 timm 一样（比如 patch_embed、layers 等），
        #    可以直接把 state_dict 拿来用；否则你可以以 timm_swin.state_dict() 为基准调整。
        backbone_state = timm_swin.state_dict()

        # 4. in_chans=1 的情况：把 patch_embed 的 3 通道卷积变成 1 通道
        if "patch_embed.proj.weight" in backbone_state and backbone_state["patch_embed.proj.weight"].shape[1] == 3:
            w = backbone_state["patch_embed.proj.weight"]  # [C, 3, k, k]
            w = w.mean(1, keepdim=True)  # → [C, 1, k, k]
            backbone_state["patch_embed.proj.weight"] = w

        # 5. 实例化你的自定义 SwinTransformer
        model = SwinTransformer(
            num_classes_list, projector_features, use_mlp,
            in_chans=1,
            patch_size=4, window_size=7,
            embed_dim=128, depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32),
            seg_classes=seg_classes, seg_channels=seg_channels
        )


        my_state = model.state_dict()

        # 用预训练里“名字对得上 & 形状也对得上”的参数更新你自己的模型
        pretrained_for_me = {
            k: v for k, v in backbone_state.items()
            if k in my_state and my_state[k].shape == v.shape
        }

        my_state.update(pretrained_for_me)
        msg = model.load_state_dict(my_state, strict=False)
        print("load into custom SwinTransformer:", msg)
        '''

        model = SwinTransformer(num_classes_list, projector_features, use_mlp,in_chans=3,
                                patch_size=4, window_size=7,
                                embed_dim=128, depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32),
                                seg_classes=seg_classes, seg_channels=seg_channels,drop_path_rate=drop_path_rate)

        model = load_timm_pretrained_into_custom(model, "swin_base_patch4_window7_224", in_chans=3)
    elif model_name == "swin_tiny":  # swin_tiny_patch4_window7_224
        model = SwinTransformer(
            num_classes_list, projector_features, use_mlp,
            in_chans=3,  # 建议用 3 通道 + 预训练
            patch_size=4, window_size=7,
            embed_dim=96,  # Tiny
            depths=(2, 2, 6, 2),  # Tiny
            num_heads=(3, 6, 12, 24),  # Tiny
            seg_classes=seg_classes, seg_channels=seg_channels,
            drop_path_rate=drop_path_rate,pretrained = True
        )
        #model = load_timm_pretrained_into_custom(model, "swin_tiny_patch4_window7_224", in_chans=3)

    elif model_name == "swin_large":  # swin_large_patch4_window7_224
        model = SwinTransformer(num_classes_list, projector_features, use_mlp,in_chans=3,
                                img_size=224,patch_size=4, window_size=7,
                                embed_dim=192, depths=(2, 2, 18, 2), num_heads=(6, 12, 24, 48),
                                seg_classes=seg_classes, seg_channels=seg_channels,drop_path_rate=drop_path_rate)
        model = load_timm_pretrained_into_custom(model, "swin_large_patch4_window7_224", in_chans=3)

    elif model_name == "swin_large_384":  # swin_large_patch4_window12_384
        model = SwinTransformer(num_classes_list, projector_features, use_mlp,in_chans=3,
                                img_size=384, patch_size=4, window_size=12,
                                embed_dim=192, depths=(2, 2, 18, 2), num_heads=(6, 12, 24, 48),
                                seg_classes=seg_classes, seg_channels=seg_channels,drop_path_rate=drop_path_rate)
        model = load_timm_pretrained_into_custom(model, "swin_large_patch4_window7_224", in_chans=3)
    elif model_name == "swin_large_768":  # swin_large_patch4_window12_768
        model = SwinTransformer(num_classes_list, projector_features, use_mlp,in_chans=3,
                                img_size=768, patch_size=4, window_size=12,
                                embed_dim=192, depths=(2, 2, 18, 2), num_heads=(6, 12, 24, 48),
                                seg_classes=seg_classes, seg_channels=seg_channels,drop_path_rate=drop_path_rate)
    elif model_name == "vit_tiny":  # ViT-Tiny Patch16
        model = ViTTransformer(
            num_classes_list, projector_features, use_mlp,
            img_size=224, patch_size=16, embed_dim=192,
            depth=12, num_heads=3,
            seg_classes=seg_classes, seg_channels=seg_channels
        )
    elif model_name == "vit_small":  # ViT-Small Patch16
        model = ViTTransformer(
            num_classes_list, projector_features, use_mlp,
            img_size=224, patch_size=16, embed_dim=384,
            depth=12, num_heads=6,
            seg_classes=seg_classes, seg_channels=seg_channels
        )
    elif model_name == "vit_base":  # ViT-Base Patch16
        model = ViTTransformer(
            num_classes_list, projector_features, use_mlp,
            img_size=224, patch_size=16, embed_dim=768,
            depth=12, num_heads=12,
            seg_classes=seg_classes, seg_channels=seg_channels
        )
    elif model_name == "vit_large":  # ViT-Large Patch16
        model = ViTTransformer(
            num_classes_list, projector_features, use_mlp,
            img_size=224, patch_size=16, embed_dim=1024,
            depth=24, num_heads=16,
            seg_classes=seg_classes, seg_channels=seg_channels
        )
    elif model_name == "vit_huge":  # ViT-Huge Patch14
        model = ViTTransformer(
            num_classes_list, projector_features, use_mlp,
            img_size=224, patch_size=14, embed_dim=1280,
            depth=32, num_heads=16,
            seg_classes=seg_classes, seg_channels=seg_channels
        )




    elif args.model_name in {"resnet18", "resnet34", "resnet50", "resnet101", "resnet152"}:
        model = ResNet(
            num_classes_list=num_classes_list,
            projector_features=projector_features,
            use_mlp=use_mlp,
            seg_classes=seg_classes,
            seg_channels=seg_channels,
            resnet_name=model_name,
            pretrained=pretrained)
    else:
        raise ValueError(f"Unsupported model_name: {model_name}")
    '''
    elif model_name in {"resnet18", "resnet34", "resnet50", "resnet101", "resnet152"}:
        model = ResNet(
            num_classes_list=num_classes_list,
            projector_features=getattr(args, "projector_features", None),
            use_mlp=getattr(args, "use_mlp", False),
            seg_classes=seg_classes,
            seg_channels=seg_channels,
            resnet_name=model_name,
            pretrained=getattr(args, "resnet_pretrained", True),
        )
    '''
    return model

'''
class Swin(nn.Module):
    def __init__(self, dim, num_classes,freeze = False,train_classes=None):
        super().__init__()
        self.backbone = timm.create_model(
            'swin_large_patch4_window12_384',
            pretrained=False,
            in_chans=1
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(1000),
            nn.Linear(1000,128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False


    def forward(self, x):
        latent_x = self.backbone(x)     # B x C
        logits = self.classifier(latent_x)
        #logits = latent_x
        return logits,latent_x
class Swinv2(nn.Module):
    def __init__(self, dim, num_classes,freeze = False,train_classes=None):
        super().__init__()
        self.backbone = timm.create_model(
            'swinv2_large_window12to24_192to384',
            pretrained=False,
            in_chans=1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.backbone.num_features),
            nn.Linear(self.backbone.num_features,128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        latent_x = self.backbone(x)     # B x C
        #logits = self.classifier(latent_x)
        logits = latent_x
        return logits,latent_x


class MAE(nn.Module):
    def __init__(self, dim, num_classes=10, freeze=False, train_classes=None):
        super().__init__()
        backbone = timm.create_model("vit_base_patch16_224.mae", pretrained=True, num_classes=0, global_pool='')
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.backbone.num_features),
            nn.Linear(self.backbone.num_features, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        latent_x = self.backbone(x)  # B x C
        # logits = self.classifier(latent_x)
        logits = latent_x
        return logits, latent_x
'''

class ViTMultiHead(VisionTransformer):
    def __init__(self, num_classes_list, projector_features=None, use_mlp=False, *args, **kwargs):
        # Initialize the ViT backbone
        super().__init__(*args, **kwargs)
        assert num_classes_list is not None

        # Projector: optional MLP or Linear projection
        self.projector = None
        if projector_features:
            encoder_features = self.num_features
            self.num_features = projector_features
            if use_mlp:
                self.projector = nn.Sequential(
                    nn.Linear(encoder_features, self.num_features),
                    nn.ReLU(inplace=True),
                    nn.Linear(self.num_features, self.num_features)
                )
            else:
                self.projector = nn.Linear(encoder_features, self.num_features)

        # Multi-head classifier
        self.multi_heads = nn.ModuleList([
            nn.Linear(self.num_features, n) if n > 0 else nn.Identity()
            for n in num_classes_list
        ])

        # Global pooling layer (usually not needed in ViT since CLS token is used)
        self.global_pool = SelectAdaptivePool2d(1, flatten=True)

    def freeze_backbone(self):
        for name, param in self.named_parameters():
            if name.startswith('patch_embed') or name.startswith('blocks') or name.startswith('norm') or name.startswith('pos_embed'):
                param.requires_grad = False

    def forward(self, x, head_n=None):
        x = self.forward_features(x)  # Output: [B, 1025, 768]
        cls_token = x[:, 0]  # Take CLS token only → [B, 768]

        if self.projector:
            x = self.projector(cls_token)  # [B, projector_features]
        else:
            x = cls_token  # No projection

        if head_n is not None:
            return cls_token, self.multi_heads[head_n](x)
        else:
            return cls_token, [head(x) for head in self.multi_heads]
    def generate_embeddings(self, x, after_proj=True):
        x = self.forward_features(x)
        if after_proj and self.projector:
            x = self.projector(x)
        return x

class DenseNet(nn.Module):
    def __init__(self, dim = 2208, num_classes=10,freeze= False, train_classes=None):
        super(DenseNet, self).__init__()
        self.model = densenet161(num_classes = dim)
        self.model.classifier = nn.Identity()
        self.model.features.conv0.in_channels = 1
        self.model.features.conv0.weight = nn.Parameter(self.model.features.conv0.weight.sum(dim=1).unsqueeze(1))

        self.mlp = nn.Sequential(nn.Linear(2208, 128),
                                  nn.ReLU(),
                                  nn.Linear(128, num_classes))

        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False

        self.train_classes = train_classes
        if train_classes is not None:
            self._mask_output_gradients()

    '''
    def update_train_classes(self, train_classes):
        """
        每个 epoch 调用一次，更新要训练的类别，自动重新注册 hook。
        """
        self.train_classes = train_classes

        # 清理旧 hook
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

        linear = self.mlp[2]
        allowed = torch.zeros(linear.out_features)
        allowed[train_classes] = 1
    '''

    def _mask_output_gradients(self):
        linear = self.mlp[2]  # 最后一层 Linear
        allowed = torch.zeros(linear.out_features)
        allowed[self.train_classes] = 1

        @torch.no_grad()
        def weight_hook(grad):
            # grad shape: [num_classes, hidden_dim]
            mask = allowed[:, None].to(grad.device)  # shape: [num_classes, 1]
            return grad * mask

        @torch.no_grad()
        def bias_hook(grad):
            # grad shape: [num_classes]
            return grad * allowed.to(grad.device)

        linear.weight.register_hook(weight_hook)
        linear.bias.register_hook(bias_hook)

    def forward(self, x):
        latent_x = self.model(x)
        pred = self.mlp(latent_x)
        return pred, latent_x

class Effnet(nn.Module):
    def __init__(self, dim, num_classes, freeze = False, train_classes=None):
        super(Effnet, self).__init__()
        self.model = efficientnet_b5()
        self.model.features[0][0].in_channels = 1
        self.model.features[0][0].weight = nn.Parameter( self.model.features[0][0].weight.sum(dim=1).unsqueeze(1))
        self.mlp = nn.Sequential(nn.Linear(1000, 10),
                                  nn.ReLU(),
                                  nn.Linear(10, num_classes))
        self.freeze = freeze
        # 冻结 model
        for param in self.model.parameters():
            param.requires_grad = self.freeze
    def forward(self, x):
        latent_x = self.model(x)
        pred = self.mlp(latent_x)
        return pred, latent_x

class convnext(nn.Module):
    def __init__(self, dim, num_classes, freeze = False, train_classes=None):
        super(convnext, self).__init__()
        self.model = convnext_large( num_classes = 1024)
        self.model.features[0][0].in_channels = 1
        self.model.features[0][0].weight = nn.Parameter(self.model.features[0][0].weight.sum(dim=1).unsqueeze(1))
        self.mlp = nn.Sequential(nn.Linear(1024, 128),
                                  nn.ReLU(),
                                  nn.Linear(128, num_classes))
        self.freeze = freeze
    def forward(self, x):
        latent_x = self.model(x)
        pred = self.mlp(latent_x)
        return pred, latent_x

'''
class cxrmodel(nn.Module):
    def __init__(self,  num_classes= 14):
        super(cxrmodel, self).__init__()
        self.encoder = timm.create_model("swin_large_patch4_window12_384",pretrain=False,num_class = 1000)
        self.encoder.patch_embed.proj = nn.Conv2d(1, 192, kernel_size=4, stride=4)  # 修改为接受 1 通道
        self.project =nn.Sequential(nn.Linear(1000, 128),
                                  nn.ReLU(),
                                  nn.Linear(128, 64))
        self.mlp = nn.Sequential(nn.Linear(64, num_classes))
    def forward(self, x):
        latent_x = self.encoder(x)
        latent_x2 = self.project(latent_x)
        pred = self.mlp(latent_x2)
        return pred,latent_x
'''

# CUDA_VISIBLE_DEVICES=2 python code/test_all.py --model Swin --batch 8
