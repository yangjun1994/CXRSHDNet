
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



# CUDA_VISIBLE_DEVICES=2 python code/test_all.py --model Swin --batch 8
