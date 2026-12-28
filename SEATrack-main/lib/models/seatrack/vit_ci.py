import math
import logging
import pdb
from functools import partial
from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.layers import to_2tuple

from lib.models.layers.patch_embed import PatchEmbed
from .utils import combine_tokens, recover_tokens
from .vit import VisionTransformer
from ..layers.attn_blocks import CEBlock_AP
from ..layers.semantic_alignment import SpatialSelfSimilarityAlignment
from ..layers.frequency_fusion import FrequencyFusion
_logger = logging.getLogger(__name__)

class VisionTransformerCE(VisionTransformer):
    """ Vision Transformer with candidate elimination (CE) module

    A PyTorch impl of : `An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale`
        - https://arxiv.org/abs/2010.11929

    Includes distillation token & head support for `DeiT: Data-efficient Image Transformers`
        - https://arxiv.org/abs/2012.12877
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, representation_size=None, distilled=False,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., embed_layer=PatchEmbed, norm_layer=None,
                 act_layer=None, weight_init='', ce_loc=None, ce_keep_ratio=None, search_size=None, template_size=None,
                 new_patch_size=None, amglora_rank=None, hmoe_rank=None, ss_cfg=None, frequency_cfg=None, register_cfg=None):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            num_classes (int): number of classes for classification head
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            representation_size (Optional[int]): enable and set representation layer (pre-logits) to this value if set
            distilled (bool): model includes a distillation token and head as in DeiT models
            drop_rate (float): dropout rate
            attn_drop_rate (float): attention dropout rate
            drop_path_rate (float): stochastic depth rate
            embed_layer (nn.Module): patch embedding layer
            norm_layer: (nn.Module): normalization layer
            weight_init: (str): weight init scheme
            new_patch_size: backbone stride
        """
        super().__init__()
        if isinstance(img_size, tuple):
            self.img_size = img_size
        else:
            self.img_size = to_2tuple(img_size)
        self.patch_size = patch_size
        self.in_chans = in_chans

        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.num_tokens = 2 if distilled else 1
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.patch_embed = embed_layer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if distilled else None
        self.pos_drop = nn.Dropout(p=drop_rate)
        # self.g_moe = CMoe(embed_dim, 8, 2, 4)
        '''
        add here, no need use backbone.finetune_track
        '''
        H, W = search_size
        new_P_H, new_P_W = H // new_patch_size, W // new_patch_size
        self.num_patches_search=new_P_H * new_P_W
        H, W = template_size
        new_P_H, new_P_W = H // new_patch_size, W // new_patch_size
        self.num_patches_template=new_P_H * new_P_W
        self.pos_embed_z = nn.Parameter(torch.zeros(1, self.num_patches_template, embed_dim))
        self.pos_embed_x = nn.Parameter(torch.zeros(1, self.num_patches_search, embed_dim))
        
        # 创建blocks    
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        blocks = []
        ce_index = 0
        self.ce_loc = ce_loc
        lora_layers = [1, 3, 5, 7, 9, 11] 
        moe_layers = [1, 3, 5, 7, 9, 11] 
        for i in range(depth):
            ce_keep_ratio_i = 1.0
            if ce_loc is not None and i in ce_loc:
                ce_keep_ratio_i = ce_keep_ratio[ce_index]
                ce_index += 1
            blocks.append(
                    CEBlock_AP(
                        dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop_rate,
                        attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer,
                        keep_ratio_search=ce_keep_ratio_i, layer=i, lora_layers=lora_layers, moe_layers=moe_layers, amglora_rank=amglora_rank, hmoe_rank=hmoe_rank)
                    )
        self.blocks = nn.Sequential(*blocks)
        self.norm = norm_layer(embed_dim)
        # self.add_cls_token = True   
        self.init_weights(weight_init)

        self.register_tokens = None
        self.register_insert_layer = 0
        self.register_guidance_scale = 0.0
        if register_cfg is not None and register_cfg.ENABLED:
            if ((ss_cfg is not None and ss_cfg.ENABLED)
                    or (frequency_cfg is not None and frequency_cfg.ENABLED)):
                raise ValueError("Registers require an independent no-SS/no-frequency baseline")
            if any(r != 1.0 for r in (ce_keep_ratio or [])):
                raise ValueError("Registers require CE_KEEP_RATIO=1")
            count, layer = register_cfg.NUM_TOKENS, register_cfg.INSERT_LAYER
            scale = register_cfg.GUIDANCE_SCALE
            if type(count) is not int or count < 1:
                raise ValueError("REGISTER.NUM_TOKENS must be a positive integer")
            if type(layer) is not int or not 0 <= layer < depth:
                raise ValueError("REGISTER.INSERT_LAYER must be a block input in [0, depth)")
            if not math.isfinite(scale) or scale < 0:
                raise ValueError("REGISTER.GUIDANCE_SCALE must be finite and nonnegative")
            self.register_tokens = nn.Parameter(torch.empty(1, count, embed_dim))
            nn.init.normal_(self.register_tokens, std=0.02)
            self.register_insert_layer = layer
            self.register_guidance_scale = float(scale)

        self.frequency_fusion = None
        if frequency_cfg is not None and frequency_cfg.ENABLED:
            if any(r != 1.0 for r in (ce_keep_ratio or [])):
                raise ValueError("Frequency fusion requires CE_KEEP_RATIO=1")
            self.frequency_fusion = FrequencyFusion(
                frequency_cfg.CUTOFF, frequency_cfg.LOW_RGB_WEIGHT,
                frequency_cfg.HIGH_RGB_WEIGHT, frequency_cfg.GAIN)
        self.ss_alignment = None
        self.ss_layers = ()
        self.ss_cls_token = None
        self.ss_cls_insert_layer = 0
        if ss_cfg is not None and ss_cfg.ENABLED:
            layers = ss_cfg.LAYERS
            if (not layers or len(set(layers)) != len(layers)
                    or any(type(i) is not int or i < 2 or i >= depth for i in layers)):
                raise ValueError("SS.LAYERS must be unique block input indices in [2, depth); earlier inputs have no upstream PEFT parameters")
            if any(r != 1.0 for r in (ce_keep_ratio or [])):
                raise ValueError("SS currently requires CE_KEEP_RATIO=1 to preserve spatial correspondence")
            ss_mode = getattr(ss_cfg, 'MODE', 'pairwise')
            ss_temp = getattr(ss_cfg, 'TEMPERATURE', 0.1)
            self.ss_layers = tuple(layers)
            self.ss_alignment = SpatialSelfSimilarityAlignment(
                embed_dim, ss_cfg.TEMPLATE_WEIGHT, ss_cfg.SEARCH_WEIGHT,
                mode=ss_mode, temperature=ss_temp)
            if ss_mode in ('cls', 'cls_kl'):
                insert_layer = getattr(ss_cfg, 'CLS_INSERT_LAYER', 0)
                if type(insert_layer) is not int or not 0 <= insert_layer <= min(layers):
                    raise ValueError("SS.CLS_INSERT_LAYER must be an int in [0, min(SS.LAYERS)]")
                self.ss_cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
                nn.init.normal_(self.ss_cls_token, std=0.02)
                self.ss_cls_insert_layer = insert_layer

    def forward_features(self, z, x, mask_z=None, mask_x=None,
                         ce_template_mask=None, ce_keep_rate=None,
                         return_last_attn=False, compute_ss=None, use_registers=True):

        B, H, W = x.shape[0], x.shape[2], x.shape[3]
        registers_active = use_registers and self.register_tokens is not None
        if self.register_tokens is not None:
            if self.cat_mode != "direct" or self.add_cls_token or self.add_sep_seg:
                raise ValueError("Registers require direct tokens without CLS/segment embeddings")
            if ce_keep_rate is not None and ce_keep_rate != 1:
                raise ValueError("Registers require ce_keep_rate=1")
            if mask_z is not None or mask_x is not None:
                raise ValueError("Register branch does not support padding masks")
        if self.frequency_fusion is not None:
            if self.cat_mode != "direct" or self.add_cls_token:
                raise ValueError("Frequency fusion requires direct tokens without CLS")
            if ce_keep_rate is not None and ce_keep_rate != 1:
                raise ValueError("Frequency fusion requires ce_keep_rate=1")
            if H % self.patch_size or W % self.patch_size:
                raise ValueError("Search dimensions must be divisible by patch stride")
        # rgb_img
        # 【code.md §4.1】沿通道拆模态，不沿空间拆图。
        # x 是搜索图，z 是模板；dte 只是 depth/thermal/event 的通用变量名，
        # 一次任务只用其中一种 X 模态。默认 x_rgb=[B,3,256,256]。

        # 拆通道，选取图片数据
        # 拆成RGB和DTE两部分
        x_rgb = x[:, :3, :, :] # 
        z_rgb = z[:, :3, :, :]
        x_dte = x[:, 3:, :, :]
        z_dte = z[:, 3:, :, :]

        # 按patch划分，转换为token
        z_rgb = self.patch_embed(z_rgb)
        x_rgb = self.patch_embed(x_rgb)
        z_dte = self.patch_embed(z_dte)
        x_dte = self.patch_embed(x_dte)

        # 处理模板图像 z 和搜索图像 x 的注意力掩码。只有当两者的掩码都不为空
        if mask_z is not None and mask_x is not None:
            mask_z = F.interpolate(mask_z[None].float(), scale_factor=1. / self.patch_size).to(torch.bool)[0]
            mask_z = mask_z.flatten(1).unsqueeze(-1)

            mask_x = F.interpolate(mask_x[None].float(), scale_factor=1. / self.patch_size).to(torch.bool)[0]
            mask_x = mask_x.flatten(1).unsqueeze(-1)

            mask_x = combine_tokens(mask_z, mask_x, mode=self.cat_mode)
            mask_x = mask_x.squeeze(-1)

        # 【位置编码】同一空间位置在两模态使用相同编码，模板与搜索有各自编码表。
        # 位置编码随 token 数改变；修改图像 SIZE 后不能盲目沿用旧 checkpoint。
        # token上加入位置信息
        z_rgb += self.pos_embed_z
        x_rgb += self.pos_embed_x
        z_dte += self.pos_embed_z
        x_dte += self.pos_embed_x

        if self.add_sep_seg:
            x += self.search_segment_pos_embed
            z += self.template_segment_pos_embed

        # 【拼接方向】默认 direct 模式是 [模板;搜索]，沿 dim=1 拼 token 数。
        # 得到每路 [B,320,768]，不是 [B,256,1536]，也不是 RGB 与 X 拼成一路。
        # 此处模板/搜索交互将在各流 self-attention 内完成，跨模态交互在 block 内完成。
        x_rgbs = combine_tokens(z_rgb, x_rgb, mode=self.cat_mode)
        x_dtes = combine_tokens(z_dte, x_dte, mode=self.cat_mode)

        x_rgbs = self.pos_drop(x_rgbs)
        x_dtes = self.pos_drop(x_dtes)

        if self.add_cls_token:
            print("add cls_token")
            cls_tokens = self.cls_token.expand(B, -1, -1)
            x_rgbs = torch.cat([cls_tokens, x_rgbs], dim=1)
            x_dtes = torch.cat([cls_tokens, x_dtes], dim=1)
            # x_rgbs = torch.cat([x_rgbs, cls_tokens], dim=1)
            # x_dtes = torch.cat([x_dtes, cls_tokens], dim=1)
         
        lens_z = self.pos_embed_z.shape[1]
        lens_x = self.pos_embed_x.shape[1]

        # 【索引与 CE】下面记录原始空间位置，供裁剪/恢复 token 时使用。
        # 建立编号表
        global_index_t = torch.linspace(0, lens_z - 1, lens_z, dtype=torch.int64).to(x.device)
        global_index_t = global_index_t.repeat(B, 1)

        global_rgbsearch_idx = torch.linspace(0, lens_x - 1, lens_x, dtype=torch.int64).to(x.device)
        global_rgbsearch_idx = global_rgbsearch_idx.repeat(B, 1)
        global_dtesearch_idx = torch.linspace(0, lens_x - 1, lens_x, dtype=torch.int64).to(x.device)
        global_dtesearch_idx = global_dtesearch_idx.repeat(B, 1)

        removed_indexes_s = []
        global_index_s = [global_rgbsearch_idx, global_dtesearch_idx]
        attns = []


        # 【变量含义变化】从这里起 x 是 [RGB特征, X特征] 的列表，已不再是输入图像。
        # 每路默认保持 [B,320,768]，依次经过 12 个 block。
        # attns 当前为空且追加被注释；return_last_attn 不能自动提供可视化所需注意力。
        x = [x_rgbs, x_dtes]
        compute_ss = self.training if compute_ss is None else compute_ss
        ss_losses = []
        ss_cls_active = self.ss_cls_token is not None
        if ss_cls_active:
            if self.cat_mode != "direct" or self.add_cls_token or self.add_sep_seg:
                raise ValueError("CLS SS requires direct tokens without legacy CLS/segment embeddings")
            if ce_keep_rate is not None and ce_keep_rate != 1.0:
                raise ValueError("CLS SS requires ce_keep_rate=1")
            if mask_z is not None or mask_x is not None:
                raise ValueError("CLS SS branch does not support padding masks")
        if self.ss_alignment is not None and compute_ss:
            if self.cat_mode != "direct" or self.add_cls_token:
                raise ValueError("SS requires direct [template; search] tokens without CLS")
            if ce_keep_rate is not None and ce_keep_rate != 1.0:
                raise ValueError("SS requires ce_keep_rate=1")
        for i, blk in enumerate(self.blocks):
            if registers_active and i == self.register_insert_layer:
                # Append without spatial positions; keep template/search offsets intact.
                registers = self.register_tokens.expand(B, -1, -1)
                x = [torch.cat([stream, registers], dim=1) for stream in x]
            if ss_cls_active and i == self.ss_cls_insert_layer:
                # Append learnable CLS token at the tail so template/search offsets stay intact.
                cls_tokens = self.ss_cls_token.expand(B, -1, -1)
                x = [torch.cat([stream, cls_tokens], dim=1) for stream in x]
            # Capture features BEFORE this block computes Q/K/V and AMG.
            if self.ss_alignment is not None and compute_ss and i in self.ss_layers:
                ss_losses.append(self.ss_alignment(x[0], x[1], lens_z))
            x, global_index_t, global_index_s, removed_index_s = blk(x, global_index_t, global_index_s, mask_x, ce_template_mask, ce_keep_rate)    
            # attns.append(attn)
            if self.ce_loc is not None and i in self.ce_loc:
                removed_indexes_s.append(removed_index_s)
        if self.add_cls_token:
            x_rgbs = x_rgbs[:, 1:, 1:]
            x_dtes = x_dtes[:, 1:, 1:]
        # 【最后一层之后】再做 LayerNorm，然后将前 64 个模板 token 与后 256 个搜索 token 分开。
        # 模板已通过注意力影响搜索特征；预测头只需要搜索网格，不再直接接收模板。
        # Measure pre-LayerNorm magnitudes; high register norms are a hypothesis, not forced.
        register_stats = {}
        if registers_active:
            visual_count = lens_z + lens_x
            register_stats = {
                'register_norm': torch.stack([stream[:, visual_count:].detach().norm(dim=-1).mean()
                                               for stream in x]).mean(),
                'patch_norm': torch.stack([stream[:, :visual_count].detach().norm(dim=-1).mean()
                                            for stream in x]).mean(),
            }
            x = [stream[:, :visual_count] for stream in x]
        elif ss_cls_active:
            visual_count = lens_z + lens_x
            x = [stream[:, :visual_count] for stream in x]
        # 归一化
        x_rgbs = self.norm(x[0])
        x_dtes = self.norm(x[1])
        lens_x_new = global_index_s[0].shape[1]
        lens_z_new = global_index_t.shape[1]
        #拆分
        z_rgb = x_rgbs[:, :lens_z_new]
        x_rgb = x_rgbs[:, lens_z_new:]
        z_dte = x_dtes[:, :lens_z_new]         
        x_dte = x_dtes[:, lens_z_new:]
        # 整理原始序列
        if removed_indexes_s and removed_indexes_s[0][0] is not None:
            removed_indexes_rgb = torch.cat([i[0]for i in removed_indexes_s], dim=1)
            removed_indexes_dte = torch.cat([i[1]for i in removed_indexes_s], dim=1)
            pruned_lens_x = lens_x - lens_x_new
            pad_xrgb = torch.zeros([B, pruned_lens_x, x_rgb.shape[2]], device=x_rgb.device)
            pad_xdte = torch.zeros([B, pruned_lens_x, x_dte.shape[2]], device=x_dte.device)
            x_rgb = torch.cat([x_rgb, pad_xrgb], dim=1)
            x_dte = torch.cat([x_dte, pad_xdte], dim=1)
            index_rgb = torch.cat([global_index_s[0], removed_indexes_rgb], dim=1)
            index_dte = torch.cat([global_index_s[1], removed_indexes_dte], dim=1)
            # recover original token order
            C = x_rgb.shape[-1]
            x_rgb = torch.zeros_like(x_rgb).scatter_(dim=1, index=index_rgb.unsqueeze(-1).expand(B, -1, C).to(torch.int64), src=x_rgb)
            x_dte = torch.zeros_like(x_dte).scatter_(dim=1, index=index_dte.unsqueeze(-1).expand(B, -1, C).to(torch.int64), src=x_dte)

        x_rgb = recover_tokens(x_rgb, lens_z_new, lens_x, mode=self.cat_mode)
        x_dte = recover_tokens(x_dte, lens_z_new, lens_x, mode=self.cat_mode)
        
        # 【论文 §3.4】逐位置逐通道相加，输出仍为 [B,256,768]。
        # 这里不是 cat：若改拼接会使通道变为 1536，预测头及预训练权重也要相应适配。

        # RGB和DTE两种模态的最终特征融合
        x_fusion = (x_rgb + x_dte if self.frequency_fusion is None else
                    self.frequency_fusion(x_rgb, x_dte, (H // self.patch_size, W // self.patch_size)))
        aux_dict = {
            'attns': attns
                    }

        aux_dict.update(register_stats)
        if ss_losses:
            for key in ss_losses[0]:
                aux_dict[key] = torch.stack([item[key] for item in ss_losses]).mean()
            # Execution order is ascending, even for an unsorted LAYERS config.
            for layer, losses in zip(sorted(self.ss_layers), ss_losses):
                for key, value in losses.items():
                    aux_dict[f"{key}_layer_{layer}"] = value

        return x_fusion, aux_dict

    def forward(self, z, x, ce_template_mask=None, ce_keep_rate=None,
                tnc_keep_rate=None,
                return_last_attn=False, compute_ss=None):

        features, aux_dict = self.forward_features(
            z, x, ce_template_mask=ce_template_mask, ce_keep_rate=ce_keep_rate,
            compute_ss=compute_ss)
        # Tracking adaptation of JVT Eq. (4): extrapolate search features before the head.
        # Same images and weights; removing registers is not the separately trained baseline.
        if not self.training and self.register_tokens is not None and self.register_guidance_scale > 0:
            without, _ = self.forward_features(
                z, x, ce_template_mask=ce_template_mask, ce_keep_rate=ce_keep_rate,
                compute_ss=False, use_registers=False)
            features = features + self.register_guidance_scale * (features - without)
        return features, aux_dict

def _create_vision_transformer(pretrained=False, **kwargs):
    model = VisionTransformerCE(**kwargs)

    if pretrained:
        if 'npz' in pretrained:
            model.load_pretrained(pretrained, prefix='')
        else:
            checkpoint = torch.load(pretrained, map_location="cpu")
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint["net"], strict=False)
            print('Load pretrained OSTrack from: ' + pretrained)
            print(f"missing_keys: {missing_keys}")
            print(f"unexpected_keys: {unexpected_keys}")

    return model


def vit_base_patch16_224_ce(pretrained=False, **kwargs):
    """ ViT-Base model (ViT-B/16) from original paper (https://arxiv.org/abs/2010.11929).
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, **kwargs)
    model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
    return model


def vit_large_patch16_224_ce_prompt(pretrained=False, **kwargs):
    """ ViT-Large model (ViT-L/16) from original paper (https://arxiv.org/abs/2010.11929).
    """
    model_kwargs = dict(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, **kwargs)
    model = _create_vision_transformer(pretrained=pretrained, **model_kwargs)
    return model
