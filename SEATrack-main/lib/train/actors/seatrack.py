import pdb
import math

from . import BaseActor
from lib.utils.box_ops import box_cxcywh_to_xyxy, box_xywh_to_xyxy
import torch
import torch.nn.functional as F
from ...utils.heapmap_utils import generate_heatmap
from ...utils.ce_utils import generate_mask_cond, adjust_keep_rate
from lib.train.admin import multigpu


class SEATrackActor(BaseActor):
    """ Actor for training seatrack models """

    def __init__(self, net, objective, loss_weight, settings, cfg=None):
        super().__init__(net, objective)
        self.loss_weight = loss_weight
        self.settings = settings
        self.bs = self.settings.batchsize  # batch size
        self.cfg = cfg
        if cfg is not None and cfg.MODEL.SS.ENABLED:
            if not math.isfinite(cfg.TRAIN.SS_WEIGHT) or cfg.TRAIN.SS_WEIGHT < 0:
                raise ValueError("TRAIN.SS_WEIGHT must be finite and nonnegative")

    def fix_bns(self):
        net = self.net.module if multigpu.is_multi_gpu(self.net) else self.net
        net.box_head.apply(self.fix_bn)

    def fix_bn(self, m):
        classname = m.__class__.__name__
        if classname.find('BatchNorm') != -1:
            m.eval()

    def __call__(self, data):
        """
        args:
            data - The input data, should contain the fields 'template', 'search', 'gt_bbox'.
            template_images: (N_t, batch, 3, H, W)
            search_images: (N_s, batch, 3, H, W)
        returns:
            loss    - the training loss
            status  -  dict containing detailed losses
        """
        # forward pass
        out_dict = self.forward_pass(data)

        # compute losses
        loss, status = self.compute_losses(out_dict, data)

        return loss, status

    # 【训练数据入口｜code.md §10】Loader输出 [帧数,B,6,H,W]，当前帧数为1。
    # 取出后模型接收 template=[B,6,128,128]、search=[B,6,256,256]。
    # 下方旧注释写320并非当前默认尺寸；实际尺寸以任务YAML和运行tensor为准。
    # Actor负责组织前向和loss，不负责 optimizer.step；更新在Trainer。
    def forward_pass(self, data):
        # currently only support 1 template and 1 search region
        assert len(data['template_images']) == 1
        assert len(data['search_images']) == 1

        template_list = []
        for i in range(self.settings.num_template):
            template_img_i = data['template_images'][i].view(-1,
                                                             *data['template_images'].shape[2:])  # (batch, 6, 128, 128)
            template_list.append(template_img_i)

        search_img = data['search_images'][0].view(-1, *data['search_images'].shape[2:])  # (batch, 6, 320, 320)

        box_mask_z = None
        ce_keep_rate = None
        if self.cfg.MODEL.BACKBONE.CE_LOC:
            box_mask_z = generate_mask_cond(self.cfg, template_list[0].shape[0], template_list[0].device,
                                            data['template_anno'][0])

            ce_start_epoch = self.cfg.TRAIN.CE_START_EPOCH
            ce_warm_epoch = self.cfg.TRAIN.CE_WARM_EPOCH
            ce_keep_rate = adjust_keep_rate(data['epoch'], warmup_epochs=ce_start_epoch,
                                                total_epochs=ce_start_epoch + ce_warm_epoch,
                                                ITERS_PER_EPOCH=1,
                                                base_keep_rate=self.cfg.MODEL.BACKBONE.CE_KEEP_RATIO[0])

        if len(template_list) == 1:
            template_list = template_list[0]

        out_dict = self.net(template=template_list,
                            search=search_img,
                            ce_template_mask=box_mask_z,
                            ce_keep_rate=ce_keep_rate,
                            return_last_attn=False,
                            compute_ss=self.cfg.MODEL.SS.ENABLED)

        return out_dict

    def compute_losses(self, pred_dict, gt_dict, return_status=True):
        # gt gaussian map
        # 【监督】真实框来自裁剪后的归一化 xywh，不是原图坐标。
        # 高斯图监督目标中心，形状[B,1,16,16]；框尺寸影响高斯半径。
        # 不是把整个目标框内部都标成1，精确中心为1、周围逐渐衰减。
        gt_bbox = gt_dict['search_anno'][-1]  # (Ns, batch, 4) (x1,y1,w,h) -> (batch, 4)
        gt_gaussian_maps = generate_heatmap(gt_dict['search_anno'], self.cfg.DATA.SEARCH.SIZE, self.cfg.MODEL.BACKBONE.STRIDE)
        gt_gaussian_maps = gt_gaussian_maps[-1].unsqueeze(1)  # (B,1,H,W)
        
        # import ipdb; ipdb.set_trace()
        # Get boxes
        pred_boxes = pred_dict['pred_boxes']
        if torch.isnan(pred_boxes).any():
            raise ValueError("Network outputs is NAN! Stop Training")
        num_queries = pred_boxes.size(1)
        # 预测框是cxcywh、真实框是xywh；先统一成角点xyxy，再计算L1/GIoU。
        # 若改坐标定义，需同时改head解码、Actor变换和Tracker逆映射。
        pred_boxes_vec = box_cxcywh_to_xyxy(pred_boxes).view(-1, 4)  # (B,N,4) --> (BN,4) (x1,y1,x2,y2)
        gt_boxes_vec = box_xywh_to_xyxy(gt_bbox)[:, None, :].repeat((1, num_queries, 1)).view(-1, 4).clamp(min=0.0,
                                                                                                           max=1.0)  # (B,4) --> (B,1,4) --> (BN,4)
        # compute giou and iou
        # 这里现有实现会将GIoU异常静默转成0；看到总loss正常不等于该项一定计算成功。
        # 调试新模型时应确认没有频繁触发此分支，避免丢失一部分监督。
        try:
            giou_loss, iou = self.objective['giou'](pred_boxes_vec, gt_boxes_vec)  # (BN,4) (BN,4)
        except:
            giou_loss, iou = torch.tensor(0.0).cuda(), torch.tensor(0.0).cuda()
        # compute l1 loss
        l1_loss = self.objective['l1'](pred_boxes_vec, gt_boxes_vec)  # (BN,4) (BN,4)
        # compute location loss
        if 'score_map' in pred_dict:
            location_loss = self.objective['focal'](pred_dict['score_map'], gt_gaussian_maps)
        else:
            location_loss = torch.tensor(0.0, device=l1_loss.device)
        # weighted sum
        # 【论文式(11)】默认 loss = 2*GIoU + 5*L1 + 1*focal。
        # L1比较归一化角点，GIoU比较框重叠与包围关系，focal监督中心图。
        # 下面跨模态KL相关语句被注释，当前没有启用额外的注意力对齐loss。
        loss = self.loss_weight['giou'] * giou_loss + self.loss_weight['l1'] * l1_loss + self.loss_weight['focal'] * location_loss
        ss_loss = None
        if self.cfg.MODEL.SS.ENABLED:
            if "ss_loss" not in pred_dict:
                raise RuntimeError("SS enabled but backbone did not return ss_loss")
            ss_loss = pred_dict["ss_loss"].mean()
            if not torch.isfinite(ss_loss):
                raise ValueError("SS loss is not finite")
            loss = loss + self.cfg.TRAIN.SS_WEIGHT * ss_loss
        # ce_dte2r = []
        # ce_r2dte = []
        # for i in [11]:
        #     ce_dte2r_i = self.objective['ce'](F.log_softmax(pred_dict['attns'][i][1], dim=-1), F.softmax(pred_dict['attns'][i][0], dim=-1))
        #     ce_dte2r.append(ce_dte2r_i)
        #     ce_r2dte_i = self.objective['ce'](F.log_softmax(pred_dict['attns'][i][0], dim=-1), F.softmax(pred_dict['attns'][i][1], dim=-1))
        #     ce_r2dte.append(ce_r2dte_i)
        # ce_dte2r = sum(ce_dte2r) / len(ce_dte2r)
        # ce_r2dte = sum(ce_r2dte) / len(ce_r2dte)
        # ce_loss = 0.7 * ce_dte2r + 0.3 * ce_r2dte
        # loss = 0.9 * loss + 0.1 * ce_loss
        if return_status:
            # status for log
            mean_iou = iou.detach().mean()
            status = {"Loss/total": loss.item(),
                      "Loss/giou": giou_loss.item(),
                      "Loss/l1": l1_loss.item(),
                      "Loss/location": location_loss.item(),
                    #   "Loss/ce_loss": ce_loss.item(),
                      "IoU": mean_iou.item()}
            if ss_loss is not None:
                for key, value in pred_dict.items():
                    if key.startswith(("ss_loss_layer_", "ss_template_layer_", "ss_search_layer_")):
                        status[f"Loss/{key}"] = value.detach().mean().item()
                status.update({"Loss/ss": ss_loss.item(),
                               "Loss/ss_template": pred_dict["ss_template"].mean().item(),
                               "Loss/ss_search": pred_dict["ss_search"].mean().item(),
                               "Loss/ss_weighted": self.cfg.TRAIN.SS_WEIGHT * ss_loss.item()})
            if 'decision_frequency_alpha' in pred_dict:
                alpha = pred_dict['decision_frequency_alpha']
                status["DFreq/rgb_low"] = alpha[0].item()
                status["DFreq/rgb_high"] = alpha[1].item()
            if 'dynfreq_low_mean' in pred_dict:
                status["DynFreq/rgb_low"] = pred_dict['dynfreq_low_mean'].item()
                status["DynFreq/rgb_high"] = pred_dict['dynfreq_high_mean'].item()
                status["DynFreq/low_std"] = pred_dict['dynfreq_low_std'].item()
                status["DynFreq/high_std"] = pred_dict['dynfreq_high_std'].item()
            return loss, status
        else:
            return loss