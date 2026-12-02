from pathlib import Path
from xml.sax.saxutils import escape
import json,sys
P=Path(__file__).parent
NAVY='#16324F';TEAL='#087F8C';ORANGE='#C87832';INK='#263442';MUTED='#667784';LINE='#D7E1E6';PALE='#F1F6F7';WHITE='#FFFFFF'
BODY='Microsoft YaHei, Arial';TITLE='SimSun, Cambria'
def text(x,y,lines,size=24,color=INK,bold=False,font=BODY,anchor='start',leading=None):
 if isinstance(lines,str):lines=lines.split('\n')
 leading=leading or size*1.5
 a=f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-family="{font}" text-anchor="{anchor}"'+(' font-weight="bold"' if bold else '')+'>'
 if len(lines)==1:return a+escape(lines[0])+'</text>'
 return a+''.join(f'<tspan x="{x}" y="{y+i*leading}">{escape(s)}</tspan>' for i,s in enumerate(lines))+'</text>'
def rect(x,y,w,h,fill=PALE,stroke='none'):return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" stroke="{stroke}"/>'
def line(x,y,x2,y2,color=LINE,width=1,arrow=False):return f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"'+(' marker-end="url(#arrow)"' if arrow else '')+'/>'
def group(id,bounds,body):return f'<g id="{id}" data-pptx-bounds="{bounds}">{body}</g>'
def image(name,x,y,w,h):return f'<image href="../images/{name}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid meet"/>'
def header(k,title,sub=None):
 s=text(56,47,k,18,TEAL,bold=True)+text(56,103,title,40,NAVY,font=TITLE)
 if sub:s+=text(56,143,sub,18,MUTED)
 return group('header','56 26 1168 130',s)
def footer(n,source):return group('footer','56 664 1168 35',line(56,664,1224,664)+text(56,690,source,16,MUTED)+text(1224,690,f'{n:02} / 12',16,MUTED,anchor='end'))
def save(n,name,body,source='论文：Chen et al., PH-Reg, arXiv:2505.21501v3'):
 role='cover' if n==1 else 'ending' if n==12 else 'content'
 s=f'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720" font-family="{BODY}" font-size="24" data-pptx-page-role="{role}">\n'
 s+='<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><polygon points="0,0 10,5 0,10" fill="#087F8C"/></marker></defs>'
 s+='<rect id="background" data-pptx-role="background" x="0" y="0" width="1280" height="720" fill="#FFFFFF"/>'
 s+=body+footer(n,source)+'</svg>'
 (P/f'svg_output/{n:02}_{name}.svg').write_text(s)
 print(f'P{n:02} authored')
def formula(id,x,y,w,h,latex,preview,size=28):
 m={'latex':latex,'display':'block','font_size':size,'color':NAVY,'align':'left'}
 return f'<g id="{id}" data-pptx-replace-with="formula" data-pptx-x="{x}" data-pptx-y="{y}" data-pptx-width="{w}" data-pptx-height="{h}" data-pptx-bounds="{x} {y} {w} {h}"><metadata type="application/json">{escape(json.dumps(m))}</metadata>'+text(x,y+h*.68,preview,size,NAVY,font='Cambria')+'</g>'
def table(id,x,y,widths,heights,headers,rows,size=24,highlight=None):
 allrows=[headers]+rows;w=sum(widths);h=sum(heights);fallback='';cells=[]
 for ri,row in enumerate(allrows):
  yy=y+sum(heights[:ri]);pr=[]
  for ci,val in enumerate(row):
   xx=x+sum(widths[:ci]);fill=NAVY if ri==0 else (PALE if ri==highlight else WHITE)
   col=WHITE if ri==0 else INK;bd=ri==0 or ci==0;align='l' if ci==0 else 'ctr';fw='bold' if bd else 'normal'
   cell={'text':val,'fill':fill,'color':col,'bold':bd,'font_size':size,'align':align,'valign':'middle','padding':{'left':16,'right':16,'top':8,'bottom':8},'borders':{'left':{'style':'none'},'right':{'style':'none'},'top':{'style':'none'},'bottom':{'style':'solid','color':LINE,'width':1}}}
   pr.append(cell);fallback+=rect(xx,yy,widths[ci],heights[ri],fill)
   ls=val.split('\n');lead=size*1.4;baseline=yy+(heights[ri]-(len(ls)-1)*lead)/2+size*.34
   fallback+=text(xx+16 if ci==0 else xx+widths[ci]/2,baseline,ls,size,col,bd,anchor='start' if ci==0 else 'middle',leading=lead)
   fallback+=line(xx,yy+heights[ri],xx+widths[ci],yy+heights[ri])
  cells.append(pr)
 payload={'schema':'ppt-master.semantic-table.v2','name':id,'x':x,'y':y,'width':w,'height':h,'columns':cells[0],'rows':cells[1:],'column_widths':widths,'row_heights':heights,'defaults':{'run':{'font_family':BODY}}}
 return f'<g id="{id}" data-pptx-replace-with="table" data-pptx-bounds="{x} {y} {w} {h}"><metadata type="application/json">{escape(json.dumps(payload,ensure_ascii=False))}</metadata>{fallback}</g>'

# Each page is individually composed; helpers above supply only native atoms.
def first_five():
 # P01: question-led title owns left; abstract image is an independent right-hand metaphor.
 s=group('opening','56 60 600 90',text(56,86,'PAPER READING × RESEARCH PROGRESS',18,TEAL,bold=True)+line(56,116,600,116,TEAL,2))
 s+=group('cover-title','56 180 650 230',text(56,230,['从 PH-Reg 阅读','到 Register 跟踪实验'],52,NAVY,font=TITLE,leading=78)+text(58,388,'预训练跟踪器怎样有效使用 register？',28,INK))
 s+=group('cover-illustration','716 170 508 370',image('cover_concept.jpg',716,170,508,339)+text(716,535,'概念配图 · 不表示实证结果',16,MUTED))
 s+=group('paper-identity','56 455 650 140',text(56,480,'Vision Transformers with Self-Distilled Registers',24,NAVY,bold=True)+text(56,520,'NeurIPS 2025 · Yinjie Chen 等',18,MUTED)+text(56,580,'论文机制  /  当前实现  /  实验与下一步',24,TEAL))
 save(1,'opening',s,'组会阅读与进展 · 2026.12.02')
 # P02: broad figure juxtaposed with narrow interpretive column; no image alteration.
 s=header('01 / 问题','伪影会损害局部语义','加入 register 是候选机制，还需要让预训练模型学会使用它。')
 s+=group('artifact-evidence','56 210 794 370',image('phreg_fig1.jpg',56,210,794,365))
 s+=group('artifact-reading','890 205 334 410',line(870,212,870,606)+text(900,240,'看图时关注',26,TEAL,bold=True)+text(900,299,['同一物体内部的','局部表征是否一致。'],24)+text(900,417,['PH-Reg改善了图中的','特征与分割表现。'],24)+text(900,537,['这还不能直接推出','RGB-T跟踪会受益。'],24,ORANGE))
 save(2,'artifact_problem',s,'来源：Chen 等，PH-Reg，Fig. 1 · 原PDF裁图')
 # P03: framework as dominant evidence plane with native marginal interpretation.
 s=header('02 / 方法全貌','先构造干净目标，再训练学生','同一预训练 ViT 初始化教师与学生；教师保持冻结。')
 s+=group('framework-evidence','56 170 854 454',image('phreg_fig2.jpg',56,170,854,438))
 s+=group('framework-reading','950 180 274 450',text(950,210,'教师端',26,TEAL,bold=True)+text(950,254,['增强 → 对齐 → 平均','获得去噪特征'],24)+text(950,365,'学生端',26,TEAL,bold=True)+text(950,409,['加入16个register','学习教师特征'],24)+text(950,520,['训练有多视图；','推理只跑学生一次。'],24,ORANGE))
 save(3,'phreg_framework',s,'来源：Chen 等，PH-Reg，Fig. 2 · CLIP教师：NACLIP；学生：MaskCLIP输出')
 # P04: wide evidence band followed by native procedural exposition and loss.
 s=header('03 / 去噪监督','关键是对齐增强视图，而不是直接平均','图3展示去噪前后的密集特征可视化，不是跟踪效果图。')
 s+=group('denoising-evidence','56 166 1168 266',image('phreg_fig3.jpg',56,166,1168,266))
 s+=group('augmentation-procedure','56 449 1168 95',text(56,471,'1  生成10个视图',24,TEAL,bold=True)+text(56,508,'含原图、平移与翻转',18,MUTED)+text(450,471,'2  逆变换回原坐标',24,TEAL,bold=True)+text(450,508,'各轴平移±0.15；翻转概率0.5',18,MUTED)+text(892,471,'3  按有效覆盖平均',24,TEAL,bold=True)+text(892,508,'再监督学生的原图特征',18,MUTED))
 s+=formula('distillation-loss',56,558,1168,70,r'L=1-\cos(F_t,F_s)+\operatorname{MSE}(F_t,F_s)','L = 1 − cos(Fₜ, Fₛ) + MSE(Fₜ, Fₛ)',28)
 save(4,'denoising_target',s,'来源：Chen 等，PH-Reg，§3、Fig. 3 · t：去噪教师特征；s：学生特征')
 # P05: original two-panel ablation kept intact; comments beneath separate paper choice from transfer.
 s=header('04 / 数量与训练范围','16 个 register + 选择性解冻','这是原文的实验选择，不是对任意任务都最优的配置。')
 s+=group('ablation-evidence','56 170 1168 318',image('phreg_fig5.jpg',56,170,1168,318))
 s+=group('register-count','56 511 554 135',text(56,535,'数量：4 → 8 → 16，收益递减',24,TEAL,bold=True)+text(56,577,['左图比较register与解冻范围；','右图说明增加增强次数也逐渐饱和。'],24))
 s+=group('unfreezing-scope','664 511 560 135',text(664,535,'正文：位置 / patch嵌入 / 最后attention',24,TEAL,bold=True)+text(664,577,['附录的“最后Transformer层”表述更宽；','不直接支持“解冻后6层已被论文证明”。'],24))
 save(5,'paper_ablation',s,'来源：Chen 等，PH-Reg，§4.3、附录B.3、Fig. 5 · 精确解冻实现仍需核对作者代码')

if __name__=='__main__':
 if sys.argv[1]=='first':first_five()

def middle_five():
 # P06: exact 2x2 ablation as a real semantic table, with the conditional effects outside it.
 s=header('05 / 可归因证据','表 3：register 的增益依赖监督条件','同一蒸馏设定下的8个分割基准平均mIoU（%）；不是跟踪指标。')
 s+=table('ablation-table',56,190,[450,200,200,318],[56,62,62,62,62],['蒸馏设置','Register','去噪目标','平均mIoU（%）'],[['蒸馏基准','无','无','40.68'],['只加register','有','无','40.66'],['只加去噪','无','有','41.48'],['完整PH-Reg','有','有','41.85']],24,highlight=4)
 s+=group('marginal-effects','56 520 1168 120',text(56,549,'无去噪：−0.02 pp',26,ORANGE,bold=True)+text(600,549,'有去噪：+0.37 pp',26,TEAL,bold=True)+text(56,598,'完整方案相对蒸馏基准 +1.17 pp；32.21 → 41.85 涉及多个条件变化。',24)+text(56,635,'不能把全部提升归因于register本身。',24,ORANGE))
 save(6,'controlled_evidence',s,'来源：Chen 等，PH-Reg，Table 3 · pp表示百分点；原始MaskCLIP为32.21')
 # P07: matched paper evidence at two scales; norm plot is explicitly separated from task validity.
 s=header('06 / 诊断边界','伪影不一定高范数','范数、空间特征与下游性能，是三类不同的证据。')
 s+=group('norm-artifact-examples','56 180 650 380',image('phreg_fig6.jpg',56,180,650,342)+text(56,551,'原图：OpenAI CLIP / OpenCLIP也有低范数伪影',18,MUTED))
 s+=group('norm-distribution-evidence','754 180 470 245',image('phreg_fig7.jpg',754,210,470,140)+text(754,393,'原图：范数分布变化',18,MUTED))
 s+=group('diagnostic-implication','754 437 470 195',text(754,461,'对当前工作的约束',26,TEAL,bold=True)+text(754,503,['平均register范数低于patch，','不足以证明没有伪影。','更干净的图，也要用SR/MSR验证。'],24))
 s+=group('norm-qualifier','56 592 650 48',text(56,622,'DFN-CLIP / DINOv2还可出现高范数伪影。',24,ORANGE))
 save(7,'norm_is_not_outcome',s,'来源：Chen 等，PH-Reg，§4.3、Fig. 6 / Fig. 7 · 本项目尚未测空间平滑度')
 # P08: two actual modality paths, shared initialization branching, then remove before normalization.
 s=header('07 / 当前实现','我的 register：双流参与计算，输出前移除','4 × 768 = 3,072 个新参数；初值共享，进入两种模态后各自演化。')
 s+=group('register-initialization','56 184 250 92',rect(56,184,250,92,PALE)+text(76,220,'共享初始 register',24,TEAL,bold=True)+text(76,254,'4个token / 768维',18,MUTED))
 s+=group('initialization-edges','181 276 289 134',line(181,276,181,306,TEAL,2)+line(181,306,440,306,TEAL,2)+line(440,306,440,342,TEAL,2,True)+line(181,306,181,410,TEAL,2)+line(181,410,440,410,TEAL,2,True))
 s+=group('rgb-stream','56 342 1168 62',text(56,381,'RGB',24,NAVY,bold=True)+rect(156,342,220,62,PALE)+text(171,380,'前6或9个block',24)+line(378,373,407,373,TEAL,2,True)+rect(410,342,375,62,PALE)+text(427,380,'[template; search; register]',24)+line(786,373,820,373,TEAL,2,True)+rect(824,342,400,62,PALE)+text(842,380,'剩余block：attention / AMG',24))
 s+=group('ir-stream','56 428 1168 62',text(56,467,'IR',24,NAVY,bold=True)+rect(156,428,220,62,PALE)+text(171,466,'前6或9个block',24)+line(378,459,407,459,TEAL,2,True)+rect(410,428,375,62,PALE)+text(427,466,'[template; search; register]',24)+line(786,459,820,459,TEAL,2,True)+rect(824,428,400,62,PALE)+text(842,466,'剩余block：attention / AMG',24))
 s+=group('output-rule','56 523 1168 57',text(56,553,'末次LayerNorm前移除register → search [B,256,768] → 原融合 / CENTER头',24,TEAL,bold=True))
 s+=group('module-boundary','56 598 1168 45',text(56,625,'参与逐token MLP；不进入template / search的HMoE分组。当前无教师蒸馏。',24,ORANGE))
 save(8,'our_register_path',s,'来源：本项目 README_REGISTER_GUIDANCE.md 与材料核对记录 · 12层骨干，L6/L9均为“经过该层后插入”')
 # P09: common dimensions expose the supervision mismatch, then native RG formula.
 s=header('08 / 逐项对照','最关键的差别是监督信号','解冻更多层改变了适应能力，但没有自动引入PH-Reg的去噪目标。')
 s+=table('method-comparison',56,170,[172,450,546],[44,44,44,44,44,44,68,56],['维度','PH-Reg','当前RGB-T跟踪'],[['任务','密集语义 / 开放词汇分割','单目标跟踪'],['教师','冻结；CLIP端NACLIP','无教师'],['损失','去噪特征：余弦 + MSE','跟踪分类 + 回归'],['数量','16个register','4个register'],['插入','学生加入register','第6或9层后插入'],['解冻','位置、patch嵌入、\n最后attention层','PEFT；新方案再放开后6层\nQKV / proj / norm1'],['推理','学生一次；无RG','w=0一次；w>0两次骨干']],22)
 s+=formula('register-guidance',56,576,1168,62,r'F_{RG}=F_{reg}+w(F_{reg}-F_{no\ reg})','F_RG = F_reg + w(F_reg − F_no reg)',28)
 save(9,'supervision_comparison',s,'RG：同一训练权重的有/无register分支；无register分支不等于独立训练baseline · 来源：论文与项目实现')
 # P10: native table, precise numbers in notes; caveat is given sufficient visual weight.
 s=header('09 / 原 L9 全量结果','原方案没有一致的成功率提升','结果四舍五入至两位；差值为百分点（pp）。')
 s+=table('tracking-results',56,185,[470,349,349],[56,64,64,64],['方法','LasHeR SR（%）','RGBT234 MSR（%）'],[['历史baseline','57.51','63.73'],['Register · w=0','56.28','63.56'],['Register + RG · w=1','55.82','63.88']],24,highlight=3)
 s+=group('result-deltas','56 467 1168 75',text(56,493,'w=0 相对基线：−1.23 / −0.17 pp',26,ORANGE,bold=True)+text(56,534,'RG 相对 w=0：−0.46 / +0.32 pp，表现依赖数据集。',24))
 s+=group('result-boundaries','56 562 1168 82',rect(56,562,1168,82,PALE)+text(76,594,['历史训练预算未完全匹配；单seed；w=1未经过验证集调优。','不能据此断言register普遍无效；空间平滑度与精确FPS尚未测量。'],24))
 save(10,'previous_full_evaluation',s,'来源：全量结果分析.md，2026-11-26 · LasHeR 245序列/220703帧；RGBT234 234序列/116649帧')

if __name__=='__main__' and sys.argv[1]=='middle':middle_five()

def last_two():
 # P11: experiments are records, never performance bars; timestamp makes snapshot status explicit.
 s=header('10 / 近期实验','两组实验，各自只回答一个问题','L9 → L6：后续参与计算由3层增加到6层；再测试attention训练范围。')
 s+=table('training-record',56,180,[260,420,240,248],[56,82,82],['实验','检验问题','可训练参数','学习率'],[['L6 · PEFT','更早插入是否有帮助','639,396','4×10⁻⁴'],['L6 · attention','更大适应范围是否有帮助','14,822,820','新增4×10⁻⁵']],24,highlight=2)
 s+=group('attention-training-scope','56 427 1168 103',text(56,454,'新增 14,183,424 参数：blocks 6–11 的 QKV / proj / norm1',24,TEAL,bold=True)+text(56,497,'原MLP、norm2、patch嵌入、预测头及前6层原权重保持冻结。',24))
 s+=group('verified-training-status','56 548 1168 95',rect(56,548,1168,95,PALE)+text(76,578,'最后核验：12月2日 17:49（北京时间）· smoke与权重恢复检查通过',24,NAVY,bold=True)+text(76,614,'PEFT：epoch 16，3200/15000；attention：epoch 1，3200/15000。',24))
 save(11,'current_training_questions',s,'来源：runtime_verified.json（已有快照，非实时）· 新实验尚无全量结果；训练IoU不用于方法优劣比较')
 # P12: matched controls carry the decision, followed by a conditional future supervision idea.
 s=header('11 / 待验证计划','先分清 register、训练容量和 RG 的作用','下面是下一步建议，尚未实施；优先让结论可以归因。')
 s+=table('next-controls',56,183,[250,558,360],[56,74,74,74],['待做对照','控制什么','能回答什么'],[['无reg ↔ 有reg','相同训练预算 / seed / 解冻范围','register的独立作用'],['同权重 w=0 ↔ RG','相同checkpoint / 输入 / 评测设置','RG的额外作用'],['特征诊断 ↔ 任务指标','范数分布 + 空间图 + SR/MSR','表征变化能否转成收益']],24)
 s+=group('conditional-distillation','56 509 1168 126',line(56,509,1224,509,TEAL,2)+text(56,550,'控制清楚以后，再考虑同模态增强去噪蒸馏',28,TEAL,bold=True)+text(56,596,['借鉴PH-Reg的目标构造；RGB与IR分别保持对齐与互补，','不把两种模态强制拉成相同特征。'],24))
 save(12,'next_attributable_tests',s,'讨论重点：先补匹配的无register对照，还是同步准备特征诊断？ · 所有新增方案均为待做建议')

if __name__=='__main__' and sys.argv[1]=='last':last_two()
