import fs from 'node:fs/promises';
import path from 'node:path';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const D=path.dirname(decodeURIComponent(new URL(import.meta.url).pathname)), W=path.resolve(D,'..');
const P=Presentation.create({slideSize:{width:1280,height:720}});
const F='PingFang SC',N='#17374F',T='#087F8C',O='#CC7339',I='#253A49',M='#627582',L='#D8E2E8';
function box(s,x,y,w,h,fill){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:'none',width:0}})}
function text(s,x,y,w,h,str,size=24,color=I,bold=false){let a=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});a.text=str;a.text.style={typeface:F,fontSize:size,color,bold};return a;}
function header(s,n,title,sub){s.background.fill='#FFFFFF';box(s,48,43,6,51,T);text(s,70,42,1130,58,title,36,N,true);text(s,70,110,1140,42,sub,20,M);}
function foot(s,txt){box(s,56,665,1168,1,L);text(s,56,674,1168,31,txt,13,M);}
let s=P.slides.add();
header(s,'01','论文证据：高范数离群 patch 承载了全局信息','Vision Transformers Need Registers，ICLR 2024：现象、空间位置与线性探测');
async function paperImage(slide,name,x,y,w,h,alt){const bytes=await fs.readFile(path.join(D,name));slide.images.add({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),contentType:'image/png',alt,fit:'contain',position:{left:x,top:y,width:w,height:h}});}
// Three evidence rows: conclusion, verbatim source, quantitative evidence.
text(s,56,160,274,36,'① 大模型出现高范数离群',21,N,true);
text(s,56,205,270,77,'约 10 倍范数，约 2% 占比。\n多种监督范式均有观察。',18,I);
text(s,350,160,535,90,'“they only appear after a sufficiently long training of a sufficiently big transformer.”',21,I);
text(s,350,252,535,32,'原文 p.2 引言；图 4c：DINOv2 的规模比较',15,T);
await paperImage(s,'paper_fig4c.png',940,153,270,142,'论文图4c：DINOv2不同模型规模的范数分布');
box(s,56,302,1168,1,L);
text(s,56,321,274,36,'② 背景冗余，局部信息少',21,N,true);
text(s,56,367,270,77,'常见于均匀背景，\n位置预测与像素重建更差。',19,I);
text(s,350,321,535,96,'“This matches qualitative observations (see Fig. 2) that they often appear in uniform, background areas.”',20,I);
text(s,350,420,535,28,'原文 p.4 §2.1；图 5b：局部信息线性探测',15,T);
await paperImage(s,'paper_fig5b.png',917,330,307,83,'论文图5b：离群token局部信息探测较差');
text(s,922,422,302,28,'normal / outlier：普通 / 离群 token',14,M);
box(s,56,459,1168,1,L);
text(s,56,478,274,36,'③ 离群 token 含全局信息',21,N,true);
text(s,56,524,270,65,'离群 patch 分类能力更强，\n部分数据集上接近 CLS¹。',18,I);
text(s,350,478,535,101,'“We see that outlier tokens have a much higher accuracy than regular ones, suggesting they are effectively storing global image information.”',19,I);
text(s,350,576,535,25,'原文 p.5 表 1 图注；实验：单 token 线性分类',15,T);
text(s,922,478,300,28,'Aircraft Top-1（表 1）',17,M);
text(s,922,511,180,28,'普通 patch',19,I);text(s,1130,511,90,28,'17.1%',19,I,true);
text(s,922,542,180,28,'离群 patch',19,T,true);text(s,1130,542,90,28,'79.1%',19,T,true);
text(s,922,573,180,28,'CLS',19,I);text(s,1130,573,90,28,'87.3%',19,I,true);
box(s,56,616,1168,39,'#EDF5F5');
text(s,72,620,1136,33,'动机：模型将冗余 patch 挪作全局计算空间，因此引入 register 接管该行为（§2.2）。',21,T,true);
foot(s,'注意：作者认为预训练范式、规模与时长均有影响（p.5）；背景为 often，非 always。¹ 接近程度随数据集变化。');
s.speakerNotes.text='用户要求的证据链，来源均为本地2309.16588v2.pdf。第一段逐字引文在p.2引言：they only appear after a sufficiently long training of a sufficiently big transformer. 同段报告roughly10x、around2%。p.3图4c对应说明only the three largest models exhibit outliers（在DINOv2的T/S/B/L/H/g比较中为L/H/g）。不能写成与参数量严格单调正相关。原文p.5最后说明预训练范式也起作用，OpenCLIP和DeiT-III在B/L均出现，故不能写成与预训练目标无关。第二引文p.4§2.1完整句，often表示经常，非总是。图5b：normal/outlier位置预测41.7/22.8，重建L2误差18.38/25.23。第三引文为p.5表1图注原文，Aircraft一列CLS87.3、normal17.1、outlier79.1，说明单个离群token含丰富全局类别信息；不是所有数据集都等同CLS。作者p.5§2.2将回收冗余token用于全局计算作为hypothesis，register是据此提出的修复。';
s=P.slides.add();
header(s,'02','Baseline 未出现同类极端离群，Register 的修复动机不成立','历史独立 RGB-T ep60 权重；LasHeR 24 条序列 × 8 帧 = 192 帧；全部 12 层均已统计');
const data=JSON.parse(await fs.readFile(path.join(D,'chart_data.json'),'utf8'));
for(const [k,label,x] of [['pre','末层 LayerNorm 前',56],['post','末层 LayerNorm 后',466]]){
 text(s,x,170,390,35,label,24,N,true);
 const d=data[k];s.charts.add('scatter',{
  position:{left:x-4,top:213,width:400,height:310},
  series:d.series.map((q,i)=>({name:q.name,xValues:d.categories.map(Number),values:q.values.map(v=>Number(v.toFixed(8))),line:{fill:i?O:T,width:2.5},marker:{symbol:'none'}})),
  scatterOptions:{style:'line'},hasLegend:true,legend:{position:'top',textStyle:{typeface:F,fontSize:14}},
  xAxis:{min:0,max:4,majorUnit:1,title:{text:'范数 / 同帧搜索 token 范数中位数',textStyle:{typeface:F,fontSize:13}},textStyle:{typeface:F,fontSize:13},line:{fill:L,width:1}},
  yAxis:{min:0,max:45,majorUnit:15,title:{text:'token 占比 (%)',textStyle:{typeface:F,fontSize:13}},textStyle:{typeface:F,fontSize:13},majorGridlines:{fill:L,width:1}},chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF'
 });
}
box(s,893,174,1,365,L);
text(s,922,174,304,35,'搜索 token 的极端倍数',23,N,true);
text(s,922,226,304,30,'同帧 max / median 的最大值',15,M);
text(s,1030,275,80,34,'RGB',18,M);text(s,1133,275,90,34,'热红外',18,M);
text(s,922,320,100,40,'LN 前',23,T,true);text(s,1030,320,85,40,'1.54',23,T,true);text(s,1133,320,85,40,'1.43',23,T,true);
text(s,922,371,100,40,'LN 后',23,O,true);text(s,1030,371,85,40,'3.28',23,O,true);text(s,1133,371,85,40,'3.36',23,O,true);
text(s,922,439,304,76,'全部 12 层 LN 前：\n相对同组中位数均 <2 倍。',18,I);
text(s,56,530,810,44,'LN 后虽有右侧长尾，仍无超过同帧中位数 5 倍或 10 倍的搜索 token。',17,M);
box(s,56,587,1168,65,'#EDF5F5');
text(s,73,598,1136,45,'结论：当前 baseline 不适合以“消除高范数离群 token”为目标引入 Register。',24,T,true);
foot(s,'边界：GT 前框裁剪、首帧固定模板，非闭环跟踪；2倍为描述性参照，不能据此证明 Register 在其他机制下无效。');
s.speakerNotes.text='原始数据：thesis/汇报/结果/Baseline_token范数_20261203/token_norms.npz、summary.json、layer_summary.json、samples.json。历史baseline SHA256 e2547abb9c45b5b47601fae155ee3ede8e6946b6448f694ed34996b18e09da4d，严格加载。seed20261203，192帧，每模态49152个search token，64模板+256搜索，12层。图为search范数按同帧搜索中位数归一化后，bin宽0.05的频数占比，非KDE。末层LN前最极端max/median：RGB1.5390297、TIR1.4280716。LN后RGB3.2801876、TIR3.3632615；>3倍分别5与3个，>5/10倍均0。跨全部12层/模板搜索LN前最大约1.938。未进行新的模型推理，仅复用2026-12-03实测结果。结论针对高范数修复动机，不声称理论否定register，也不外推所有闭环失败帧。';
for(let i=0;i<2;i++){
 const b=await P.export({slide:P.slides.items[i],format:'png',scale:1.5});await fs.writeFile(path.join(D,`evidence-slide-${i+1}.png`),new Uint8Array(await b.arrayBuffer()));
}
await(await PresentationFile.exportPptx(P)).save(path.join(D,'candidate_evidence.pptx'));
console.log('DRAFT_EXPORTED');
