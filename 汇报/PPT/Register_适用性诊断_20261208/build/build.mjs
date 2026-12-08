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
header(s,'01','Register 针对的是高范数离群 patch 被挪用的问题','论文依据：Vision Transformers Need Registers，ICLR 2024，arXiv:2309.16588v2');
text(s,56,170,600,36,'现象：少量 patch 与主体分布明显分离',25,N,true);
const bytes=await fs.readFile(path.join(D,'paper_fig3.png'));
s.images.add({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),contentType:'image/png',alt:'论文图3：DINO与DINOv2范数图和分布',fit:'contain',position:{left:42,top:214,width:620,height:210}});
text(s,62,430,560,36,'约 10 倍',44,T,true);
text(s,62,487,565,63,'离群 token 相对普通 token 的范数量级\nDINOv2-g：范数 >150 的 token 占 2.37%',22,I);
text(s,62,560,565,44,'多数范数为 0–100；阈值 150 仅适用于该模型。',16,M);
box(s,678,174,1,419,L);
text(s,714,171,500,36,'机制解释与实验证据',25,N,true);
text(s,714,226,480,34,'1  部分背景 patch 被回收',24,N,true);
text(s,714,267,480,63,'模型用其存储、处理全局信息，\n对应位置的局部信息减少。',22,I);
text(s,714,349,480,34,'2  增加可学习 register token',24,T,true);
text(s,714,390,480,63,'通过自注意力参与内部计算，\n为上述行为提供额外空间。',22,I);
text(s,714,472,480,34,'3  检查异常是否被接管',24,N,true);
text(s,714,513,480,75,'论文中 patch 离群值消失，\n高范数集中到 register（图 15）。',22,I);
box(s,56,605,1168,46,'#EDF5F5');text(s,72,613,1136,36,'应用动机：先确认存在高范数离群 patch，再检验 register 是否缓解该现象。',23,T,true);
foot(s,'来源：Darcet et al., 2024，§2.1–2.2、图3、图15、表4。全局计算分工为作者解释，有实验证据，非必然性定理。');
s.speakerNotes.text='来源：本地论文 thesis/论文/2309.16588v2.pdf。图3（原文第3页）说明多数patch范数0–100，>150占2.37%；正文引言称约10倍。图15（第14页）显示高范数行为转移至register。表4线性探测支持register承载全局信息。不同模型不可复用绝对阈值。本文从输入处预训练register，与本项目中间层插入、PEFT微调存在差别。';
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
 const b=await P.export({slide:P.slides.items[i],format:'png',scale:1.5});await fs.writeFile(path.join(D,`slide-${i+1}.png`),new Uint8Array(await b.arrayBuffer()));
}
await(await PresentationFile.exportPptx(P)).save(path.join(D,'candidate.pptx'));
console.log('DRAFT_EXPORTED');
