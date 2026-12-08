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
header(s,'01','Register 原理：为被挪用的 patch 提供额外计算空间','直接依据：Vision Transformers Need Registers，ICLR 2024，§2.2 与附录 D.1');
async function paperImage(slide,name,x,y,w,h,alt){const bytes=await fs.readFile(path.join(D,name));slide.images.add({blob:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength),contentType:'image/png',alt,fit:'contain',position:{left:x,top:y,width:w,height:h}});}
text(s,56,165,590,36,'论文假设：部分 patch 被用于全局计算',24,N,true);
box(s,56,214,4,92,T);
text(s,72,211,566,99,'“models learn to recognize redundant tokens, and to use them as places to store, process and retrieve global information.”',20,I);
text(s,72,307,566,49,'模型回收冗余 patch 以存取全局信息，\n这些位置的局部信息随之减少。',20,I);
text(s,56,366,590,32,'图 15：加入 register 后，patch 离群值消失',22,T,true);
await paperImage(s,'paper_fig15.png',56,404,590,188,'论文图15原图：无register时patch范数存在离群，4个register接管高范数行为');
box(s,673,165,1,430,L);
text(s,708,165,516,36,'解决方式：新增可学习的 register',24,N,true);
box(s,708,214,4,92,O);
text(s,724,211,489,99,'“We add these tokens after the patch embedding layer, with a learnable value, similarly to the [CLS] token.”',20,I);
await paperImage(s,'paper_fig6.png',710,318,510,171,'论文图6原图：register随空间token进入Transformer并在输出处丢弃');
text(s,710,494,510,59,'图 6：register 参与注意力与内部计算，\n训练和推理时都只使用 patch / CLS 输出。',19,I);
text(s,710,564,510,32,'原文现象：约 10 倍范数差异，>150 占 2.37%¹。',17,M);
box(s,56,609,1168,43,'#EDF5F5');
text(s,72,616,1136,33,'适用动机：存在少量被挪用的高范数离群 patch，且局部表征受到影响。',23,T,true);
foot(s,'来源：Darcet et al., arXiv:2309.16588v2，p.5 §2.2 / 图6、p.14 图15。¹ DINOv2-g，阈值不跨模型通用。');
s.speakerNotes.text='英文逐字节选自原文第5页§2.2。假设完整句：Having made these observations, we make the following hypothesis: large, sufficiently trained models learn to recognize redundant tokens, and to use them as places to store, process and retrieve global information. 接着原文说明局部信息被丢弃，并可能损害稠密预测。第二处原文完整句：We add these tokens after the patch embedding layer, with a learnable value, similarly to the [CLS] token. 图6（p.5）展示额外输入token，输出丢弃register。图15（p.14）展示高范数从patch转移到register。原文D.1：with registers, the norms of patch tokens do not contain outliers anymore, and the high-norm tokens are entirely contained in the set of registers. 约10倍来自引言，>150占2.37%来自图3，二者不能作为跨模型阈值。作者将全局计算分工作为假设，表1/4线性探测提供证据，未证明对所有模型必然成立。';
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
 const b=await P.export({slide:P.slides.items[i],format:'png',scale:1.5});await fs.writeFile(path.join(D,`enriched-slide-${i+1}.png`),new Uint8Array(await b.arrayBuffer()));
}
await(await PresentationFile.exportPptx(P)).save(path.join(D,'candidate_enriched.pptx'));
console.log('DRAFT_EXPORTED');
