import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {spawnSync} from 'node:child_process';
import {Presentation,PresentationFile} from 'file:///C:/Users/physi/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/@oai/artifact-tool/dist/artifact_tool.mjs';
const root=process.cwd();
const modules='C:/Users/physi/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
process.env.RUNTIME_NODE_MODULES=modules;
const skillsBase='C:/Users/physi/.codex/plugins/cache/openai-primary-runtime/presentations';
const versions=(await fs.readdir(skillsBase)).sort();
const skill=path.join(skillsBase,versions.at(-1),'skills/presentations');
const {makeSpeakerNotesParagraphs,finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(skill+'/container_tools/artifact_tool_utils.mjs').href);
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(skill+'/container_tools/native_layout_slots.mjs').href);
const d=JSON.parse(await fs.readFile('results/feedback_2026-12-04/submission_data.json','utf8'));
const tmp=path.join(root,'tmp/slides-final');await fs.mkdir(tmp,{recursive:true});
const out=path.join(root,'output/slides');await fs.mkdir(out,{recursive:true});
const p=Presentation.create({slideSize:{width:1280,height:720}});
const font='Arial',ink='#17313B',teal='#146B71',gold='#BB7018',muted='#4D626B';
const line={style:'solid',fill:'none',width:0};
function box(slide,name,text,x,y,w,h,size=20,color=ink,bold=false){
 const s=slide.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line});
 s.text=text;s.text.style={fontFamily:font,fontSize:size+'pt',color,bold,verticalAlignment:'top',insets:0};return s;
}
const master=p.masters.add('Feedback body');
addSlideNumber(master,{position:{left:1180,top:674,width:45,height:22},style:{fontFamily:font,fontSize:'11pt',color:muted,alignment:'right'}});
box(master,'Footer','Pattern Recognition 2026',56,674,500,24,11,muted);
const layout=p.layouts.add('Feedback result');layout.setParentLayoutId(master.id);
const titleSlot=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:56,top:44,width:1168,height:58},style:{fontFamily:font,fontSize:'32pt',bold:true,color:ink,insets:0}});
const subtitleSlot=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:56,top:112,width:1168,height:58},style:{fontFamily:font,fontSize:'18pt',color:muted,insets:0}});
function body(title,subtitle){const s=p.slides.add({layoutId:layout.id});s.background.fill='#FFFFFF';fillLayoutSlot(s,titleSlot,title);fillLayoutSlot(s,subtitleSlot,subtitle);return s;}
function notes(slide,cues,sources){slide.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources});}
function chart(slide,type,categories,series,frame,ytitle,min=0,max=100){
 series=series.map(s=>({...s,values:s.values.map(v=>Number(v.toFixed(8)))}));
 const textStyle={typeface:font,fontSize:'16pt',fill:ink};
 const c=slide.charts.add(type,{position:frame,categories,series,hasLegend:series.length>1,
  legend:{position:'bottom',textStyle},barOptions:{direction:'column',grouping:'clustered',gapWidth:120},
  chartFill:'#FFFFFF',chartLine:line,plotAreaFill:'#FFFFFF',plotAreaLine:line,
  xAxis:{textStyle},yAxis:{min,max,majorUnit:20,title:{text:ytitle,textStyle},textStyle,majorGridlines:{style:'solid',fill:'#DDE4E7',width:1}},
  dataLabels:type==='bar'?{showValue:true,showCategoryName:false,showSeriesName:false,showLegendKey:false,numberFormatCode:'0.00',numberFormatSourceLinked:false,position:'outEnd',textStyle:{...textStyle,fontSize:'15pt'}}:{showValue:false}});
 applyPresentationChartFont(c,{fontFamily:font});return c;
}
const fresh=(pr,m)=>d.summary.find(r=>r.protocol===pr&&r.method===m);
const pct=x=>(100*x).toFixed(2);
const pm=r=>`${pct(r.macro_f1_mean)} ± ${pct(r.macro_f1_sd)}%`;
// A plain academic cover is deliberate for this short instructor-feedback deck.
const cover=p.slides.add();cover.background.fill=ink;
box(cover,'Title','Project feedback\nand revisions',64,158,1120,170,44,'#FFFFFF',true);
box(cover,'Subtitle','Spectral-spatial land-cover classification with SVM',66,360,1120,60,23,'#DCEAEC');
box(cover,'Authors','Himanshu Sinha  S20240020290\nGhule Yash Mahesh  S20240020288',66,470,1050,80,20,'#FFFFFF');
const date=box(cover,'Date','5 December 2026',66,604,1000,34,17,'#DCEAEC');date.text.italic=true;
notes(cover,['The four instructor comments led to a threshold sweep, a matched MNF spatial experiment, spatial holdouts and a count-based error explanation.','All numerical results come from saved runs. The notebook fits a separate one-seed demonstration.'],['report/final_report.md','results/feedback_2026-12-04/manifest.json']);
let s=body('1. Correlation threshold sensitivity','Six prespecified thresholds, five seeds and the same SVM grid on buffered blocks');
const thresholds=[.8,.9,.95,.98,.99,.995];
const vals=m=>thresholds.map(t=>100*d.threshold_summary.find(r=>r.method===m&&r.threshold===t).f1);
chart(s,'line',thresholds.map(String),[{name:'Selected only',values:vals('selected'),line:{style:'solid',fill:gold,width:3},marker:{symbol:'circle',size:7}},{name:'Selected + spatial',values:vals('selected_spatial'),line:{style:'solid',fill:teal,width:3},marker:{symbol:'circle',size:7}}],{left:56,top:205,width:775,height:390},'Validation macro-F1 (%)',40,100);
const lo=d.threshold_summary.find(r=>r.method==='selected'&&r.threshold===.95),hi=d.threshold_summary.find(r=>r.method==='selected'&&r.threshold===.995);
box(s,'Panel heading','Band counts',875,218,340,38,22,ink,true);
box(s,'Counts',`τ = 0.95: ${lo.band_min}–${lo.band_max} bands\nτ = 0.995: ${hi.band_min}–${hi.band_max} bands`,875,274,340,96,20);
box(s,'Selection rule','Validation chooses each threshold. Test scores assess only the selected model.',875,398,340,130,20);
box(s,'Uncertainty','Means shown. Report Figure 2 includes SD across seeds.',56,620,1140,30,14,muted);
notes(s,['The original random-pixel run kept six bands at 0.95. Buffered-block fits retain a small varying set.','Both the spectral-only and spatial models use all bands retained at each threshold. Test scores do not select a threshold.'],['Report Section VI, Table III and Figure 2','results/feedback_2026-12-04/threshold_summary.csv']);
s=body('2. MNF-20 with spatial statistics','Exactly 20 components in each pair, with 20 versus 60 classifier inputs');
chart(s,'bar',['Random pixels','Buffered blocks'],[{name:'MNF-20',values:['pixel','spatial_block'].map(pr=>100*fresh(pr,'mnf20').macro_f1_mean),fill:gold},{name:'MNF-20 + spatial',values:['pixel','spatial_block'].map(pr=>100*fresh(pr,'mnf20_spatial').macro_f1_mean),fill:teal}],{left:56,top:205,width:775,height:390},'Test macro-F1 (%)',0,110);
box(s,'Panel heading','Paired change',875,218,340,40,22,ink,true);
for(let i=0;i<2;i++){const delta=d.mnf_deltas[i];box(s,'MNF change '+i,`${i===0?'Random pixels':'Buffered blocks'}\n${delta.mean>=0?'+':''}${delta.mean.toFixed(2)} ± ${delta.sd.toFixed(2)} pp`,875,280+i*134,340,100,20);}
box(s,'Uncertainty','Mean scores shown. Paired changes report mean ± sample SD over five seeds.',56,620,1140,30,14,muted);
notes(s,['Both variants share training-only spectral scaling, neighbour noise pairs and the fitted MNF transform.','The spatial version adds 3×3 means and standard deviations of the 20 projected components. Each representation tunes the same four SVM candidates.'],['Report Section VII, Table IV and Figure 3','results/feedback_2026-12-04/per_seed.csv']);
s=body('3. Spatial separation changes the result','Buffered blocks preserve all nine classes; the contiguous row test contains only six');
const b=d.baseline.find(r=>r.method==='E5');
chart(s,'bar',['Random pixels','Buffered blocks'],[{name:'FRSS-SVM',values:[100*b.macro_f1_mean_pixel,100*b.macro_f1_mean_spatial],fill:teal}],{left:56,top:210,width:730,height:385},'Test macro-F1 (%)',0,110);
box(s,'Panel heading','−5.24 percentage points',830,218,395,45,24,ink,true);
box(s,'Caveat','Different test locations and class proportions also change. This is not a causal estimate of leakage alone.',830,284,395,120,19);
box(s,'Row result',`Top/bottom test: ${pct(d.row_six_mean)} ± ${pct(d.row_six_sd)}% macro-F1 over six present classes`,830,435,395,110,19);
box(s,'Absent classes','Cotton, sesame and narrow-leaf soybean are absent from the bottom test region.',56,620,1140,34,15,muted);
notes(s,['The original FRSS-SVM result changes from 92.94 ± 0.48% to 87.70 ± 3.04% macro-F1.','Square erosion and support checks prevent direct 3×3 train/validation/test footprint overlap.','Fixed-nine-class row macro-F1 has a 66.67% ceiling because three test classes are absent. The report gives both denominators and complete coverage.'],['Report Sections V and VIII, Tables II and V','results/spatial_block_2026-11-05/comparison.csv','results/feedback_2026-12-04/row_holdout/seed_7/coverage.json']);
s=body('4. False positives explain low precision','Original random-pixel FRSS-SVM results, with error counts pooled across five splits');
const classes=d.per_class_pixel.filter(r=>[5,9].includes(r.class_id));
chart(s,'bar',['Narrow-leaf soybean','Mixed weed'],[{name:'Precision',values:classes.map(r=>100*r.precision_mean),fill:gold},{name:'Recall',values:classes.map(r=>100*r.recall_mean),fill:teal}],{left:56,top:210,width:740,height:385},'Class score (%)',0,110);
box(s,'Panel heading','Main source of false positives',830,218,395,70,22,ink,true);
box(s,'False positives','Broad-leaf soybean contributes\n1,292 of 1,493 for narrow-leaf soybean\n850 of 1,326 for mixed weed',830,310,395,174,19);
box(s,'Interpretation','A small error rate from a large class can overwhelm a smaller class.',830,514,395,80,19);
notes(s,['Pooled counts and the average of per-seed precision are different aggregations. The bars show per-seed means.','Similar crop spectra, boundary mixing and altered training priors are plausible explanations. Only the confusion directions and counts are directly demonstrated here.'],['Report Section IX, Table VI and Figure 5','report/evidence/pixel/seed_*/E5.json']);
s=body('Submission and reproduction','The notebook runs real models automatically; the report uses the complete five-seed study');
box(s,'Panel heading','Deliverables',56,218,560,45,24,ink,true);
box(s,'Files','Single-column IEEE-style report\n\nStandalone executable notebook\n\nShort feedback revision deck',56,290,560,235,22);
box(s,'Panel heading','Run All',690,218,530,45,24,ink,true);
box(s,'Execution','No input prompts or file selection\n\nData included in the submission ZIP\n\nOne-seed demo plus full reproduction functions',690,290,530,235,20);
box(s,'Authorship','AI assistance is disclosed in the report. Performance values come from saved model evaluations.',56,604,1168,45,17,muted);
notes(s,['A fresh notebook run was tested in an isolated folder with embedded source and bundled data. Do not present its one-seed scores as five-seed estimates.','Missing packages or absent data require internet access. A prepared environment and bundled data allow execution without downloads.','Distinguish the one-seed demonstration from the five-seed report and explain the class-coverage limitation.'],['Final_Demo.ipynb','README.md','IMPLEMENTATION_LOG.md']);
for(let i=0;i<p.slides.items.length;i++){
 const b=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(path.join(tmp,`slide-${i+1}.png`),new Uint8Array(await b.arrayBuffer()));
 const layout=await p.slides.items[i].export({format:'layout'});await fs.writeFile(path.join(tmp,`slide-${i+1}.json`),await layout.text());
}
const candidate=path.join(tmp,'candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidate);
const final=path.join(out,'feedback_revisions.pptx');
const runtimePython='C:/Users/physi/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe';
const listing=spawnSync(runtimePython,['-c',"import zipfile,json,sys; z=zipfile.ZipFile(sys.argv[1]); print(json.dumps(sorted(n for n in z.namelist() if '/charts/chart' in n and n.endswith('.xml') and '/_rels/' not in n)))",candidate],{encoding:'utf8'});
if(listing.status!==0)throw new Error(listing.stderr);
const chartParts=JSON.parse(listing.stdout);if(chartParts.length!==4)throw new Error('Expected four chart parts');
const sourceNotes=[
 'Validation macro-F1 means, results/feedback_2026-12-04/threshold_summary.csv. Five seeds. Fractions converted to percent.',
 'Fixed MNF-20 comparison, results/feedback_2026-12-04/summary.csv. Five seeds. Fractions converted to percent.',
 'FRSS-SVM test macro-F1, results/spatial_block_2026-11-05/comparison.csv. Five seeds.',
 'FRSS-SVM mean class precision and recall, report/evidence/per_class_summary.csv. Five random-pixel splits.'];
const chartSources=Object.fromEntries(chartParts.map((part,i)=>[part,sourceNotes[i]]));
const result=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:final,
 pythonExecutable:'C:/Users/physi/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe',
 integrityValidatorPath:skill+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:skill+'/container_tools/inspect_presentation_layout_geometry.py',
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry'],
 requiredNativeChartOwnerSlides:[2,3,4,5],requiredNativeTableOwnerSlides:[],
 materializeLiteralChartWorkbooks:true,
 chartSources,
 fontPolicy:{basis:'design',families:[font]},verifyArtifactToolImport:true,receiptPath:path.join(tmp,'validation.json')});
console.log(JSON.stringify(result));
