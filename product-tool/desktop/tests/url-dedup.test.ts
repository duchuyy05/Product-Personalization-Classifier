import assert from 'node:assert/strict';
import test from 'node:test';
import Papa from 'papaparse';
import { mkdtemp, mkdir, rm } from 'node:fs/promises';
import { basename, dirname, join, resolve } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { buildDataset, planSelection, previewSelection, selectRows } from '../electron/csv.js';
import { exportRecords, serializeOutput } from '../electron/aggregation.js';
import { openDatabase } from '../electron/database.js';
import { JobManager } from '../electron/jobs.js';
import type { ImageResult, JobInput, Settings } from '../shared/contracts.js';

const a='https://example.test/a.png', b='https://example.test/b.png', c='https://example.test/c.png';
function dataset(rows: string[][]) {
  return buildDataset(Buffer.from(Papa.unparse({fields:['sku','brand','design','thumbnail'],data:rows})), 'duplicates.csv');
}
function input(data: ReturnType<typeof dataset>, changes: Partial<JobInput['selection']> = {}): JobInput {
  return {datasetId:data.id,mapping:{designColumn:'design',thumbnailColumn:'thumbnail'},
    selection:{startRow:null,endRow:null,filters:[],dropDuplicateImageRows:true,...changes}};
}

test('keeps first URL, preserves rows with new images, and drops fully seen URL sets independent of order',()=>{
  const data=dataset([['01','X',a,''],['02','X',a,''],['03','X',a+'|'+b,''],['04','X',b+'|'+a,''],['05','X',b,'']]);
  const request=input(data), plan=planSelection(data,request), preview=previewSelection(data,request);
  assert.deepEqual(plan.rows.map(r=>r.sourceRow),[1,3]);
  assert.deepEqual(plan.duplicates,[{sourceRow:2,duplicateOf:[1]},{sourceRow:4,duplicateOf:[3,1]},{sourceRow:5,duplicateOf:[3]}]);
  assert.equal(preview.matchedRows,5); assert.equal(preview.selectedRows,2);
  assert.equal(preview.duplicateRows,3); assert.equal(preview.uniqueImages,2);
  assert.deepEqual(preview.duplicateExamples,plan.duplicates);
});

test('uses mapped inference URLs: design takes priority, fallback thumbnail can match a prior design',()=>{
  const data=dataset([['01','X',a,c],['02','X',b,c],['03','X','',a],['04','X','null',b]]);
  const plan=planSelection(data,input(data));
  assert.deepEqual(plan.rows.map(r=>r.sourceRow),[1,2], 'Shared unused thumbnails must not hide distinct designs');
  assert.deepEqual(plan.duplicates.map(r=>r.sourceRow),[3,4]);
  const onlyThumbnails=input(data); onlyThumbnails.mapping.designColumn=null;
  assert.deepEqual(selectRows(data,onlyThumbnails).map(r=>r.sourceRow),[1,3,4]);
});

test('range and column filters run before URL deduplication',()=>{
  const data=dataset([['01','Y',a,''],['02','X',a,''],['03','X',a,''],['04','Y',b,''],['05','X',b,'']]);
  const request=input(data,{startRow:2,endRow:5,filters:[{id:'brand',column:'brand',operator:'equals',value:'X'}]});
  const plan=planSelection(data,request);
  assert.deepEqual(plan.rows.map(r=>r.sourceRow),[2,5]);
  assert.deepEqual(plan.duplicates,[{sourceRow:3,duplicateOf:[2]}]);
  const records=exportRecords(data,plan.rows,new Map(),plan.duplicates.map(r=>r.sourceRow));
  assert.deepEqual(records.map(r=>r.source_row_id),['1','2','4','5']);
  assert.match(records[0].note,/Ngoài phạm vi/); assert.match(records[2].note,/Ngoài phạm vi/);
});

test('does not merge empty or invalid cells and does not throw away a row with only repeated links inside its own cell',()=>{
  const data=dataset([['01','X','',''],['02','X','',''],['03','X','broken',''],['04','X','broken',''],['05','X',a+'|'+a,''],['06','X',a,'']]);
  const plan=planSelection(data,input(data));
  assert.deepEqual(plan.rows.map(r=>r.sourceRow),[1,2,3,4,5]);
  assert.deepEqual(plan.duplicates,[{sourceRow:6,duplicateOf:[5]}]);
  assert.equal(previewSelection(data,input(data)).rowsWithoutImages,4);
});

test('compares URL strings without removing query strings, fragments or case from path and query',()=>{
  const urls=[a,a+'?id=1',a+'?id=2',a+'?id=A',a+'?id=a',a+'#one',a+'#two',a.replace('/a.png','/A.png'),a.replace('https:','http:')];
  const data=dataset([...urls.map((url,i)=>[String(i),'X',url,'']),['repeat','X','  '+a+'  ','']]);
  const plan=planSelection(data,input(data));
  assert.equal(plan.rows.length,urls.length); assert.deepEqual(plan.duplicates,[{sourceRow:10,duplicateOf:[1]}]);
});

test('disabling deduplication and historical inputs retain duplicate products',()=>{
  const data=dataset([['01','X',a,''],['02','X',a,'']]);
  for (const value of [false,undefined]) {
    const request=input(data,{dropDuplicateImageRows:value});
    assert.equal(planSelection(data,request).rows.length,2);
    assert.equal(previewSelection(data,request).duplicateRows,0);
  }
  assert.throws(()=>selectRows(data,input(data,{dropDuplicateImageRows:'yes' as unknown as boolean})),/Tùy chọn/);
});

test('CSV export drops only excluded duplicates, preserves original IDs/cells and does not mutate input',()=>{
  const data=dataset([['0001','X',a,''],['0002','X',a,''],['0003','X',a+'|'+b,''],['0004','X',b+'|'+a,''],['0005','X',c,'']]);
  const original=structuredClone(data.rows), plan=planSelection(data,input(data));
  const results=new Map<string,ImageResult>([a,b,c].map((url,i)=>[url,{image_url:url,status:'ok',predicted_label:i===2?'personalized':'fixed'}]));
  const output=serializeOutput(data,plan.rows,results,plan.duplicates.map(r=>r.sourceRow));
  const records=Papa.parse<Record<string,string>>(output,{header:true}).data;
  assert.deepEqual(records.map(r=>r.source_row_id),['1','3','5']);
  assert.deepEqual(records.map(r=>r.sku),['0001','0003','0005']);
  assert.deepEqual(records.map(r=>r.predicted_label),['fixed','fixed','personalized']);
  assert.deepEqual(data.rows,original);
});

test('job submissions, history reload, preview and CSV export all retain the same deduplication decision',async t=>{
  const parent=resolve('.test-cache'); await mkdir(parent,{recursive:true});
  const directory=await mkdtemp(join(parent,'url-dedup-'));
  const path=join(directory,'history.sqlite'); let db=await openDatabase(path);
  t.after(async()=>{db.close();const target=resolve(directory);assert.equal(dirname(target),parent);assert.ok(basename(target).startsWith('url-dedup-'));await rm(target,{recursive:true,force:true});});
  const data=dataset([['01','X',a,''],['02','X',a,''],['03','X',a+'|'+b,''],['04','X',b+'|'+a,''],['05','X',c,'']]);
  db.putDataset(data); const request=input(data);
  const settings:Settings={endpointUrl:'https://example.test',apiKey:'synthetic-test-only',backendType:'pod',batchSize:2,saveAnnotations:false};
  const info={service:'product-personalizer',api_version:'1',ready:true,engine_mode:'mock',model_version:'dedup-test',policy_version:'dedup-test'};
  const submissions:string[]=[];
  t.mock.method(globalThis,'fetch',async(url:unknown,init?:RequestInit)=>{
    if(String(url).endsWith('/v1/info')) return Response.json(info);
    assert.equal(init?.method,'POST'); const body=JSON.parse(String(init?.body));
    const urls=body.images.map((image:{url:string})=>image.url); submissions.push(...urls);
    return Response.json({batch_id:body.batch_id,status:'completed',total:urls.length,completed:urls.length,
      engine_mode:'mock',model_version:info.model_version,policy_version:info.policy_version,
      results:urls.map((image_url:string)=>({image_url,status:'ok',predicted_label:image_url===c?'personalized':'fixed'}))});
  });
  let manager=new JobManager(db,()=>settings,()=>{},undefined,{pollMs:0});
  const job=await manager.start(request); const deadline=Date.now()+5000;
  while(manager.hasActiveJob()&&Date.now()<deadline) await sleep(5);
  assert.equal(manager.hasActiveJob(),false); assert.deepEqual(submissions,[a,b,c]);
  assert.equal(db.getJob(job.id).job.status,'completed'); assert.equal(db.getJob(job.id).job.completedRows,3);
  assert.equal(db.getJob(job.id).job.duplicateRowsRemoved,2); assert.equal(db.getJob(job.id).job.completedImages,3);
  db.close(); db=await openDatabase(path); manager=new JobManager(db,()=>settings,()=>{});
  const restored=db.getJob(job.id);
  assert.deepEqual(restored.excludedDuplicateRows?.map(r=>r.sourceRow),[2,4]);
  assert.deepEqual(manager.detail(job.id).preview.map(r=>r.source_row_id),['1','3','5']);
  assert.equal(manager.detail(job.id).preview[2].predicted_label,'personalized');
  assert.ok(db.getLogs(job.id).some(row=>row.message.includes('[URL_DEDUP]')));
  const csv=serializeOutput(data,restored.rows,db.getResults(job.id),restored.excludedDuplicateRows?.map(r=>r.sourceRow));
  assert.deepEqual(Papa.parse<Record<string,string>>(csv,{header:true}).data.map(r=>r.source_row_id),['1','3','5']);
});
