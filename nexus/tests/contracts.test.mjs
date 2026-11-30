import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtempSync,readFileSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
const root=resolve(import.meta.dirname,'..');
const temp=mkdtempSync(join(tmpdir(),'cesr-nexus-test-'));
execFileSync(join(root,'node_modules/.bin/esbuild'),[join(root,'src/contracts.ts'),'--bundle','--platform=node','--format=esm',`--outfile=${join(temp,'contracts.mjs')}`]);
const {validateBatch,parseStrict}=await import(pathToFileURL(join(temp,'contracts.mjs')).href);
const fixtures=JSON.parse(readFileSync(join(root,'../schemas/fixtures/contribution_v1.json'),'utf8'));
test('shared contribution fixtures',()=>{
  for(const batch of fixtures.valid)assert.equal(validateBatch(batch),true);
  for(const sample of fixtures.invalid)assert.equal(validateBatch(sample.batch),false,sample.name);
});
test('raw JSON rejects duplicate keys, depth, and non-finite constants',()=>{
  for(const raw of ['{"x":1,"x":2}','{"a":{"b":1,"b":2}}','{"x":NaN}','[[[[[[[[[[1]]]]]]]]]]'])assert.throws(()=>parseStrict(raw));
});
test.after(()=>rmSync(temp,{recursive:true,force:true}));
