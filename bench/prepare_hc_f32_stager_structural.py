#!/usr/bin/env python3
"""Prepare test-only structural continuation; unchanged numeric gates remain failed."""
import pathlib,argparse,subprocess,json,hashlib,shutil
p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();out=a.output.resolve();repo=pathlib.Path(__file__).resolve().parents[1]
subprocess.run(['python3',str(repo/'bench/prepare_hc_f32_stager_qualification.py'),'--output',str(out)],check=True)
def patch(file,old,new):
 s=file.read_text();assert s.count(old)==1,(file,old);file.write_text(s.replace(old,new))
h=out/'prefill/hc_f32_stager_boundary_fixture.h';patch(h,'static int hc_stager_phase=0;','static int hc_stager_phase=0;\nstatic size_t hc_structural_numeric_failures=0;')
patch(h,'if(!valid){++failures;need(false,"full actual boundary numeric budget");}','need(m.valid,"finite valid boundary error metric");if(!valid){++failures;++hc_structural_numeric_failures;printf("NUMERICAL_GATE_FAILED boundary field%s request%llu layer%d pos%d unchanged_budget1\\n",label,(unsigned long long)b.request_hash,b.layer,b.position);}')
patch(h,'need(m.valid&&m.nmse<=1e-7&&m.maxabs<=1e-3*std::max(1.,m.refmax),"journal floats unchanged numerical gate");','need(m.valid,"finite journal numerical metric");const bool valid=m.nmse<=1e-7&&m.maxabs<=1e-3*std::max(1.,m.refmax);printf("JOURNAL_NUMERIC elements%zu nmse%.9g maxabs%.9g refmax%.9g gate_pass%d\\n",n,m.nmse,m.maxabs,m.refmax,int(valid));if(!valid)++hc_structural_numeric_failures;')
f=out/'prefill/cohort_stager_fixture.h';patch(f,'if(!owner_compare)need(valid,"cohortstatenumericbudget");','need(m.valid,"finite serial/cohort metric");')
patch(f,'if(numerical_failures){printf("OWNER_COMPARE complete numerical_failures%zu; serial quality remains FAILED\\n",numerical_failures);need(false,"cohortstatenumericbudget");}','hc_structural_numeric_failures+=numerical_failures;printf("STRUCTURAL_COHORT_REACHED_END serial_numeric_failures%zu boundary_numeric_failures%zu; no_numeric_acceptance_claim1\\n",numerical_failures,hc_structural_numeric_failures);')
m=out/'prefill/check_stager_executor.cpp';patch(m,'need(test_bank->snapshot().used==0,"cohortticketsrefunded");return;','need(test_bank->snapshot().used==0,"cohortticketsrefunded");printf("STRUCTURAL_DIAGNOSTIC_COMPLETE boundaries31 refunds0 numeric_failures%zu\\n",hc_structural_numeric_failures);return;')
patch(m,'argc>2?atoi(argv[2]):0);}catch','argc>2?atoi(argv[2]):0);if(hc_structural_numeric_failures){fprintf(stderr,"QUALITY_GATES_FAILED count%zu unchanged_thresholds1 AFTER_CLEANUP1\\n",hc_structural_numeric_failures);return 2;}}catch')
# Compose only runtime file paths; immutable source/device objects are never built.
old=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-rms-fusion-backend-v1/candidate';composed=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-rms-fusion-selector-composed-v1/libggml-hip.so.0.9.11';bank=out/'runtime';bank.mkdir()
for f in old.iterdir():
 if f.is_file():shutil.copy2(composed if f.name.startswith('libggml-hip.so')else f,bank/f.name)
j=json.loads((out/'plan.json').read_text());j['commands']=[[v.replace(str(old),str(bank))for v in cmd]for cmd in j['commands']];j['environment']['LD_LIBRARY_PATH']=str(bank)+':/opt/rocm/lib';j['scope']='STRUCTURAL DIAGNOSTIC; numerical gates unchanged/reported FAILED; no quality or timing claim';j['generated_pins']={f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()for f in j['generated_pins']};j['runtime_pins']={str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in bank.iterdir()if f.is_file()};j['quality_failure_exit_after_cleanup']=2;(out/'plan.json').write_text(json.dumps(j,indent=2)+'\n')
(out/'build-pins.json').write_text(json.dumps(j['runtime_pins'],indent=2)+'\n')
print(out/'plan.json')
