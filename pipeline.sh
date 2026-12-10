#!/usr/bin/env bash
# Independent scripted mode: direct calls, without Sisyphus.
set -euo pipefail
cd -- "$(dirname -- "$0")"
MODE=scripted
if (( $# != 0 )); then echo 'Usage: bash pipeline.sh' >&2; exit 2; fi
if [[ -e logs/$MODE ]]; then
    echo 'Existing scripted artifacts. Archive logs/scripted before a new run.' >&2
    exit 2
fi
mkdir -p "logs/$MODE" tests
exec > >(tee "logs/$MODE/session.log") 2>&1
agent() {
    local name="$1" iteration="$2"; shift 2
    echo "== iteration $iteration: $name =="
    opencode --pure run --agent "$name" --model openai/gpt-6.1-terra \
        "mode=$MODE iteration=$iteration. $* Следуй инструкции агента и AGENTS.md."
}
verify() {
    python3 - "$MODE" "$1" "$2" <<'PY'
import json, sys, xml.etree.ElementTree as ET
from pathlib import Path
m,n,a=sys.argv[1],int(sys.argv[2]),sys.argv[3]
b=Path('logs')/m/f'iteration-{n}'
def check(ok,msg):
    if not ok: raise SystemExit(msg)
def read(p): return json.loads(p.read_text())
def same(x,y): return x.is_file() and y.is_file() and x.read_bytes()==y.read_bytes()
if a in ('test-designer','env-engineer'):
    r=read(b/a/'stage.json')
    expected=['tests/test_attention.py'] if a=='test-designer' else ['requirements.txt','Dockerfile']
    check(r['mode']==m and r['iteration']==n and r['status']=='OK' and set(r['files'])==set(expected),'Invalid stage contract')
    check(all(Path(f).is_file() and Path(f).stat().st_size>0 for f in expected),'Missing artifact')
elif a=='test-runner':
    d=b/a; r=read(d/'run_result.json')
    check(r['mode']==m and r['iteration']==n and r['backend']=='triton_interpreter_cpu','Invalid runner contract')
    check(r['status']=='OK' and r['build_exit_code']==r['exit_code']==0 and r['tests']>0 and r['skipped']==r['failed']==r['errors']==0,'Build or tests failed; stop before audit')
    check(all((d/f).is_file() and (d/f).stat().st_size>0 for f in ('build.log','last_run.log','junit.xml','coverage.xml')),'Missing execution evidence')
    suites=ET.parse(d/'junit.xml').getroot(); suites=[suites] if suites.tag=='testsuite' else suites.findall('testsuite')
    check(all(sum(int(s.get(k,0)) for s in suites)==r[v] for k,v in [('tests','tests'),('skipped','skipped'),('failures','failed'),('errors','errors')]),'JUnit mismatch')
    check(same(d/'coverage.xml',Path('coverage.xml')),'Stale or missing root coverage')
    for f,stage in [('tests/test_attention.py','test-designer'),('requirements.txt','env-engineer'),('Dockerfile','env-engineer')]:
        check(same(Path(f),b/stage/Path(f).name),'Missing or changed input snapshot')
else:
    r=read(Path('pipeline_result.json')); saved=read(b/a/'pipeline_result.json')
    rate=float(ET.parse(b/'test-runner'/'coverage.xml').getroot().attrib['line-rate'])
    check(r==saved and r['mode']==m and r['iteration']==n and r['backend']=='triton_interpreter_cpu','Invalid audit contract')
    check(r['threshold']==80 and abs(r['coverage']-100*rate)<=0.011 and r['status']==('PASS' if rate>=.8 else 'FAIL'),'Audit does not match XML')
    check(isinstance(r['uncovered'],list) and isinstance(r['missing_branches'],list) and isinstance(r['recommendation'],str),'Incomplete audit')
    print(r['status'])
PY
}
for i in 1 2 3; do
    agent test-designer "$i" 'Создай или улучши тесты.'
    verify "$i" test-designer
    agent env-engineer "$i" 'Создай окружение Docker CPU.'
    verify "$i" env-engineer
    agent test-runner "$i" 'Собери образ и выполни тесты в контейнере.'
    verify "$i" test-runner
    agent coverage-auditor "$i" 'Проведи аудит покрытия, порог 80.'
    status=$(verify "$i" coverage-auditor)
    cat pipeline_result.json
    if [[ "$status" == PASS ]]; then
        echo "PASS at iteration $i"; exit 0
    fi
done
echo 'FAIL: coverage threshold not reached after 3 iterations.'
exit 1
