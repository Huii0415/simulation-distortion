"""Verify S1 from the archive root, using the saved scores and anonymized ratings."""
from hashlib import sha256
from pathlib import Path
from math import isclose
import subprocess
import json
import sys

ROOT = Path(__file__).resolve().parent
CASES = [
    ('naming_trace/verify_refraction_trace.py','naming_trace/refraction_trace.json'),
    ('cocoa/recompute_common_sample.py','cocoa/common_sample_results.json'),
    ('cocoa/analyze_mechanism_ablation.py','cocoa/mechanism_results.json'),
    ('cocoa/analyze_pivot.py cocoa/pivot','cocoa/pivot_results.json'),
    ('cocoa/cluster_audit.py','cocoa/cluster_results.json'),
    ('msctd/recompute.py','msctd/results.json'),
    ('cocoa/order_policy.py','cocoa/order_policy.json'),
]


def check(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(check(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(check(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
    return a==b


def main():
    for line in (ROOT/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest,name=line.split('  ',1)
        if sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('File differs from the supplied archive: '+name)
    print('PASS  Archive integrity')
    results=[]
    for script, expected in CASES:
        raw=subprocess.check_output([sys.executable,'-B','-X','utf8',*script.split()],cwd=ROOT)
        data=json.loads(raw)
        if not check(json.loads((ROOT/expected).read_text(encoding='utf-8')),data):
            raise ValueError('Output differs from '+expected)
        results.append(data)
        print('PASS  '+script)
    _,base,mech,pivot,cluster,visual,posthoc=results
    a=cluster['all']
    c=cluster['collisions']
    flags=[
        posthoc["correct_label_B_choices"]==431, posthoc["correct_label_decisions_changed"]==189,
        isclose(posthoc["single_gain_pp"]["estimate"],2.734375),
        a['families']==70, a['pairs']==base['common_pairs']==128,
        a['correct_by_rule']['direct']['averaged_correct']==151,
        mech['conditions']['intake_1_handoff_1_qwen']['event_correct']==151,
        a['collisions']==pivot['strict_collision_count']==49,
        c['families']==40, cluster['upper_bound_correct']==207,
        c['correct_by_rule']['preserved']['both']==12,
        c['correct_by_rule']['preserved']['both_stable']==2,
        visual['translations']==192,visual['dialogues']==30,
        [visual['scores'][arm]['vsf_correct'] for arm in ('text','relevant','irrelevant')]==[53,51,53]]
    if not all(flags):
        raise ValueError('Key count check failed')
    print('PASS  Key counts in the manuscript')


if __name__=='__main__':
    main()
