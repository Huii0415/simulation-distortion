"""Additional diagnostics for the register audit. Python 3.11+, no inference or network."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random
from statistics import mean
from analyze_pivot import inspect, REGISTERS, ARMS
from run_audit import normalize, sha

ROOT = Path(__file__).resolve().parent
SEED = 94933
DRAWS = 10000


def read(file):
    return [json.loads(line) for line in (ROOT / file).read_text(encoding="utf-8").splitlines()]


def audit():
    pivots, scores = read("pivot/pivots.jsonl"), read("pivot/scores.jsonl")
    direct = read("qwen3-confirmation.jsonl")[1:]
    neutral = read("qwen3-neutral-scores.jsonl")[1:]
    assert len({x['id'] for x in pivots}) == 128
    rows = []
    for p, s, d, n in zip(pivots, scores, direct, neutral, strict=True):
        assert p['id'] == s['id'] == d['id'] == n['id']
        assert sha(normalize(p['source']).encode()) == d['family']
        check = inspect(p, s)
        raw = p['english']['formal']['text'] == p['english']['informal']['text']
        assert raw == check['collision']
        pairs = {a: [[x['probability'] for x in s['score'][r][a]] for r in REGISTERS] for a in ARMS}
        pairs['direct'] = [d['formal_probability_by_order'][r] for r in REGISTERS]
        pairs['neutral'] = [n['formal_probability_by_order']['unspecified']] * 2
        # First probability corresponds to the formal-origin request. Second to informal.
        def gold(probs):
            return [probs[0] >= .5, probs[1] < .5]
        entry = dict(id=p['id'], family=d['family'], cell=p['id'].rsplit(':',1)[0],
                     domain=d['domain'], collision=int(raw))
        for a, orders in pairs.items():
            avg = [mean(z) for z in orders]
            flags = gold(avg)
            entry[a] = sum(flags)/2
            entry[a+'_both'] = int(all(flags))
            entry[a+'_mass'] = (avg[0]+1-avg[1])/2
            entry[a+'_disagree'] = sum((x>=.5)!=(y>=.5) for x,y in orders)
            entry[a+'_ties'] = sum(x==.5 for x in avg)
            entry[a+'_near'] = sum(abs(x-.5)<.01 for x in avg)
            entry[a+'_min_margin'] = min(abs(x-.5) for x in avg)
            for k, order in enumerate(('formal_first','informal_first')):
                f = gold([o[k] for o in orders])
                entry[a+'_'+order] = sum(f)/2
                entry[a+'_'+order+'_both'] = int(all(f))
            entry[a+'_both_stable'] = int(all(entry[a+'_'+o+'_both'] for o in ('formal_first','informal_first')))
        rows.append(entry)
    return rows


def cluster_intervals(rows):
    """Resample English families within domain, retaining the observed language variants.
    Each estimand uses the original pair weights within each bootstrap sample.
    Conditional collision summaries use the observed collision subset of each draw.
    """
    groups = defaultdict(lambda:defaultdict(list))
    for r in rows:
        groups[r['domain']][r['family']].append(r)
    assert sum(map(len,groups.values())) == len(set(x['family'] for x in rows))
    def data(r):
        a,b,c = (r[k] for k in ARMS)
        z = r['collision']
        return (1,z,b-a,b-c,r['direct']-r['neutral'],z*(b-a),z*(b-c),z*r['preserved_both'],
                r['preserved_mass']-r['natural_mass'],r['preserved_mass']-r['reversed_mass'],
                r['preserved_both']-r['natural_both'],
                r['preserved_formal_first']-r['natural_formal_first'],
                r['preserved_informal_first']-r['natural_informal_first'])
    def totals(vectors):
        return tuple(map(sum,zip(*vectors)))
    units = [[totals(map(data,g)) for g in current.values()] for current in groups.values()]
    def estimates(vectors):
        t = totals(vectors)
        assert t[1]>0
        return [v/(t[1] if i in (5,6,7) else t[0]) for i,v in enumerate(t) if i]
    fields=('collision_share','preserved_minus_natural','preserved_minus_reversed','direct_minus_neutral',
            'collision_preserved_minus_natural','collision_preserved_minus_reversed','collision_both_preserved',
            'mass_preserved_minus_natural','mass_preserved_minus_reversed','both_preserved_minus_natural',
            'formal_first_preserved_minus_natural','informal_first_preserved_minus_natural')
    point=estimates([g for u in units for g in u])
    rng=Random(SEED)
    draws=[estimates([g for u in units for g in rng.choices(u,k=len(u))]) for _ in range(DRAWS)]
    ci={}
    for name,theta,values in zip(fields,point,zip(*draws),strict=True):
        sorted_values=sorted(values)
        ci[name]=dict(estimate=theta,ci95=[sorted_values[int(.025*DRAWS)],sorted_values[int(.975*DRAWS)-1]])
    return dict(domains={k:len(v) for k,v in groups.items()}, seed=SEED,draws=DRAWS,statistics=ci)


def details(rows):
    return dict(pairs=len(rows),families=len(set(r['family'] for r in rows)),
                collisions=sum(r['collision'] for r in rows),
                correct_by_rule={a:{key.lstrip('_') or 'averaged_correct':int(sum(r[a+key] for r in rows)*(2 if key in ('','_formal_first','_informal_first') else 1))
                                    for key in ('','_formal_first','_informal_first','_both','_formal_first_both',
                                                '_informal_first_both','_both_stable','_disagree','_near','_ties')}
                                 for a in (*ARMS,'direct','neutral')},
                mass={a:mean(r[a+'_mass'] for r in rows) for a in ARMS},
                both_correct_minimum_margin={str(m):sum(r['preserved_both'] and r['preserved_min_margin']>=m for r in rows)
                                               for m in (0,.0001,.001,.01,.05)})


def report():
    rows=audit()
    hist=Counter(Counter(r['family'] for r in rows).values())
    collisions=[r for r in rows if r['collision']]
    return dict(family_multiplicity=dict(hist),all=details(rows),collisions=details(collisions),
                cells={c:details([r for r in rows if r['cell']==c]) for c in sorted(set(r['cell'] for r in rows))},
                upper_bound_correct=2*len(rows)-len(collisions),cluster_bootstrap=cluster_intervals(rows))


if __name__=='__main__':
    print(json.dumps(report(),indent=2))
