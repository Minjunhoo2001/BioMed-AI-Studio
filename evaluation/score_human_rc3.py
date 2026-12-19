import csv, json
from collections import Counter
from pathlib import Path

def score(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    result={'n_items':len(rows)}
    ids=[(r['case'],r['item_id']) for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError('Duplicate review IDs')
    for key,allowed,positive in [('entailment',{'supported','contradicted','insufficient','unassessable'},'supported'),('scientific_validity',{'correct','incorrect','unassessable'},'correct')]:
        labels=[r[key].strip().lower() for r in rows]; invalid=set(labels)-allowed-{''}
        if invalid: raise ValueError(f'Invalid {key} labels: {invalid}')
        counts=Counter(labels); decided=sum(counts[x] for x in allowed-{'unassessable'}); rated=len(rows)-counts['']
        result[key]={'counts':{x:counts[x] for x in sorted(allowed)},'unlabeled':counts[''],'n_decided':decided,'coverage':rated/len(rows) if rows else None,'positive_rate_among_decided':counts[positive]/decided if decided else None}
    return result

if __name__=='__main__':
    import sys
    print(json.dumps(score(sys.argv[1]),indent=2))
