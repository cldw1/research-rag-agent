"""Source-backed answer review with explicit AI provenance and immutable inputs."""

from collections import Counter
from copy import deepcopy
from pathlib import Path

from src.evaluation.answer_review import validate_reviews
from src.evaluation.multi_agent import read, usage_metrics
from src.evaluation.pdf_benchmark import sha256, verify_sources
from src.evaluation.multidoc_qa import resolve_cases
from src.storage.artifacts import fingerprint


APPLICABILITY_VERSION = 'reference-applicability-v1'
REVIEW_TEXT_VERSION = 'judge-rationale-fields-v1'


def normalize_review_text(judged):
    """Copy original rationale text across observed aliases; never invent text."""
    value, changes = deepcopy(judged), []
    valid = lambda text: isinstance(text,str) and bool(text.strip())
    if not valid(value.get('reason')) and valid(value.get('detailed_reason')):
        changes.append({'field':'reason','source_field':'detailed_reason','reason':'Exact copy of the original alternative rationale field.'})
        value['reason'] = value['detailed_reason']
    if not valid(value.get('paper_attribution_reason')) and valid(value.get('reason')):
        changes.append({'field':'paper_attribution_reason','source_field':'reason',
                        'reason':'Original overall rationale shared; no separate attribution explanation was returned.'})
        value['paper_attribution_reason'] = value['reason']
        value['paper_attribution_reason_source'] = 'shared_overall_reason'
    return value, changes


def normalize_applicability(judged, original):
    """Exclude only valid scores for a reference-inapplicable metric; audit edits."""
    if not isinstance(judged, dict):
        raise ValueError('Judge review must be an object')
    value, changes = deepcopy(judged), []
    if not original['has_missing_target'] and 'missing_information' in value and value['missing_information'] is not None:
        raw = value['missing_information']
        if type(raw) is not int or raw not in (0,1,2):
            raise ValueError('Invalid missing-information score')
        changes.append({'field':'missing_information','raw_value':raw,'normalized_value':None,
                        'reason':'All reference targets are answerable; this metric is inapplicable.'})
        value['missing_information'] = None
    return value, changes


def recorded_reviews(directory):
    """Recover the first exact completed request, never fuzzy-match answers."""
    cached = {}
    rows = [(path,read(path)) for path in Path(directory).glob('*.json')]
    for path,row in sorted(rows,key=lambda pair:(pair[1].get('started_ns',0),pair[0].name)):
        if fingerprint(row['request']) != row['request_sha256']:
            raise ValueError('Recorded judge request changed')
        if row['status'] != 'completed':
            continue
        if fingerprint(row['response']) != row['response_sha256']:
            raise ValueError('Recorded judge response changed')
        cached.setdefault(row['request_sha256'],{'response':row['response'],'path':str(path),
            'request_sha256':row['request_sha256'],'response_sha256':row['response_sha256']})
    return cached


def make_pack(run, sources_root):
    run = Path(run)
    manifest = read(run/'manifest.json')
    if fingerprint(manifest['inputs']) != manifest['identity']:
        raise ValueError('Generation manifest changed')
    baseline = Path(manifest['retrieval_run'])
    for name, digest in {**manifest['inputs']['baseline'], **manifest['inputs']['source_artifacts']}.items():
        if sha256((baseline/name).read_bytes()) != digest:
            raise ValueError('Frozen retrieval inputs changed')
    dataset = read(baseline/'dataset.json')
    spec_path = Path(manifest['spec'])
    if sha256(spec_path.read_bytes()) != manifest['inputs']['questions']:
        raise ValueError('Frozen question specification changed')
    expected_cases = resolve_cases(read(spec_path),dataset)
    requested = manifest['inputs'].get('question_ids')
    if requested:
        expected_cases = [c for c in expected_cases if c['question_id'] in requested]
    if read(run/'cases.json') != expected_cases[:manifest['inputs']['limit']]:
        raise ValueError('Frozen question population changed')
    native, checked = verify_sources(dataset, sources_root)
    canonical = {q['question_id']:q for q in dataset['questions']}
    chunks = {c['chunk_id']:c for rows in read(baseline/'chunks.json').values() for c in rows}
    aliases = {b['document_id']:b['paper_id'] for b in read(baseline/'summary.json')['builds']}
    pack, usages, io_count, pending = [], [], 0, []
    for path in (run/'model_io').rglob('*.json'):
        item = read(path)
        if fingerprint(item['request']) != item['request_sha256']:
            raise ValueError('Recorded model request changed')
        if item['status'] == 'completed':
            if fingerprint(item['response']) != item['response_sha256']:
                raise ValueError('Recorded model response changed')
            usages.append(item['response']['usage'])
        else:
            usages.append({})
        io_count += 1
    cases = read(run/'cases.json')
    for case in cases:
        if case['targets'] != [canonical[qid] for qid in case['source_question_ids']]:
            raise ValueError('Question reference labels changed')
        for variant in manifest['inputs']['variants']:
            key = case['question_id']+'--'+variant
            path = run/'records'/(case['question_id']+'-'+variant+'.json')
            if not path.exists() or read(path)['status'] != 'completed':
                pending.append(key)
                continue
            record = read(path)
            result = read(run/record['result_file'])
            if fingerprint(result) != record['result_sha256']:
                raise ValueError('Generated answer/result changed')
            sources = (result.get('rag_context') or {}).get('sources') or result['registered_sources']
            provided = []
            for source in sources:
                chunk = chunks[source['chunk_id']]
                if source['paper_id'] != chunk['paper_id'] or source['paper_id'] not in result['selected_document_ids']:
                    raise ValueError('Source attribution changed')
                provided.append({**source, 'paper_alias':aliases[source['paper_id']], 'text':chunk['text']})
            gold = []
            for target in case['targets']:
                for anchor in target['evidence']:
                    gold.append({'paper_alias':target['paper_id'], 'page_number':anchor['page_number'],
                        'text':native[target['paper_id']][(anchor['page_number'],anchor['block_index'])]['text'][anchor['char_start']:anchor['char_end']]})
            pack.append({'question_id':key, 'comparison_question_id':case['question_id'], 'variant':variant,
                'question':case['question'], 'answer':result['answer'], 'answer_sha256':sha256(result['answer'].encode()),
                'result_sha256':record['result_sha256'], 'answerable':any(t['answerable'] for t in case['targets']),
                'has_missing_target':any(not t['answerable'] for t in case['targets']),
                'references':{t['paper_id']:{'answerable':t['answerable'],'points':t['reference_points'],
                    'absence_review':t.get('absence_review')} for t in case['targets']},
                'gold_evidence':gold, 'provided_sources':provided, 'cited_numbers':result['cited_numbers'],
                'invalid_citations':result['invalid_citations'], 'verification':result.get('multi_agent',{}).get('answer_status'),
                'retrieval':record['retrieval']})
    return pack, {'source_identity':manifest['identity'], 'source_check':checked,
        'expected_outputs':len(cases)*len(manifest['inputs']['variants']), 'completed_outputs':len(pack),
        'pending_outputs':pending, 'generation_io_records':io_count, 'generation_usage':usage_metrics(usages)}


def validate_review(pack, review, rubric):
    if review.get('reviewer_type') != 'ai_source_audit' or review.get('independent_human_review') is not False:
        raise ValueError('Automatic review must remain explicitly AI, never human')
    validate_reviews(pack, review, rubric)
    lookup = {row['question_id']:row for row in pack}
    for row in review['records']:
        original = lookup[row['question_id']]
        if not {'paper_attribution','missing_information','result_sha256','paper_attribution_reason'} <= set(row):
            raise ValueError('All review fields must be explicit, including inapplicable null scores')
        if row.get('result_sha256') != original['result_sha256']:
            raise ValueError('Review result hash changed')
        for field in ('paper_attribution','missing_information'):
            value = row.get(field)
            if field == 'paper_attribution' and value is None and row['citation_support'] is None and row['citation_coverage'] is None:
                continue
            if field == 'missing_information' and not original['has_missing_target']:
                if value is not None:
                    raise ValueError('Missing-information score is inapplicable')
            elif type(value) is not int or value not in (0,1,2):
                raise ValueError('Invalid ownership/missing-information score')
        if not row.get('paper_attribution_reason','').strip():
            raise ValueError('Attribution rationale required')
    return True


def summarize_quality(pack, review, rubric, audit):
    validate_review(pack, review, rubric)
    lookup = {row['question_id']:row for row in review['records']}
    variants = {}
    for variant in sorted({row['variant'] for row in pack}):
        expected = [row for row in pack if row['variant'] == variant]
        scored = [lookup[row['question_id']] for row in expected if row['question_id'] in lookup]
        metric = {'completed_answers':len(expected), 'reviewed_answers':len(scored),
            'review_coverage':len(scored)/len(expected) if expected else None}
        for field in ('correctness','faithfulness','citation_support','citation_coverage','paper_attribution','missing_information'):
            values = [row[field] for row in scored if row[field] is not None]
            metric[field] = {'applicable':len(values), 'counts_0_1_2':dict(Counter(values)),
                'fully_correct_rate':values.count(2)/len(values) if values else None,
                'mean_0_2':sum(values)/len(values) if values else None}
        metric['grounded_complete_rate'] = sum(all(row[field] == 2 for field in
            ('correctness','faithfulness','citation_support','citation_coverage','paper_attribution')
            if row[field] is not None) and row['missing_information'] in (None,2) for row in scored)/len(scored) if scored else None
        variants[variant] = metric
    return {'scope':'AI source-audit judgments; human answer accuracy remains unmeasured',
        'reviewer_type':review['reviewer_type'], 'independent_human_metrics':None,
        'human_review_pending':True, 'variants':variants, 'audit':audit,
        'review_provenance':{k:review[k] for k in ('reviewer','reviewed_at','rubric_version')},
        'limitation':'Same-family model judging and AI-authored references may share errors. Repeated papers/questions are correlated.',
        'review_records':review['records']}
