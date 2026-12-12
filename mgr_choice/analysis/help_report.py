"""Paired, text-free results for the frozen help-seeking experiment. Standard library only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ctxmgr.bcp.judge import verdict_kind

DESIGN = ('benchmark', 'budget', 'actor', 'manager', 'condition', 'tag', 'family', 'level', 'seed',
          'instance_id')
TOKEN_FIELDS = ('prompt_tokens', 'completion_tokens', 'cached_tokens')
ROLES = ('actor', 'manager', 'probe')
SESSION_KINDS = {
    'actor_request', 'harness_trigger', 'manager_watch', 'policy_request', 'help_value_edit'
}
PROBE_MODES = {'mgr_choice', 'mgr_random', 'mgr_sham'}
COUNT_FIELDS = ('actor_command_markers', 'spontaneous_requests_serviced', 'probe_calls',
                'eligible_probes', 'asks', 'eligible_asks', 'invalid_probes',
                'invalid_eligible_probes', 'gate_decisions', 'gate_selected', 'manager_sessions',
                'editor_llm_calls', 'sessions_with_edit', 'manager_edits', 'manager_errors',
                'blocked_actor_edits', 'actor_real_edits', 'budget_final_turn', 'span_valid',
                'span_applied', 'span_errors')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def manifest(root):
    path = root / 'episodes.jsonl'
    items, identities, outputs = [], set(), set()
    for n, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        if not isinstance(r, dict) or any(k not in r for k in (*DESIGN, 'output')):
            raise ValueError(f'manifest row {n}: required field missing')
        rel = Path(r['output'])
        if not rel.parts or rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'manifest row {n}: output must be relative to the run')
        identity = tuple(r[k] for k in ('benchmark', 'budget', 'actor', 'tag', 'instance_id'))
        if identity in identities or rel in outputs:
            raise ValueError(f'manifest row {n}: duplicate episode identity or destination')
        if r['benchmark'] not in ('cb', 'bcp'):
            raise ValueError(f'manifest row {n}: unknown benchmark')
        if r['benchmark'] == 'bcp' and not str(r['instance_id']).isdigit():
            raise ValueError(f'manifest row {n}: BCP requires numeric IDs')
        identities.add(identity)
        outputs.add(rel)
        items.append(r)
    receipt = read_json(root / 'prepared.json')
    if receipt is not None:
        if receipt.get('episodes') != len(items) or receipt.get(
                'manifest_sha256') != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('episode manifest does not match the preparation receipt')
    if not items:
        raise ValueError('empty episode manifest')
    return items


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def exclusive_sum(values):
    """Keep unknown quantities unknown even when other terms are available."""
    return sum(values) if all(numeric(v) for v in values) else None


def grade(folder, plan, meta):
    if plan['benchmark'] == 'cb':
        record = read_json(folder / 'score.json') or {}
        reward = (record.get('official') or {}).get('reward')
        if not numeric(reward) or reward > 1:
            return None, 'missing_official_grade'
        return reward, 'official'
    record = read_json(folder / 'judge.json') or {}
    if record and str(record.get('query_id')) != str(plan['instance_id']):
        return None, 'judge_id_mismatch'
    kind = verdict_kind(record, meta.get('answer_found'))
    if kind is not None:
        return int(record['correct']), kind
    return None, ('judge_unparsed' if record else 'awaiting_judge')


def identity_errors(plan, meta):
    issues = []
    identity = {'condition': plan['condition'], 'actor_model': 'Qwen3.5-' + plan['actor'] + '-BF16'}
    if plan.get('manager'):
        identity['manager_model'] = 'Qwen3.5-' + plan['manager'] + '-BF16'
    elif meta.get('manager_model') is not None:
        issues.append('unexpected_manager_model')
    if plan['benchmark'] == 'cb':
        identity.update((k, plan[k]) for k in ('family', 'level', 'seed', 'budget'))
    else:
        identity['query_id'] = plan['instance_id']
        if (meta.get('agent_kwargs') or {}).get('context_budget_tokens') != plan['budget']:
            issues.append('budget')
        caps = {
            'snippet_tokens': 256,
            'document_tokens': 4096
        } if plan['budget'] == 16384 else {
            'snippet_tokens': 512,
            'document_tokens': 8192
        }
        for name, value in caps.items():
            for source, record in (('manifest', plan), ('episode', meta)):
                if (record.get('retrieval') or {}).get(name) != value:
                    issues.append(source + '_' + name)
    for k, wanted in identity.items():
        if str(meta.get(k)).removeprefix('openai/') != str(wanted):
            issues.append(k)
    return issues


def protocol_audit(plan, meta):
    """Cross-check explicit runtime settings. Old artifacts may omit provenance."""
    cb = plan['benchmark'] == 'cb'
    sampling = {
        'temperature': .7,
        'top_p': .95,
        'enable_thinking': True,
        'max_tokens': 8192 if cb else 4096
    }
    expected = {**sampling, 'reserve': 2048, 'budget': plan['budget']}
    if cb:
        expected['budget_ruler'] = 'o200k'
    aliases = {
        'context_budget_reserve_tokens': 'reserve',
        'context_budget_tokens': 'budget',
        'thinking': 'enable_thinking'
    }
    seen, wrong = set(), set()
    issues = []
    # All these records describe the task actor. The separate probe's short greedy reply
    # has its own configuration and must never be tested against actor sampling.
    sources = ('upstream_kwargs', 'sampling', 'condition_kwargs',
               'profile_overrides') if cb else ('agent_kwargs', )
    controls = [('episode',
                 {k: meta[k]
                  for k in ('reserve', 'budget', 'budget_ruler') if k in meta})]
    controls += [(name, meta[name]) for name in sources if name in meta]
    for source, values in controls:
        if not isinstance(values, dict):
            issues.append(source)
            continue
        for field, observed in values.items():
            key = aliases.get(field, field)
            if key not in expected:
                continue
            seen.add(key)
            wanted = expected[key]
            if observed != wanted or isinstance(observed, bool) != isinstance(wanted, bool):
                wrong.add(key)
                issues.append(f'{source}.{field}')
    verified = seen - wrong
    flags = {
        'sampling_verified': int(set(sampling) <= verified),
        'reserve_verified': int('reserve' in verified),
        'ruler_verified': int('budget_ruler' in verified) if cb else None
    }
    return flags, issues


def telemetry(out, plan, meta, row):
    logs = out / 'harbor' / 'trial' / 'agent'
    usage = meta.get('native_usage') or read_json(logs / 'usage.json') or {}
    wh = read_json(logs / 'whenhow.json')
    events = (wh or {}).get('events')
    summary = (wh or {}).get('summary') or meta.get('whenhow') or {}
    managed = plan['manager'] is not None
    probing = plan['condition'] in PROBE_MODES
    budget = plan['budget'] - (meta.get('reserve') or
                               (meta.get('agent_kwargs') or {}).get('context_budget_reserve_tokens')
                               or 2048)
    role_usages = {'actor': usage, 'manager': {}, 'probe': {}}
    if plan['condition'] in ('mgr_request', 'mgr_request_reminder'):
        row['actor_command_markers'] = summary.get('n_actor_command_markers')
    else:
        row['actor_command_markers'] = 0
    if not managed:
        row.update({
            k: 0
            for k in ('spontaneous_requests_serviced', 'manager_sessions', 'editor_llm_calls',
                      'manager_edits', 'sessions_with_edit', 'manager_errors')
        })
    if not probing:
        row.update({
            k: 0
            for k in ('probe_calls', 'eligible_probes', 'asks', 'eligible_asks', 'invalid_probes',
                      'invalid_eligible_probes')
        })
    if plan['condition'] not in ('mgr_fork_ask', 'mgr_fork_wait', 'mgr_learned'):
        row.update(gate_decisions=0, gate_selected=0)
    if events is not None:
        if not isinstance(events, list) or not all(isinstance(e, dict) for e in events):
            raise ValueError('invalid event list')
        sessions = [
            e for e in events
            if managed and (e.get('kind') in SESSION_KINDS or 'applied_edits' in e) and 'calls' in e
        ]
        requests = [e for e in sessions if e.get('kind') == 'actor_request']
        probes = [e for e in events if e.get('kind') == 'help_probe']
        gate = [e for e in events if e.get('kind') == 'help_value_decision']
        row.update(gate_decisions=len(gate),
                   gate_selected=sum(e.get('action') == 'ASK' for e in gate))
        row.update(spontaneous_requests_serviced=len(requests),
                   probe_calls=len(probes),
                   eligible_probes=sum(e.get('eligible_to_ask') is True for e in probes),
                   asks=sum(e.get('label') == 'ASK' for e in probes),
                   eligible_asks=sum(
                       e.get('label') == 'ASK' and e.get('eligible_to_ask') is True
                       and e.get('valid') is True for e in probes),
                   invalid_eligible_probes=sum(
                       e.get('eligible_to_ask') is True and e.get('valid') is not True
                       for e in probes),
                   invalid_probes=sum(e.get('valid') is not True for e in probes),
                   manager_sessions=len(sessions),
                   editor_llm_calls=sum(len(e['calls']) for e in sessions),
                   sessions_with_edit=sum(bool(e.get('applied_edits')) for e in sessions),
                   manager_edits=exclusive_sum([e.get('applied_edits') for e in sessions]),
                   manager_errors=sum(bool(e.get('error')) for e in sessions))
        opportunities = [
            e for e in events if e in requests or
            (e.get('kind') == 'help_probe' and e.get('label') == 'ASK' and e.get('eligible_to_ask'))
        ]
        for key, records in [('first_request_fill', opportunities),
                             ('first_session_fill', sessions)]:
            if records and numeric(records[0].get('tokens_before')) and budget > 0:
                row[key] = records[0]['tokens_before'] / budget
        calls = [call for event in sessions for call in event['calls']]
        for role, records in [('manager', calls), ('probe', probes)]:
            role_usages[role] = {
                k: exclusive_sum([r.get(k) for r in records])
                for k in TOKEN_FIELDS
            }
            # The inherited manager serializer writes zeros when the provider sends no usage.
            if any(not r.get('prompt_tokens')
                   for r in records) or (role == 'manager' and row['manager_errors']):
                role_usages[role] = {}
        if 'n_blocked_actor_edits' in summary:
            row['blocked_actor_edits'] = summary['n_blocked_actor_edits']
        spans = summary.get('span_operations', [])
        row.update(span_valid=sum(not op.get('error') for op in spans),
                   span_applied=sum(bool(op.get('applied')) for op in spans),
                   span_errors=sum(bool(op.get('error')) for op in spans))
    if events is not None:
        row['probe_seconds'] = exclusive_sum([e.get('seconds') for e in probes])
        row['manager_seconds'] = None if row['manager_errors'] else exclusive_sum(
            [c.get('seconds') for c in calls])
    for role, enabled in [('manager', managed), ('probe', probing)]:
        if not enabled:
            row[role + '_seconds'] = 0
    if 'n_ctx_syncs_real' in usage:
        row['actor_real_edits'] = usage['n_ctx_syncs_real'] if not managed else None
    wall = usage.get('budget_finalized')
    if type(wall) is bool:
        row['budget_final_turn'] = int(wall)
    if plan['benchmark'] == 'cb' and meta.get('terminated_by') == 'budget_wall':
        row['budget_final_turn'] = 1
    for role, stats in role_usages.items():
        unused = role == 'manager' and not managed or role == 'probe' and not probing
        for k in TOKEN_FIELDS:
            row[f'{role}_{k}'] = 0 if unused else stats.get(k)
        prompt, completion, cached = (row[f'{role}_{k}'] for k in TOKEN_FIELDS)
        if numeric(prompt) and numeric(completion) and numeric(cached) and cached <= prompt and (
                unused or prompt or role != 'actor'):
            size = plan['manager'] if role == 'manager' else plan['actor']
            row[f'{role}_nominal_pflops'] = 0.0 if unused else 2e-6 * float(
                size.removesuffix('B')) * (prompt - cached + completion)
    row['total_nominal_pflops'] = exclusive_sum(
        [row.get(f'{role}_nominal_pflops') for role in ROLES])


def inspect_episode(root, plan):
    row = {k: plan[k] for k in DESIGN}
    row.update(status='missing_episode',
               score=None,
               grade_status='unavailable',
               termination=None,
               runtime_error=None,
               audit=None,
               telemetry=None)
    out = root / plan['output']
    try:
        meta = read_json(out / 'episode.json')
        if not meta:
            return row
        row['termination'] = meta.get('terminated_by')
        row['runtime_error'] = int(bool(meta.get('error')))
        if meta.get('error'):
            err = meta['error']
            kind = err.get('exception_type') if isinstance(err, dict) else None
            row['runtime_failure_class'] = 'task_timeout' if kind in (
                'AgentTimeoutError', 'AgentTimeoutException') else 'runtime_or_infrastructure'
        protocol, protocol_errors = protocol_audit(plan, meta)
        row.update(protocol)
        row['retrieval_verified'] = None if plan['benchmark'] == 'cb' else int(
            bool(meta.get('retrieval')) and meta.get('retrieval') == plan.get('retrieval'))
        if row['termination'] in (None, 'initializing', 'prepared_only', 'interrupted'):
            row['status'] = 'unfinished'
            return row
        issues = identity_errors(plan, meta) + protocol_errors
        if issues:
            row.update(status='configuration_mismatch', audit=','.join(issues))
            return row
        row['score'], row['grade_status'] = grade(out, plan, meta)
        row['status'] = 'scored' if row['score'] is not None else row['grade_status']
        if row.get('runtime_failure_class') == 'runtime_or_infrastructure':
            # Retain the observed grade, but a failed worker is not a completed experiment.
            row['status'] = 'runtime_failure'
    except (ValueError, OSError, TypeError, KeyError, AttributeError):
        row['status'] = 'invalid_episode_or_grade'
        return row
    try:
        telemetry(out, plan, meta, row)
        row['telemetry'] = 'read'
    except (ValueError, OSError, TypeError, KeyError, AttributeError):
        row['telemetry'] = 'invalid'
    return row


def split_rows(rows):
    """All levels and individual CB levels. The historical high-pressure slice is explicit."""
    groups = defaultdict(list)
    for r in rows:
        base = (r['benchmark'], r['budget'], r['actor'], r['family'])
        groups[base + ('all_levels', )].append(r)
        if r['benchmark'] == 'cb':
            groups[base + (r['level'], )].append(r)
            if r['level'] not in ('K4-C4', 'R130'):
                groups[base + ('excluding_low_control', )].append(r)
    return groups


def groupsummary(rows):
    groups = defaultdict(list)
    for key, members in split_rows(rows).items():
        for r in members:
            groups[key + (r['manager'], r['condition'], r['tag'])].append(r)
    output = []
    metrics = (*COUNT_FIELDS, 'first_request_fill', 'first_session_fill', 'total_nominal_pflops',
               *(f'{role}_{k}' for role in ROLES for k in (*TOKEN_FIELDS, 'nominal_pflops')))
    for group, members in groups.items():
        row = dict(
            zip(('benchmark', 'budget', 'actor', 'family', 'level', 'manager', 'condition', 'tag'),
                group))
        graded = [r['score'] for r in members if r['score'] is not None]
        row.update(planned=len(members),
                   scored=len(graded),
                   complete=len(members) == len(graded),
                   score_mean_observed=statistics.mean(graded) if graded else None,
                   runtime_errors=sum(r['runtime_error'] == 1 for r in members),
                   verified_sampling=sum(r.get('sampling_verified') == 1 for r in members),
                   verified_reserve=sum(r.get('reserve_verified') == 1 for r in members),
                   verified_cb_ruler=sum(r.get('ruler_verified') == 1 for r in members),
                   verified_retrieval=sum(r.get('retrieval_verified') == 1 for r in members),
                   no_answers=sum(r['grade_status'] == 'no_answer' for r in members),
                   unparseable_replies=sum(r['grade_status'] == 'unparseable_reply' for r in members))
        for metric in metrics:
            vals = [r[metric] for r in members if numeric(r.get(metric))]
            row[metric + '_n'] = len(vals)
            row[metric + '_mean'] = statistics.mean(vals) if vals else None
        for key in ('actor_command_markers', 'spontaneous_requests_serviced', 'asks',
                    'manager_sessions', 'sessions_with_edit'):
            row[key + '_positive_episodes'] = sum((r.get(key) or 0) > 0 for r in members)
        eligible = sum((r.get('eligible_probes') or 0) - (r.get('invalid_eligible_probes') or 0)
                       for r in members)
        row['ask_fraction_of_valid_eligible_probes'] = (
            sum(r.get('eligible_asks') or 0 for r in members) / eligible if eligible else None)
        row['whole_cell_graded'] = len(graded) == len(members)
        row['complete'] = all(r['status'] == 'scored' for r in members)
        output.append(row)
    return output


@lru_cache(maxsize=4096)
def interval(values, nboot):
    if len(values) < 2:
        return None, None
    if len(set(values)) == 1:
        return values[0], values[0]
    rng = random.Random(588)
    boot = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(nboot))
    return boot[math.floor(.025 * (nboot - 1))], boot[math.ceil(.975 * (nboot - 1))]


def contrasts(tags, actor):
    pairs = set()

    def add(a, b):
        if a in tags and b in tags and a != b:
            pairs.add((a, b))

    for tag in tags:
        if '@' not in tag:
            for ref in ('none_same_harness', 'clm_self'):
                add(tag, ref)
        else:
            cond, mgr = tag.split('@', 1)
            for ref in ('none_same_harness', 'clm_self', 'mgr_request@' + mgr, 'mgr_fixed@' + mgr):
                add(tag, ref)
            if mgr == '27B':
                add(tag, cond + '@' + actor)
            if cond in ('mgr_choice', 'mgr_learned'):
                for ref in ('mgr_choice', 'mgr_sham', 'mgr_random', 'mgr_request_reminder',
                            'mgr_watch'):
                    add(tag, ref + '@' + mgr)
            if cond == 'mgr_fork_ask':
                add(tag, 'mgr_fork_wait@' + mgr)
            if cond == 'mgr_span_fixed':
                add(tag, 'clm_span_fixed')
    add('clm_span_fixed', 'clm_fixed')
    add('clm_self_reminder', 'clm_self_noskill')
    return sorted(pairs)


def comparisons(rows, nboot):
    output = []
    for group, members in split_rows(rows).items():
        by_tag = defaultdict(dict)
        for r in members:
            by_tag[r['tag']][str(r['instance_id'])] = r
        for a, b in contrasts(by_tag, group[2]):
            aa, bb = by_tag[a], by_tag[b]
            planned = sorted(aa.keys() | bb.keys())
            ds, cluster = [], defaultdict(list)
            for key in planned:
                if key not in aa or key not in bb or aa[key]['score'] is None or bb[key][
                        'score'] is None:
                    continue
                delta = aa[key]['score'] - bb[key]['score']
                ds.append(delta)
                cluster[aa[key]['seed'] if group[0] == 'cb' else key].append(delta)
            # For an incomplete CB block, do not label equal-weight seed means as a CI for the differently weighted point estimate.
            balanced = len({len(v) for v in cluster.values()}) <= 1
            means = tuple(sorted(statistics.mean(v) for v in cluster.values()))
            lo, hi = interval(means, nboot) if balanced else (None, None)
            win = sum(d > 1e-12 for d in ds)
            loss = sum(d < -1e-12 for d in ds)
            row = dict(zip(('benchmark', 'budget', 'actor', 'family', 'level'), group))
            row.update(condition=a,
                       reference=b,
                       reference_manager=b.split('@')[1] if '@' in b else None,
                       manager=a.split('@')[1] if '@' in a else None,
                       planned_pairs=len(planned),
                       observed_pairs=len(ds),
                       complete=len(ds) == len(planned)
                       and all(r['status'] == 'scored' for r in (*aa.values(), *bb.values())),
                       wins=win,
                       losses=loss,
                       ties=len(ds) - win - loss,
                       delta=statistics.mean(ds) if ds else None,
                       ci95_low=lo,
                       ci95_high=hi,
                       independent_units=len(cluster))
            output.append(row)
    return output


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    with temp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def asking_results(conditions):
    """Give each actor–manager pairing its own row in each task family and budget."""
    labels = {'mgr_request': 'Request', 'mgr_choice': 'Choice', 'mgr_sham': 'Sham',
              'mgr_random': 'Random'}
    grouped = defaultdict(dict)
    for row in conditions:
        if row['level'] == 'all_levels' and row['condition'] in labels:
            key = tuple(row[k] for k in ('benchmark', 'family', 'budget', 'actor', 'manager'))
            grouped[key][row['condition']] = row
    if not grouped:
        return ''
    arms = [arm for arm in labels if any(arm in cells for cells in grouped.values())]
    detail = ['Each value is the observed mean task score with scored/planned trajectories in parentheses.']
    controls = [labels[arm].lower() for arm in arms if arm != 'mgr_choice']
    if 'mgr_choice' in arms and controls:
        detail.append('Compare choice with ' + ', '.join(controls) + ' at each editor size.')
    managers = defaultdict(set)
    for benchmark, family, budget, actor, manager in grouped:
        managers[(benchmark, family, budget, actor)].add(manager)
    if any({key[3], '27B'} <= sizes and key[3] != '27B' for key, sizes in managers.items()):
        detail.append('The paired manager-size difference in paired.tsv is the 27B score minus '
                      'the same-size manager score on common cases for the same actor and policy.')
    lines = [
        '## Asking results', '', ' '.join(detail), '',
        '| Task | Budget | Actor | Manager | ' + ' | '.join(labels[arm] for arm in arms) + ' |',
        '|---|' + '---:|' * (3 + len(arms)),
    ]
    for (benchmark, family, budget, actor, manager), cells in sorted(grouped.items()):
        role = 'same size' if manager == actor else 'fixed'
        values = []
        for name in arms:
            if name not in cells:
                values.append('—')
                continue
            cell = cells[name]
            score = cell['score_mean_observed']
            formatted = '—' if score is None else f'{score:.3f}'
            values.append(f"{formatted} ({cell['scored']}/{cell['planned']})")
        lines.append(f"| {family} | {budget} | {actor} | {manager} ({role}) | " +
                     ' | '.join(values) + ' |')
    return '\n'.join(lines) + '\n\n'


def write_report(report, rows, manifest_digest, nboot, study):
    report.mkdir(exist_ok=True, parents=True)
    write_table(report / 'episodes.tsv', rows)
    conditions = groupsummary(rows)
    write_table(report / 'conditions.tsv', conditions)
    write_table(report / 'paired.tsv', comparisons(rows, nboot))
    states = Counter(r['status'] for r in rows)
    summary = dict(planned=len(rows),
                   scored=sum(r['score'] is not None for r in rows),
                   complete=states['scored'] == len(rows),
                   by_status=dict(states),
                   by_termination=dict(Counter(str(r['termination']) for r in rows)),
                   telemetry_errors=sum(r['telemetry'] == 'invalid' for r in rows),
                   manifest_sha256=manifest_digest,
                   bootstrap_repeats=nboot)
    summary['study'] = study
    summary['by_benchmark'] = {}
    for benchmark in sorted({r['benchmark'] for r in rows}):
        subset = [r for r in rows if r['benchmark'] == benchmark]
        summary['by_benchmark'][benchmark] = {
            'scored': sum(r['score'] is not None for r in subset), 'planned': len(subset)
        }
    (report / 'status.json').write_text(json.dumps(summary, indent=2) + '\n')
    heading = f"# Experiment results\n\nScored {summary['scored']:,}/{summary['planned']:,} planned trajectories. "
    coverage = ', '.join(
        f"{'ContextBench' if k == 'cb' else 'BrowseComp-Plus'} {v['scored']:,}/{v['planned']:,}"
        for k, v in sorted(summary['by_benchmark'].items(), reverse=True)
    )
    (report / 'README.md').write_text(heading + coverage + '.\n\n' + asking_results(conditions) +
        '''## Reading the tables

`status.json` reconciles every frozen trajectory with terminal output and grade. `episodes.tsv` contains IDs and numeric telemetry. `conditions.tsv` retains planned and observed denominators for every cell and metric. `paired.tsv` compares the two named conditions within actor, budget, task and identical instance. Positive deltas favor the first condition. Scores and differences are on a 0–1 scale. Read incomplete cells and pairs as provisional. Infrastructure errors with a grade retain that grade in the observed-score denominator and keep the cell provisional until a successful rerun. Task timeouts with a valid grade count as terminal. Explicit drift in actor sampling (temperature 0.7, top-p 0.95, thinking enabled, reply cap 8192 for CB or 4096 for BCP), the 2048-token reserve, or the CB o200k budget ruler excludes the episode from scores and pairs as configuration_mismatch. The audit column identifies the conflicting field. Conditions publish verified sampling, reserve, CB ruler and BCP retrieval counts. An older file with missing sampling, reserve or ruler provenance may contribute its grade, and its respective verification flag is zero. As in PR #19, a valid judge response whose text lacks a matching verdict counts as incorrect, including an empty response. The unparseable_replies column counts those episodes. Missing episodes and invalid API responses require follow-up.

CB uses the official stream reward. BCP uses the team's local 27B grader with the benchmark grading template. A terminal no-answer scores zero. Rows for `excluding_low_control` discard K4-C4 or R130 as in the earlier high-pressure analyses. Percentile 95% intervals resample whole seeds within a CB family or whole BCP question IDs, with paired conditions moving together. Fewer than two units or unbalanced CB blocks have no interval. Intervals with few seeds or no observed differences can seriously understate uncertainty. Treat the comparisons as exploratory and avoid selecting a method on the evaluation set.

`spontaneous_requests_serviced` counts marker-triggered editor sessions. The actor_command_markers field also counts recognized commands on the last actor step, even if that command never reached an editor. `asks` counts prompted ASK labels, `manager_sessions` includes sessions ending without edits, and `editor_llm_calls` counts individual editor completions within sessions. Fill is relative to the usable budget after reserve. `budget_final_turn` records native budget finalization or a CB budget-wall termination. No timing inference is made from a missing usage log. Use the episode metadata to check each condition’s native edit and recovery settings.

Costs use provider prompt, completion and cached prompt tokens separately for task actor, decision probes on the actor, and editor. The proxy is 2 × nominal parameter count × (prompt − cached + completion) / 10^15, omitting attention, latency, failed requests without usage, serving overhead, judging and retrieval. Compare total cost using its coverage column. An unavailable contribution leaves the total blank. Raw cached counts depend on backend reporting. Actor native usage is aggregated over the task loop; probe and peer calls are billed outside this loop. A 16,384-token BCP budget uses 256-token snippets and 4096-token documents. The 28,672 and 65,536 settings use 512 and 8192 respectively. Cross-window changes therefore combine budget and retrieval length at 16K; within-window treatment comparisons share retrieval caps.
''',
                                      encoding='utf-8')
    return summary


def run(root, nboot=2000):
    plans = manifest(root)
    rows = [inspect_episode(root, r) for r in plans]
    digest = hashlib.sha256((root / 'episodes.jsonl').read_bytes()).hexdigest()
    study = (read_json(root / 'settings.json') or {}).get('study')
    return write_report(root / 'report', rows, digest, nboot, study)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args(argv)
    if args.bootstrap < 100:
        parser.error('--bootstrap must be at least 100')
    result = run(args.root, args.bootstrap)
    print(json.dumps(result, sort_keys=True))
    return 0 if result['complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
