"""Frozen-manifest reconciliation, privacy, field definitions and paired inference."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

from analysis import help_report as report


class HelpReportTest(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.plans = []

    def plan(self, benchmark, condition, i, level='R130', actor='2B', manager='27B'):
        manager = manager if condition.startswith('mgr_') else None
        tag = f'{condition}@{manager}' if manager else condition
        episode_id = str(i) if benchmark == 'bcp' else f'kv_store-{level}-s{i}'
        dims = dict(benchmark=benchmark,
                    actor=actor,
                    manager=manager,
                    tag=tag,
                    condition=condition,
                    instance_id=episode_id,
                    budget=16384 if benchmark == 'bcp' else 32768,
                    family='bcp' if benchmark == 'bcp' else 'kv_store',
                    level='all' if benchmark == 'bcp' else level,
                    seed=None if benchmark == 'bcp' else i,
                    output=f'{benchmark}/{actor}/{tag}/{episode_id}')
        if benchmark == 'bcp':
            dims['retrieval'] = {'snippet_tokens': 256, 'document_tokens': 4096}
        self.plans.append(dims)
        return dims

    def write(self, plan, name, obj):
        p = self.root / plan['output'] / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj))

    def finish(self, plan, grade):
        meta = dict(terminated_by='finished',
                    actor_model=f"Qwen3.5-{plan['actor']}-BF16",
                    condition=plan['condition'],
                    manager_model=f"openai/Qwen3.5-{plan['manager']}-BF16" if plan['manager'] else None)
        if plan['benchmark'] == 'bcp':
            meta.update(query_id=plan['instance_id'],
                        agent_kwargs={'context_budget_tokens': plan['budget']},
                        retrieval=plan['retrieval'],
                        answer_found=True)
            self.write(
                plan, 'judge.json', {
                    'query_id': plan['instance_id'],
                    'judged': True,
                    'correct': bool(grade),
                    'judge_reply': 'DO NOT EXPOSE\ncorrect: ' + ('yes' if grade else 'no')
                })
        else:
            meta.update({k: plan[k] for k in ('budget', 'seed', 'level', 'family')})
            self.write(plan, 'score.json', {
                'official': {
                    'reward': grade
                },
                'lenient': {
                    'reward': 0.1
                }
            })
        self.write(plan, 'episode.json', meta)
        self.write(
            plan, 'harbor/trial/agent/usage.json',
            dict(prompt_tokens=150,
                 completion_tokens=10,
                 cached_tokens=50,
                 budget_finalized=False,
                 n_ctx_syncs_real=0))
        return meta

    def analyze(self):
        (self.root / 'episodes.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in self.plans))
        return report.run(self.root, 100)

    def result(self, filename):
        return list(
            csv.DictReader(io.StringIO((self.root / 'report' / filename).read_text()),
                           delimiter='\t'))

    def test_distinguishes_calls_edits_and_probe_compute(self):
        p = self.plan('bcp', 'mgr_choice', 4)
        self.finish(p, True)
        probe = dict(kind='help_probe',
                     eligible_to_ask=True,
                     valid=True,
                     label='ASK',
                     tokens_before=8000,
                     prompt_tokens=30,
                     completion_tokens=2,
                     cached_tokens=10)
        call = dict(prompt_tokens=81, completion_tokens=20, cached_tokens=1)
        edit = dict(kind='policy_request', tokens_before=8000, applied_edits=2, calls=[call, call])
        self.write(
            p, 'harbor/trial/agent/whenhow.json', {
                'events': [probe, edit],
                'summary': {
                    'span_operations': [{
                        'action': 'KEEP',
                        'applied': True
                    }]
                }
            })
        result = self.analyze()
        self.assertTrue(result['complete'])
        ep = self.result('episodes.tsv')[0]
        self.assertEqual([
            int(ep[k]) for k in ('spontaneous_requests_serviced', 'probe_calls', 'asks',
                                 'manager_sessions', 'editor_llm_calls', 'manager_edits')
        ], [0, 1, 1, 1, 2, 2])
        self.assertEqual(ep['span_applied'], '1')
        self.assertAlmostEqual(float(ep['total_nominal_pflops']),
                               2e-6 * (2 * (110 + 22) + 27 * 200))
        self.assertNotIn('DO NOT EXPOSE',
                         ''.join(f.read_text() for f in (self.root / 'report').iterdir()))

    def test_incomplete_manifest_entries_have_no_zero_imputation(self):
        done = self.plan('cb', 'clm_fixed', 42)
        self.finish(done, .75)
        self.plan('cb', 'clm_self', 42)
        other = self.plan('bcp', 'mgr_request', 114)
        meta = self.finish(other, False)
        self.write(other, 'judge.json', {
            'query_id': '114',
            'correct': False,
            'judged': False,
            'judge_reply': 'not parsed'
        })
        missing = self.plan('bcp', 'clm_self', 115)
        self.finish(missing, False)
        meta.update(condition='clm_self', query_id='115', answer_found=False, manager_model=None)
        self.write(missing, 'episode.json', meta)
        self.write(missing, 'judge.json', {
            'query_id': '115',
            'correct': False,
            'judged': False,
            'reason': 'no answer file'
        })
        pending = self.plan('bcp', 'mgr_request', 116)
        self.finish(pending, False)
        self.write(pending, 'judge.json', dict(query_id='116', correct=None, judged=False,
                                               reason='invalid judge response'))
        result = self.analyze()
        self.assertFalse(result['complete'])
        request = next(r for r in self.result('conditions.tsv') if r['condition'] == 'mgr_request')
        self.assertEqual((request['planned'], request['scored'], request['unparseable_replies'],
                          request['score_mean_observed']), ('2', '1', '1', '0'))
        self.assertEqual(result['by_status'], {
            'scored': 3,
            'missing_episode': 1,
            'judge_unparsed': 1
        })
        self.assertEqual(self.result('paired.tsv')[0]['observed_pairs'], '0')

    def test_checks_archive_metadata_and_rejects_duplicate_manifest_destinations(self):
        p = self.plan('bcp', 'clm_self', 7)
        meta = self.finish(p, True)
        meta['retrieval']['document_tokens'] = 8192
        self.write(p, 'episode.json', meta)
        self.assertEqual(self.analyze()['by_status'], {'configuration_mismatch': 1})
        self.plans.append(p.copy())
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.analyze()

    def test_seed_clustered_pairs_and_ties(self):
        for seed, delta in [(42, .5), (43, 0)]:
            for level in ('R130', 'R200'):
                self.finish(self.plan('cb', 'clm_self', seed, level), .25)
                self.finish(self.plan('cb', 'clm_span_fixed', seed, level), .25 + delta)
        self.assertTrue(self.analyze()['complete'])
        pair = next(r for r in self.result('paired.tsv') if r['level'] == 'all_levels')
        self.assertEqual(
            [pair[k] for k in ('observed_pairs', 'independent_units', 'ties', 'delta')],
            ['4', '2', '2', '0.25'])
        self.assertEqual((pair['ci95_low'], pair['ci95_high']), ('0.0', '0.5'))

    def test_unserviced_marker_is_separate_from_a_manager_session(self):
        p = self.plan('cb', 'mgr_request', 42)
        self.finish(p, 0)
        self.write(p, 'harbor/trial/agent/whenhow.json', {
            'summary': {
                'n_actor_command_markers': 1
            },
            'events': []
        })
        self.analyze()
        ep = self.result('episodes.tsv')[0]
        self.assertEqual((ep['actor_command_markers'], ep['spontaneous_requests_serviced']),
                         ('1', '0'))

    def test_worker_failure_with_a_grade_keeps_score_and_incomplete_status(self):
        p = self.plan('cb', 'clm_self', 44)
        meta = self.finish(p, .25)
        meta['error'] = {'exception_type': 'ConnectionError'}
        self.write(p, 'episode.json', meta)
        value = self.analyze()
        self.assertEqual((value['scored'], value['complete'], value['by_status']),
                         (1, False, {
                             'runtime_failure': 1
                         }))

    def test_rejects_truncated_manifest(self):
        self.plan('cb', 'clm_self', 42)
        (self.root / 'prepared.json').write_text(
            json.dumps({
                'episodes': 2,
                'manifest_sha256': 'abc'
            }))
        with self.assertRaisesRegex(ValueError, 'preparation receipt'):
            self.analyze()

    def test_asking_contrasts_match_cases_and_respect_both_manager_sizes(self):
        # The asymmetric missing outputs distinguish true paired estimates from differences of means.
        arms = ('mgr_request', 'mgr_choice', 'mgr_sham', 'mgr_random')
        for actor in ('2B', '4B'):
            for manager in (actor, '27B'):
                for arm in arms:
                    for q in (101, 103, 107):
                        p = self.plan('bcp', arm, q, actor=actor, manager=manager)
                        if arm == 'mgr_choice' and q == (101 if manager == actor else 107):
                            continue
                        success = (manager == '27B' and q == 103) if arm == 'mgr_choice' else q == 101
                        self.finish(p, success)
        result = self.analyze()
        self.assertEqual(result['by_benchmark']['bcp'], {'scored':44, 'planned':48})
        self.assertFalse(result['complete'])
        pairs = {(r['actor'], r['condition'], r['reference']):r for r in self.result('paired.tsv')}
        for actor in ('2B','4B'):
            for manager in (actor,'27B'):
                for control in ('mgr_request','mgr_sham','mgr_random'):
                    pair = pairs[(actor, 'mgr_choice@' + manager, control + '@' + manager)]
                    self.assertEqual((pair['manager'], pair['reference_manager']), (manager, manager))
                    self.assertEqual((pair['observed_pairs'],pair['planned_pairs']), ('2','3'))
                    self.assertEqual(float(pair['delta']), 0.)
            for arm in arms:
                pair = pairs[(actor, arm+'@27B', arm+'@'+actor)]
                self.assertEqual((pair['manager'],pair['reference_manager']),('27B',actor))
                self.assertEqual(pair['observed_pairs'], '1' if arm == 'mgr_choice' else '3')
                self.assertEqual(float(pair['delta']), 1. if arm == 'mgr_choice' else 0.)
        md = (self.root/'report/README.md').read_text()
        self.assertIn('44/48', md)
        self.assertIn('4B (same size)', md)
        self.assertIn('27B (fixed)', md)

    def test_choice_only_report_shows_the_planned_arm_and_within_actor_editor_pairs(self):
        for actor in ('2B', '4B'):
            for manager in (actor, '27B'):
                for seed in (42, 43):
                    self.finish(self.plan('cb', 'mgr_choice', seed, actor=actor, manager=manager),
                                float(manager == '27B'))
        self.assertTrue(self.analyze()['complete'])
        doc = (self.root / 'report/README.md').read_text()
        heading = next(line for line in doc.splitlines() if line.startswith('| Task |'))
        self.assertEqual(heading, '| Task | Budget | Actor | Manager | Choice |')
        self.assertIn('27B score minus the same-size manager score', doc)
        self.assertNotIn('Compare choice with', doc)
        pairs = [r for r in self.result('paired.tsv') if r['level'] == 'all_levels']
        self.assertEqual({(r['actor'], r['condition'], r['reference']) for r in pairs},
                         {(a, 'mgr_choice@27B', 'mgr_choice@' + a) for a in ('2B', '4B')})
        for pair in pairs:
            self.assertEqual((pair['planned_pairs'], pair['observed_pairs'], float(pair['delta'])),
                             ('2', '2', 1.0))

    def test_explicit_protocol_drift_is_excluded_from_scores_and_pairs(self):
        for bench, field, bad in [('cb', 'temperature', 0.0), ('bcp', 'top_p', .9),
                                  ('bcp', 'enable_thinking', False), ('cb', 'max_tokens', 4096),
                                  ('cb', 'budget_ruler', 'adaptive'), ('cb', 'reserve', 0),
                                  ('bcp', 'context_budget_reserve_tokens', 4096)]:
            with self.subTest(benchmark=bench, field=field):
                p = self.plan(bench, 'clm_self', len(self.plans) + 50)
                meta = self.finish(p, True if bench == 'bcp' else 1.)
                native = 'upstream_kwargs' if bench == 'cb' else 'agent_kwargs'
                meta.setdefault(native, {}).update(temperature=.7,
                                                   top_p=.95,
                                                   enable_thinking=True,
                                                   max_tokens=8192 if bench == 'cb' else 4096,
                                                   context_budget_reserve_tokens=2048)
                meta['budget_ruler'] = 'o200k' if bench == 'cb' else None
                (meta if field in ('budget_ruler', 'reserve') else meta[native])[field] = bad
                self.write(p, 'episode.json', meta)
                audit = report.inspect_episode(self.root, p)
                self.assertEqual(audit['status'], 'configuration_mismatch')
                self.assertIn(field, audit['audit'])
                self.assertIsNone(audit['score'])
        total = self.analyze()
        self.assertEqual(total['scored'], 0)
        self.assertFalse(total['complete'])

    def test_conflicting_legacy_alias_excluded_and_absent_field_coverage_explicit(self):
        p = self.plan('cb', 'clm_self', 42)
        meta = self.finish(p, 1.)
        legacy = report.inspect_episode(self.root, p)
        self.assertEqual((legacy['status'], legacy['sampling_verified'], legacy['ruler_verified']),
                         ('scored', 0, 0))
        meta.update(reserve=2048,
                    budget_ruler='o200k',
                    sampling={
                        'enable_thinking': True,
                        'thinking': False
                    },
                    upstream_kwargs={
                        'temperature': .7,
                        'top_p': .95,
                        'enable_thinking': True,
                        'max_tokens': 8192
                    })
        self.write(p, 'episode.json', meta)
        mismatch = report.inspect_episode(self.root, p)
        self.assertEqual(mismatch['status'], 'configuration_mismatch')
        self.assertIn('sampling.thinking', mismatch['audit'])
        meta['sampling']['thinking'] = True
        self.write(p, 'episode.json', meta)
        matched = report.inspect_episode(self.root, p)
        self.assertEqual((matched['status'], matched['sampling_verified'],
                          matched['reserve_verified'], matched['ruler_verified']),
                         ('scored', 1, 1, 1))

    def test_absent_probe_usage_cannot_make_cost_zero(self):
        p = self.plan('cb', 'mgr_choice', 42)
        self.finish(p, 1)
        self.analyze()
        ep = self.result('episodes.tsv')[0]
        self.assertEqual(ep['total_nominal_pflops'], '')


if __name__ == '__main__':
    unittest.main()
