from dataclasses import replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import threading
import time

import pytest

from ocr_processor.app import create_app
from ocr_processor.errors import ServiceError
from ocr_processor.jobs import JobStore
from test_transactions import CONTEXT, SCHEMA, transaction_ranker
from test_systemone import ranker


PAYLOAD = b'Date,Description,Amount\n2026-11-15,Market,12.34\n'


def wait_ready(store, identity):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = store.snapshot(identity)
        if result['ready']:
            return result
        threading.Event().wait(.01)
    pytest.fail('Job did not finish')


def manifest(payload=PAYLOAD):
    return [dict(job_id=hashlib.sha256(payload).hexdigest(), filename='rows.csv')]


def test_jobs_are_deduplicated_until_all_consumers_ack(settings):
    gate = threading.Event()
    calls = []
    def runner(directory, cancelled):
        calls.append(directory)
        assert gate.wait(5)
        return dict(status=200, body=dict(pages=[], warnings=[], data=dict(transactions=[])))
    store = JobStore(settings, runner)
    first = store.submit([PAYLOAD], manifest(), CONTEXT, SCHEMA)
    second = store.submit([PAYLOAD], manifest(), CONTEXT, SCHEMA)
    assert first['jobs'][0]['run_id'] == second['jobs'][0]['run_id']
    assert store.result(first['submission_id'])[1] == 202
    gate.set()
    wait_ready(store, first['submission_id'])
    assert len(calls) == 1
    assert store.result(first['submission_id'])[1] == 200
    run_id = first['jobs'][0]['run_id']
    directory = store.runs[run_id]['directory']
    store.acknowledge(first['submission_id'])
    assert directory.exists()
    assert store.result(second['submission_id'])[1] == 200
    store.acknowledge(second['submission_id'])
    assert not directory.exists()
    assert store.acknowledge(second['submission_id']) == {'acknowledged': True}
    with pytest.raises(ServiceError):
        store.snapshot(first['submission_id'])


def test_context_changes_start_new_run_and_hash_mismatch_is_rejected(settings):
    def runner(*args):
        return dict(status=200, body={})
    store = JobStore(settings, runner)
    first = store.submit([PAYLOAD], manifest(), CONTEXT, SCHEMA)
    second = store.submit([PAYLOAD], manifest(), {**CONTEXT, 'default_currency': 'CAD'}, SCHEMA)
    assert first['jobs'][0]['job_id'] == second['jobs'][0]['job_id']
    assert first['jobs'][0]['run_id'] != second['jobs'][0]['run_id']
    with pytest.raises(ServiceError, match='job_id'):
        store.submit([b'changed'], manifest(), CONTEXT, SCHEMA)
    wait_ready(store, second['submission_id'])


def test_cleanup_cancels_old_runs_and_removes_unacknowledged_results(settings):
    finished = threading.Event()
    def runner(directory, cancelled):
        while not cancelled.wait(.01):
            pass
        finished.set()
        return dict(status=504, body=dict(error=dict(message='Expired')))
    store = JobStore(settings, runner)
    result = store.submit([PAYLOAD], manifest(), CONTEXT, SCHEMA)
    store.cleanup(time.time() + 86401)
    assert finished.wait(2) or not store.runs
    with pytest.raises(ServiceError):
        store.snapshot(result['submission_id'])


@pytest.mark.parametrize('account_id', [None, 'checking'])
@pytest.mark.parametrize('filename', ['rows.csv', 'rows-sanitized.csv'])
def test_http_background_job_real_worker_and_ack(transaction_ranker, account_id, filename):
    settings, state = transaction_ranker
    app = create_app(settings)
    client = app.test_client()
    headers = {'Authorization': 'Bearer ' + settings.api_key}
    response = client.post('/v1/transaction-jobs', headers=headers, data=dict(
        documents=(BytesIO(PAYLOAD), filename), manifest=json.dumps([{**manifest()[0], 'filename': filename}]),
        context=json.dumps({**CONTEXT, **({'account_id': account_id} if account_id else {})}), output_format=json.dumps(SCHEMA)))
    assert response.status_code == 202, response.json
    identity = response.json['submission_id']
    store = app.extensions['transaction_jobs']
    wait_ready(store, identity)
    result = client.get('/v1/transaction-jobs/' + identity + '/result', headers=headers)
    assert result.status_code == 200
    assert result.json['files'][0]['error'] is None, result.json
    row, = result.json['files'][0]['result']['data']['transactions']
    assert row['amount'] == '12.34'
    assert row['account_id'] == 'checking'
    account_requests = [request for request in state['requests'] if 'account_id' in request['questions']]
    assert len(account_requests) == (0 if account_id else 1)
    if account_requests:
        assert account_requests[0]['state']['context']['filename'] == filename
    questions = {next(iter(call['questions'])) for call in state['requests']}
    assert ('candidate_0001.date' not in questions) == ('sanitized' in filename)
    assert ('candidate_0001.amount' not in questions) == ('sanitized' in filename)
    assert client.get('/v1/transaction-jobs/' + identity).status_code == 401
    assert client.post('/v1/transaction-jobs/' + identity + '/ack', headers=headers).status_code == 200
    assert client.post('/v1/transaction-jobs/' + identity + '/ack', headers=headers).status_code == 200
    assert client.get('/v1/transaction-jobs/' + identity, headers=headers).status_code == 404


def test_service_restart_does_not_reuse_jobs(settings):
    first = JobStore(settings, lambda *args: dict(status=200, body={}))
    result = first.submit([PAYLOAD], manifest(), CONTEXT, SCHEMA)
    wait_ready(first, result['submission_id'])
    second = JobStore(settings, lambda *args: None)
    assert first.instance != second.instance
    with pytest.raises(ServiceError):
        second.snapshot(result['submission_id'])


def test_retry_reuses_successful_files_and_reprocesses_only_failures(settings):
    other = PAYLOAD + b'2026-11-16,Other,25.00\n'
    gate = threading.Event()
    calls = []
    def runner(directory, cancelled):
        payload = (directory / 'document-0').read_bytes()
        calls.append(payload)
        if payload == other and calls.count(other) == 1:
            return dict(status=502, body={'error': {'message': 'Provider rejected request'}})
        if payload == other:
            assert gate.wait(5)
        return dict(status=200, body={'data': {'transactions': []}})
    store = JobStore(settings, runner)
    initial = store.submit([PAYLOAD, other], manifest() + manifest(other), CONTEXT, SCHEMA)
    identity = initial['submission_id']
    before = wait_ready(store, identity)
    assert before['jobs'][1]['state'] == 'failed'
    retry = store.retry(identity)
    assert retry['jobs'][0]['run_id'] == before['jobs'][0]['run_id']
    assert retry['jobs'][1]['run_id'] != before['jobs'][1]['run_id']
    assert [job['run_id'] for job in store.retry(identity)['jobs']] == [job['run_id'] for job in retry['jobs']]
    gate.set()
    after = wait_ready(store, identity)
    assert all(job['state'] == 'succeeded' for job in after['jobs'])
    assert calls.count(PAYLOAD) == 1 and calls.count(other) == 2
    store.acknowledge(identity)
    assert not store.runs
    with pytest.raises(ServiceError) as exc:
        store.retry(identity)
    assert exc.value.status == 404


def test_account_rejection_details_survive_background_job(ranker):
    settings, state = ranker
    state.update(status=422, response={'detail': 'state exceeds token limit ranker-secret'})
    app = create_app(settings)
    client = app.test_client()
    headers = {'Authorization': 'Bearer ' + settings.api_key}
    response = client.post('/v1/transaction-jobs', headers=headers, data=dict(
        documents=(BytesIO(PAYLOAD), 'rows.csv'), manifest=json.dumps(manifest()),
        context=json.dumps(CONTEXT), output_format=json.dumps(SCHEMA)))
    assert response.status_code == 202, response.json
    identity = response.json['submission_id']
    wait_ready(app.extensions['transaction_jobs'], identity)
    for path in ('', '/result'):
        result = client.get('/v1/transaction-jobs/' + identity + path, headers=headers)
        error = result.json['jobs'][0]['error']
        assert error['message'] == 'SystemOne service rejected the request.'
        assert error['details']['provider_response'] == {'detail': 'state exceeds token limit [REDACTED]'}
        assert error['details']['provider_http_status'] == 422
        assert error['details']['decision'] == 'document_account'
        assert error['details']['document'] == 1
        if path:
            assert result.json['files'][0]['error'] == error
    retry_url = '/v1/transaction-jobs/' + identity + '/retry'
    assert client.post(retry_url).status_code == 401
    response = client.post(retry_url, headers=headers)
    assert response.status_code == 202
    assert response.json['jobs'][0]['run_id'] != result.json['jobs'][0]['run_id']


@pytest.mark.parametrize('fail_calls', [{1}, {2, 3}, {4}])
@pytest.mark.parametrize('reupload', [False, True])
def test_retry_preserves_successful_kev_calls(transaction_ranker, fail_calls, reupload):
    settings, state = transaction_ranker
    settings = replace(settings, transaction_batch_size=1)
    state['fail_calls'] = fail_calls
    payload = PAYLOAD + b'2026-11-16,Payment,25.00\n'
    app = create_app(settings)
    client = app.test_client()
    headers = {'Authorization': 'Bearer ' + settings.api_key}
    store = app.extensions['transaction_jobs']

    def submit():
        response = client.post('/v1/transaction-jobs', headers=headers, data=dict(
            documents=(BytesIO(payload), 'rows.csv'), manifest=json.dumps(manifest(payload)),
            context=json.dumps(CONTEXT), output_format=json.dumps(SCHEMA)))
        assert response.status_code == 202, response.json
        return response.json['submission_id']

    identity = submit()
    identities = [identity]
    for _ in range(len(fail_calls)):
        before = wait_ready(store, identity)
        assert before['jobs'][0]['state'] == 'failed'
        if reupload:
            identity = submit()
            identities.append(identity)
        else:
            response = client.post('/v1/transaction-jobs/' + identity + '/retry', headers=headers)
            assert response.status_code == 202, response.json
            assert response.json['jobs'][0]['run_id'] != before['jobs'][0]['run_id']

    after = wait_ready(store, identity)
    assert after['jobs'][0]['state'] == 'succeeded', after
    result = store.result(identity)[0]['files'][0]['result']
    rows = result['data']['transactions']
    assert [row['amount'] for row in rows] == ['12.34', '25.00']
    assert [row['source_account_id'] for row in rows] == ['checking', None]
    assert [row['destination_account_id'] for row in rows] == [None, 'checking']
    assert len(state['requests']) == 15 + len(fail_calls)
    successful = [request for number, request in enumerate(state['requests'], 1) if number not in fail_calls]
    assert [list(request['questions'])[0] for request in successful] == [
        'account_id', *[f'candidate_{index:04d}.{name}' for index in (1, 2)
                        for name in ('record_type', 'direction', 'counterparty_account_id', 'date', 'amount', 'category_id', 'refund')]]
    directories = [run['directory'] for run in store.runs.values()]
    for submission_id in identities:
        store.acknowledge(submission_id)
    assert not store.runs
    assert all(not directory.exists() for directory in directories)


def test_filename_and_selected_account_changes_start_new_runs(settings):
    store = JobStore(settings, lambda *args: dict(status=200, body={}))
    first = store.submit([PAYLOAD], manifest(), CONTEXT, SCHEMA)
    renamed = store.submit([PAYLOAD], [{**manifest()[0], 'filename': 'checking.csv'}], CONTEXT, SCHEMA)
    selected = store.submit([PAYLOAD], manifest(), {**CONTEXT, 'account_id': 'checking'}, SCHEMA)
    assert len({value['jobs'][0]['run_id'] for value in (first, renamed, selected)}) == 3
    for value in (first, renamed, selected):
        wait_ready(store, value['submission_id'])
