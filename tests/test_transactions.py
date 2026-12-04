from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import threading
import time

from PIL import Image
import pytest

from ocr_processor.app import create_app
from ocr_processor.csv_documents import csv_rows
from ocr_processor.schema import validate_schema
from ocr_processor.transactions import amounts, dates, extract_transactions, sanitized_csv_values, validate_context
from ocr_processor.errors import ServiceError
from ocr_processor.worker import process


CONTEXT = {'accounts': [{'id': 'checking', 'name': 'Checking', 'description': 'Daily purchases',
                         'type': 'Checking', 'account_number': '1234', 'currency': 'USD'}],
           'categories': [{'id': 'food', 'name': 'Food', 'description': 'Groceries'}],
           'rules': [{'name': 'Markets', 'conditions': [{'field': 'description', 'operator': 'contains', 'value': 'Market'}],
                      'actions': {'category_id': 'food'}}],
           'currencies': [{'code': 'USD', 'precision': 2}]}
FIELDS = ['date', 'description', 'amount', 'currency', 'account_id', 'account_number',
          'source_account_id', 'destination_account_id', 'category_id', 'direction', 'is_refund',
          'document', 'page', 'review_notes']
SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['transactions'], 'properties': {
    'transactions': {'type': 'array', 'items': {'type': 'object', 'required': FIELDS, 'additionalProperties': False,
        'properties': {name: {'type': 'boolean' if name == 'is_refund' else 'integer' if name in ('document', 'page') else ['string', 'null']} for name in FIELDS}}}}}


@pytest.fixture
def transaction_ranker(settings):
    state = {'requests': [], 'unknown': False}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            state['requests'].append(request)
            if len(state['requests']) in state.get('fail_calls', set()):
                self.send_response(503)
                self.end_headers()
                return
            answers = {}
            candidates = {value['id']: value for value in request['state'].get('candidates', [])}
            if state.get('reject_batches') and len(candidates) > 1:
                self.send_response(413)
                self.end_headers()
                return
            for key, question in request['questions'].items():
                prefix, _, name = key.rpartition('.')
                name = name or key
                fields = candidates.get(prefix, {}).get('fields', {})
                choices = {'record_type': 'exclude' if fields.get('Description') == 'Opening balance' else 'transaction',
                           'account_id': state.get('accounts', {}).get(request['state']['pages'][0]['document'], 'checking'),
                           'counterparty_account_id': state.get('counterparty', '__unknown__'),
                           'category_id': 'food', 'direction': 'incoming' if fields.get('Description') == 'Payment' else 'outgoing', 'refund': 'no'}
                value = choices.get(name)
                if name in ('date', 'amount'):
                    value = next((choice for choice in question['criteria'] if choice != '__unknown__'), '__unknown__')
                if name == 'direction' and 'direction' in state:
                    value = state['direction']
                if name == 'amount' and state.get('amount'):
                    value = state['amount']
                answers[key] = {'type': 'choice', 'choice': '__unknown__' if state['unknown'] else value}
            response = {'model': 'kev-test', 'answers': answers}
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield replace(settings, llm_base_url='', llm_model='', systemone_ip='127.0.0.1', systemone_port=server.server_port), state
    server.shutdown()
    server.server_close()
    thread.join()


def upload(settings, content, filename='statement.pdf', **overrides):
    return create_app(settings).test_client().post('/v1/transactions',
        headers={'Authorization': 'Bearer ' + settings.api_key},
        data={'documents': (BytesIO(content), filename), 'context': json.dumps(CONTEXT),
              'output_format': json.dumps(SCHEMA), **overrides})


def test_pdf_actual_worker_uses_systemone_without_llm(transaction_ranker, pdf_bytes):
    settings, state = transaction_ranker
    response = upload(settings, pdf_bytes)
    assert response.status_code == 200, response.json
    row, = response.json['data']['transactions']
    assert row['amount'] == '12.34' and row['date'] == '2026-11-15'
    assert row['source_account_id'] == 'checking' and row['category_id'] == 'food'
    assert state['requests'][0]['state']['context'] == {'accounts': CONTEXT['accounts'], 'filename': 'statement.pdf'}
    assert len(state['requests']) == 8
    assert all(len(request['questions']) == 1 for request in state['requests'])
    assert 'LLM' not in json.dumps(state['requests'])
    capabilities = create_app(settings).test_client().get('/v1/capabilities', headers={'Authorization': 'Bearer ' + settings.api_key}).json
    assert capabilities['transaction_extraction_configured'] and not capabilities['extraction_configured']


def test_csv_rows_mirrored_and_summary_preserved_until_decision(transaction_ranker):
    settings, state = transaction_ranker
    content = b'Date,Description,Amount\r\n2026-11-15,"Market, shop",-12.34\r\n2026-11-15,Payment,12.34\r\n2026-11-01,Opening balance,999.00\r\n'
    response = upload(settings, content, 'transactions.csv')
    assert response.status_code == 200, response.json
    rows = response.json['data']['transactions']
    assert len(rows) == 2 and len(state['requests']) == 16
    assert rows[0]['description'] == 'Market, shop'
    assert rows[0]['amount'] == rows[1]['amount'] == '12.34'
    assert rows[0]['source_account_id'] == 'checking' and rows[0]['destination_account_id'] is None
    assert rows[1]['source_account_id'] is None and rows[1]['destination_account_id'] == 'checking'
    assert sum('account_id' in request['questions'] for request in state['requests']) == 1
    assert all('currency' not in request['questions'] for request in state['requests'])
    assert all(not {'source_account_id', 'destination_account_id'} & request['questions'].keys() for request in state['requests'])
    assert response.json['pages'][0]['method'] == 'csv'
    for request in state['requests'][1:]:
        assert 'text' not in request['state']['pages'][0]
        assert len(request['state']['candidates']) == 1


@pytest.mark.parametrize('filename,header,skipped', [
    ('statement-sanitized.csv', 'Memo,Amount,Description,Date,Balance', True),
    ('SANITIZED-statement.CSV', 'Memo,Amount,Description,Date,Balance', True),
    ('statement.csv', 'Memo,Amount,Description,Date,Balance', False),
    ('statement-sanitized.csv', 'Memo,Amount,Description,Posted,Balance', False),
    ('statement-sanitized.csv', 'Memo,Amount,description,Date,Balance', False),
])
def test_sanitized_csv_skips_only_date_and_amount_questions(transaction_ranker, filename, header, skipped):
    settings, state = transaction_ranker
    content = (header + '\nOther memo,-12.34,"Market, shop 99.00",2026-11-15,999.00\n').encode()
    response = upload(settings, content, filename)
    assert response.status_code == 200, response.json
    row, = response.json['data']['transactions']
    questions = [next(iter(call['questions'])) for call in state['requests']]
    assert ('candidate_0001.date' not in questions) == skipped
    assert ('candidate_0001.amount' not in questions) == skipped
    assert {'account_id', 'candidate_0001.record_type', 'candidate_0001.direction',
            'candidate_0001.counterparty_account_id', 'candidate_0001.category_id',
            'candidate_0001.refund'} <= set(questions)
    if skipped:
        assert row['date'] == '2026-11-15'
        assert row['amount'] == '12.34'
        assert row['description'] == 'Market, shop 99.00'
        assert len(state['requests']) == 6


def test_sanitized_csv_invalid_cells_fall_back_per_field(transaction_ranker):
    settings, state = transaction_ranker
    response = upload(settings, b'Date,Description,Amount\n03/04/2026,Market,-12.34\n2026-11-15,Market,invalid\n', 'sanitized.csv')
    assert response.status_code == 200, response.json
    questions = [next(iter(call['questions'])) for call in state['requests']]
    assert 'candidate_0001.date' in questions
    assert 'candidate_0001.amount' not in questions
    assert 'candidate_0002.date' not in questions
    assert 'candidate_0002.amount' in questions
    first, second = response.json['data']['transactions']
    assert first['amount'] == '12.34'
    assert second['date'] == '2026-11-15'
    assert second['amount'] is None


def test_sanitized_filename_does_not_skip_questions_for_non_csv_pages(transaction_ranker):
    settings, state = transaction_ranker
    pages = [dict(document=1, page=1, method='embedded', text='2026-11-15 Market 12.34')]
    extract_transactions(pages, CONTEXT, validate_schema(SCHEMA), settings, time.monotonic() + 10,
                         filenames=['sanitized.pdf'])
    questions = [next(iter(call['questions'])) for call in state['requests']]
    assert 'candidate_0001.date' in questions and 'candidate_0001.amount' in questions


def test_sanitized_csv_values_preserve_decimal_precision_and_empty_descriptions():
    fields = dict(Date='2026-11-15', Description='', Amount='-9007199254740993.12345678')
    assert sanitized_csv_values(fields, 'sanitized.csv') == dict(
        date='2026-11-15', description='', amount='9007199254740993.12345678')


def test_receipt_image_total_is_one_transaction(transaction_ranker, tmp_path, monkeypatch):
    settings, state = transaction_ranker
    state['amount'] = '13.50'
    path = tmp_path / 'receipt.png'
    Image.new('RGB', (30, 30), 'white').save(path)
    monkeypatch.setattr('ocr_processor.documents.recognize', lambda *args: 'Market\n2026-11-15\nItem 10.00\nTax 3.50\nTOTAL USD 13.50')
    result = process({'mode': 'transactions', 'files': [str(path)], 'context': CONTEXT, 'schema': SCHEMA, 'force_ocr': False}, tmp_path, settings)
    row, = result['data']['transactions']
    assert row['amount'] == '13.50' and result['pages'][0]['method'] == 'ocr'


def test_unknown_values_and_schema_validation(transaction_ranker):
    settings, state = transaction_ranker
    state['unknown'] = True
    pages = [{'document': 1, 'page': 1, 'method': 'embedded', 'text': 'Unclear receipt 12.34'}]
    data, warnings = extract_transactions(pages, CONTEXT, validate_schema(SCHEMA), settings, time.monotonic() + 10)
    assert data['transactions'][0]['amount'] is None
    assert data['transactions'][0]['category_id'] is None
    assert data['transactions'][0]['currency'] == 'USD'
    assert data['transactions'][0]['account_id'] is None
    assert data['transactions'][0]['source_account_id'] is None
    assert data['transactions'][0]['destination_account_id'] is None
    assert warnings
    with pytest.raises(ServiceError, match='output_format'):
        extract_transactions(pages, CONTEXT, validate_schema({'type': 'object', 'required': ['missing']}), settings, time.monotonic() + 10)


def test_non_amount_text_never_reaches_ranker(transaction_ranker):
    settings, state = transaction_ranker
    pages = [dict(document=1, page=1, method='embedded',
                  text='2026-11-15\nPhone 212-555-0199\nUID 123456\n123 Main Street')]
    data, warnings = extract_transactions(pages, CONTEXT, validate_schema(SCHEMA), settings, time.monotonic() + 10)
    assert data == {'transactions': []}
    assert state['requests'] == []
    assert any('no transaction candidates' in warning for warning in warnings)


@pytest.mark.parametrize('payload', [b'junk', b'a,b\n1,2,3\n', b'a,a\n1,2\n', b'a,b\n1,\x00\n'])
def test_reject_malformed_csv(payload):
    assert csv_rows(payload) is None


def test_csv_encoding_dates_and_integer_amounts():
    assert csv_rows('Date;Amount\n2026-11-15;12\n'.encode('utf-16'))[1][1] == '12'
    assert set(dates('11/15', 'Statement 2026')) == {'2026-11-15'}
    assert dates('11/15', 'No statement year') == {}
    assert set(dates('15 November', 'Statement 2026')) == {'2026-11-15'}
    assert set(dates('2026-11-15T12:30:00', '')) == {'2026-11-15'}
    assert set(dates('03/04/2026', '')) == {'2026-03-04', '2026-04-03'}
    assert set(amounts('', {'Amount': '-12'})) == {'12'}
    assert set(amounts('', {'Amount': '12,50'})) == {'12.50'}
    assert set(amounts('EUR 1.234,56')) == {'1234.56'}
    assert set(amounts('USD 1,234.56')) == {'1234.56'}
    assert set(amounts('JPY 1000')) == {'1000'}


@pytest.mark.parametrize('context', [[], {'accounts': [{'id': 'a'}, {'id': 'a'}]}, {'accounts': [None]}, {'categories': [{'id': str(i)} for i in range(255)]}, {'default_currency': None}, {'default_currency': 'usd'}])
def test_invalid_context_rejected(context):
    with pytest.raises(ServiceError):
        validate_context(context)


def test_transaction_endpoint_requires_systemone_and_schema(settings, transaction_ranker):
    assert upload(settings, b'a,b\n1,2\n').status_code == 503
    configured, _ = transaction_ranker
    assert upload(configured, b'a,b\n1,2\n', output_format='not-json').status_code == 400
    assert upload(configured, b'a,b\n1,2\n', instructions='unsupported').status_code == 400


def test_extended_timeouts_are_configurable(monkeypatch):
    from ocr_processor.config import Settings
    for key in ('REQUEST_TIMEOUT_SECONDS', 'SYSTEMONE_TIMEOUT_SECONDS', 'OCR_TIMEOUT_SECONDS'):
        monkeypatch.delenv(key, raising=False)
    settings = Settings.from_env()
    assert (settings.timeout, settings.systemone_timeout, settings.ocr_timeout) == (1800, 600, 120)
    monkeypatch.setenv('SYSTEMONE_TIMEOUT_SECONDS', '900')
    assert Settings.from_env().systemone_timeout == 900
    with pytest.raises(RuntimeError, match='timeouts'):
        create_app(replace(settings, api_key='test-secret-' * 4, systemone_timeout=0))


def test_systemone_timeout_uses_call_limit_and_remaining_batch_budget(transaction_ranker, monkeypatch):
    import httpx
    settings, _ = transaction_ranker
    stream = httpx.Client.stream
    timeouts = []

    def capture(self, *args, **kwargs):
        timeouts.append(kwargs['timeout'])
        return stream(self, *args, **kwargs)

    monkeypatch.setattr(httpx.Client, 'stream', capture)
    pages = [{'document': 1, 'page': 1, 'method': 'embedded', 'text': '2026-11-15 Market USD 12.34'}]
    for remaining in (1800, 10):
        extract_transactions(pages, CONTEXT, validate_schema(SCHEMA), settings, time.monotonic() + remaining)
    assert timeouts[0] == 600
    assert timeouts[1] == 600
    assert len(timeouts) == 16
    assert all(value == 600 for value in timeouts[:8])
    assert all(0 < value <= 10 for value in timeouts[8:])


def test_account_selected_once_across_pages_and_separately_per_document(transaction_ranker):
    settings, state = transaction_ranker
    state['accounts'] = {1: 'checking', 2: 'savings'}
    context = {**CONTEXT, 'default_currency': 'CAD',
               'accounts': CONTEXT['accounts'] + [{'id': 'savings', 'name': 'Savings', 'currency': 'EUR'}]}
    pages = [{'document': document, 'page': page, 'method': 'embedded',
              'text': '2026-11-15 Market EUR 12.34'} for document, page in [(1, 1), (2, 1), (1, 2)]]
    data, _ = extract_transactions(pages, context, validate_schema(SCHEMA), settings, time.monotonic() + 10)
    rows = data['transactions']
    assert [row['account_id'] for row in rows] == ['checking', 'checking', 'savings']
    assert [row['source_account_id'] for row in rows] == ['checking', 'checking', 'savings']
    assert all(row['currency'] == 'CAD' and row['destination_account_id'] is None for row in rows)
    account_requests = [request for request in state['requests'] if 'account_id' in request['questions']]
    assert len(account_requests) == 2
    assert [page['page'] for page in account_requests[0]['state']['pages']] == [1, 2]
    assert all(set(request['questions']) == {'account_id'} for request in account_requests)
    assert all('currency' not in request['questions'] for request in state['requests'])


def test_decisions_are_single_requests_and_exclusions_skip_remaining_calls(transaction_ranker):
    settings, state = transaction_ranker
    state['reject_batches'] = True
    response = upload(settings, b'Date,Description,Amount\n2026-11-15,Market,12.34\n2026-11-16,Payment,25.00\n2026-11-01,Opening balance,999.00\n', 'rows.csv')
    assert response.status_code == 200, response.json
    rows = response.json['data']['transactions']
    assert [row['amount'] for row in rows] == ['12.34', '25.00']
    assert [row['direction'] for row in rows] == ['outgoing', 'incoming']
    assert len(state['requests']) == 16
    assert all(len(request['questions']) == 1 for request in state['requests'])
    assert list(state['requests'][-1]['questions']) == ['candidate_0003.record_type']


def test_retry_reuses_successful_decisions(transaction_ranker, tmp_path):
    settings, state = transaction_ranker
    state['fail_calls'] = {6}
    path = tmp_path / 'rows.csv'
    path.write_bytes(b'Date,Description,Amount\n2026-11-15,Market,12.34\n2026-11-16,Payment,25.00\n')
    job = dict(mode='transactions', files=[str(path)], context=CONTEXT, schema=SCHEMA, force_ocr=False)
    with pytest.raises(ServiceError) as exc:
        process(job, tmp_path, settings)
    assert exc.value.details['decision'] == 'amount'
    result = process(job, tmp_path, settings)
    assert [row['amount'] for row in result['data']['transactions']] == ['12.34', '25.00']
    assert len(state['requests']) == 16
    keys = [next(iter(request['questions'])) for request in state['requests']]
    assert keys.count('account_id') == 1
    assert keys.count('candidate_0001.date') == 1
    assert keys.count('candidate_0001.amount') == 2


@pytest.mark.parametrize('batch_size', [1, 2, 3])
@pytest.mark.parametrize('reject_batches', [False, True])
def test_candidate_requests_include_only_their_source_pages(transaction_ranker, batch_size, reject_batches):
    settings, state = transaction_ranker
    settings = replace(settings, transaction_batch_size=batch_size)
    state['reject_batches'] = reject_batches
    pages = [dict(document=1, page=number, method='embedded', text=text)
             for number, text in enumerate([
                 'Statement dated 2026-11-30',
                 '11/15 Shop 12.34\n11/16 Coffee 5.00',
                 '11/17 Hotel 90.00',
                 'Contact us at 212-555-0199',
             ], 1)]
    data, _ = extract_transactions(pages, CONTEXT, validate_schema(SCHEMA), settings, time.monotonic() + 10)
    assert len(data['transactions']) == 3
    # Statement-year evidence still supplies the date choices even when that
    # page is not included in a candidate request.
    assert [row['date'] for row in data['transactions']] == ['2026-11-15', '2026-11-16', '2026-11-17']
    account_request, *candidate_requests = state['requests']
    assert set(account_request['questions']) == {'account_id'}
    assert account_request['state']['pages'] == pages
    assert candidate_requests
    for request in candidate_requests:
        candidates = request['state']['candidates']
        source_numbers = {candidate['page'] for candidate in candidates}
        assert request['state']['pages'] == [page for page in pages if page['page'] in source_numbers]
        name = next(iter(request['questions'])).split('.', 1)[1]
        if name in ('direction', 'counterparty_account_id'):
            assert request['state']['account_id'] == 'checking'
            assert request['state']['account'] == CONTEXT['accounts'][0]
        else:
            assert 'account_id' not in request['state']
            assert 'account' not in request['state']
    assert [row['page'] for row in data['transactions']] == [2, 2, 3]


@pytest.mark.parametrize('account_id', [None, '', [], 'missing', '__unknown__'])
def test_selected_account_must_exist(account_id):
    with pytest.raises(ServiceError, match='account_id'):
        validate_context({**CONTEXT, 'account_id': account_id})


def test_selected_account_skips_identification_for_every_document(transaction_ranker):
    settings, state = transaction_ranker
    context = {**CONTEXT, 'account_id': 'checking'}
    response = upload(settings, b'Date,Description,Amount\n2026-11-15,Market,12.34\n',
                      context=json.dumps(context))
    assert response.status_code == 200, response.json
    assert len(state['requests']) == 7
    assert all('account_id' not in request['questions'] for request in state['requests'])
    assert state['requests'][1]['state']['account_id'] == 'checking'
    pages = [dict(document=i, page=1, method='embedded', text='2026-11-15 Market 12.34') for i in (1, 2)]
    data, _ = extract_transactions(pages, context, validate_schema(SCHEMA), settings, time.monotonic() + 10)
    assert {row['document'] for row in data['transactions']} == {1, 2}
    assert all(row['account_id'] == 'checking' and row['source_account_id'] == 'checking' for row in data['transactions'])
    assert all('account_id' not in call['questions'] for call in state['requests'])


def test_only_decision_specific_choices_and_context_are_sent(transaction_ranker):
    settings, state = transaction_ranker
    context = {**CONTEXT, 'accounts': CONTEXT['accounts'] + [{'id': 'savings', 'name': 'Private savings'}]}
    pages = [dict(document=1, page=1, method='embedded', text='2026-11-15 Market USD 12.34')]
    extract_transactions(pages, context, validate_schema(SCHEMA), settings, time.monotonic() + 10)
    for request in state['requests']:
        serialized = json.dumps(request)
        assert 'rules' not in serialized and 'Markets' not in serialized
        assert 'currencies' not in serialized
        assert len(request['questions']) == 1
        key, question = next(iter(request['questions'].items()))
        if key == 'account_id':
            continue
        assert 'context' not in request['state']
        assert ('savings' in serialized) == key.endswith('.counterparty_account_id')
        assert len(request['state']['candidates']) == 1
        assert ('Groceries' in serialized) == key.endswith('.category_id')
        assert ('Daily purchases' in serialized) == key.endswith(('.direction', '.counterparty_account_id'))
        if key.endswith('.date'):
            assert set(question['criteria']) == {'__unknown__', '2026-11-15'}
        elif key.endswith('.amount'):
            assert set(question['criteria']) == {'__unknown__', '12.34'}


@pytest.mark.parametrize('direction', ['incoming', 'outgoing'])
def test_counterparty_account_fills_other_side_after_direction(transaction_ranker, direction):
    settings, state = transaction_ranker
    state.update(counterparty='savings', direction=direction)
    other = {'id': 'savings', 'name': 'Savings', 'account_number': '5678'}
    context = {**CONTEXT, 'accounts': CONTEXT['accounts'] + [other]}
    pages = [dict(document=1, page=1, method='embedded', text='2026-11-15 Transfer Savings 5678 USD 12.34')]
    data, _ = extract_transactions(pages, context, validate_schema(SCHEMA), settings, time.monotonic() + 10)
    row, = data['transactions']
    assert row['account_id'] == 'checking'
    assert row['source_account_id'] == ('checking' if direction == 'outgoing' else 'savings')
    assert row['destination_account_id'] == ('checking' if direction == 'incoming' else 'savings')
    keys = [next(iter(request['questions'])) for request in state['requests']]
    assert keys[2:4] == ['candidate_0001.direction', 'candidate_0001.counterparty_account_id']
    request = state['requests'][3]
    assert request['state']['account_id'] == 'checking'
    assert request['state']['account'] == CONTEXT['accounts'][0]
    assert request['state']['direction'] == direction
    assert request['questions'][keys[3]]['criteria'] == {
        '__unknown__': 'Unknown or unsupported by evidence', 'savings': other}
    assert 'context' not in request['state']
    assert 'rules' not in json.dumps(request)
    assert 'Groceries' not in json.dumps(request)


@pytest.mark.parametrize('direction', ['incoming', 'outgoing'])
def test_unknown_counterparty_preserves_document_side(transaction_ranker, direction):
    settings, state = transaction_ranker
    state['direction'] = direction
    pages = [dict(document=1, page=1, method='embedded', text='2026-11-15 Market USD 12.34')]
    data, _ = extract_transactions(pages, CONTEXT, validate_schema(SCHEMA), settings, time.monotonic() + 10)
    row, = data['transactions']
    assert row['source_account_id'] == ('checking' if direction == 'outgoing' else None)
    assert row['destination_account_id'] == ('checking' if direction == 'incoming' else None)


def test_unknown_direction_does_not_assign_counterparty_to_a_side(transaction_ranker):
    settings, state = transaction_ranker
    state.update(direction='__unknown__', counterparty='savings')
    context = {**CONTEXT, 'accounts': CONTEXT['accounts'] + [{'id': 'savings'}]}
    pages = [dict(document=1, page=1, method='embedded', text='2026-11-15 Transfer USD 12.34')]
    data, _ = extract_transactions(pages, context, validate_schema(SCHEMA), settings, time.monotonic() + 10)
    row, = data['transactions']
    assert row['source_account_id'] is None and row['destination_account_id'] is None
    assert state['requests'][3]['state']['direction'] is None
