from io import BytesIO

import pytest

from ocr_processor.app import create_app
from ocr_processor.transactions import candidates


PATH = '/v1/extract-candidates'


def post(settings, documents, **fields):
    return create_app(settings).test_client().post(
        PATH, headers={'Authorization': 'Bearer ' + settings.api_key},
        data={'documents': [(BytesIO(content), name) for content, name in documents], **fields})


def test_candidates_pdf_without_models(settings, pdf_bytes):
    response = post(settings, [(pdf_bytes, 'statement.pdf')])
    assert response.status_code == 200, response.json
    page, = response.json['pages']
    candidate, = response.json['candidates']
    assert page['method'] == 'embedded'
    assert candidate == dict(id='candidate_0001', text=page['text'], fields={}, document=1, page=1, line=1)
    assert '12.34' in candidate['text']
    assert isinstance(response.json['warnings'], list)
    assert response.headers['Cache-Control'] == 'no-store'


def test_csv_candidates_preserve_rows_fields_and_document_identity(settings):
    csv = b'Date,Description,Amount\n2026-11-15,"Market, shop",-12.34\n2026-11-16,Opening balance,999.00\n'
    response = post(settings, [(csv, 'one.csv'), (csv, 'two.csv')])
    assert response.status_code == 200, response.json
    rows = response.json['candidates']
    assert [(row['document'], row['id'], row['line']) for row in rows] == [
        (1, 'candidate_0001', 2), (1, 'candidate_0002', 3),
        (2, 'candidate_0001', 2), (2, 'candidate_0002', 3)]
    assert rows[0]['fields'] == {'Date': '2026-11-15', 'Description': 'Market, shop', 'Amount': '-12.34'}
    assert rows[1]['fields']['Description'] == 'Opening balance'


def test_candidates_require_auth(settings):
    assert create_app(settings).test_client().post(PATH).status_code == 401


@pytest.mark.parametrize('fields', [{'force_ocr': 'yes'}, {'context': '{}'}, {'schema': '{}'}])
def test_candidates_reject_invalid_fields(settings, pdf_bytes, fields):
    assert post(settings, [(pdf_bytes, 'statement.pdf')], **fields).status_code == 400


def test_candidates_limit_across_documents(settings):
    csv = b'Date,Description,Amount\n' + b'2026-11-15,Market,12.34\n' * 251
    response = post(settings, [(csv, 'one.csv'), (csv, 'two.csv')])
    assert response.status_code == 413, response.json
    assert response.json['error']['code'] == 'candidate_limit'


def test_candidates_reject_malformed_document(settings):
    response = post(settings, [(b'%PDF-broken', 'broken.pdf')])
    assert response.status_code == 422, response.json


@pytest.mark.parametrize('text', [
    'Merchant receipt', 'Total twelve dollars', '2026-11-15',
    '11/15/2026 Statement', '15 November 2026', 'November 15, 2026',
    '2026-11-15T12:30:45.123Z', 'Phone 212-555-0199',
    '(212) 555-0199 ext 42', '+1 212 555 0199', '212.555.0199',
    '2125550199', 'UID 12345', 'Reference: 123456', 'Invoice #12345',
    'abc123', '123abc', '订单123', '123订单', 'abc-12.34', '12.34-xyz',
    '550e8400-e29b-41d4-a716-446655440000', '192.168.1.1',
    '123 Main Street', '123 Main St.\nSuite 42\nBoston MA 02110',
    'PO Box 123', 'Account number 123456', 'ZIP 90210', 'Card ending 1234',
    '2026-11-15-123', '+44 20 7946 0958', '(020) 7946 0958 ext 42',
    'https://shop.example/?price=12.34', 'user+12.34@example.com',
])
@pytest.mark.parametrize('method', ['embedded', 'ocr'])
def test_text_candidates_require_possible_amount(text, method):
    page = dict(document=1, page=1, method=method, text=text)
    assert list(candidates([page])) == []


@pytest.mark.parametrize('amount', [
    '12', '0', '12.34', '-12.34', '+12.34', '$12.34', '(12.34)',
    'USD 12', '€12,50', '1,234.56', '1.234,56', '1,234', '12.34 CR', '.50', '$.50',
])
def test_text_candidates_accept_possible_amounts(amount):
    text = '2026-11-15 Market\nPhone 212-555-0199\n123 Main Street\nTotal ' + amount
    page = dict(document=1, page=1, method='ocr', text=text)
    assert list(candidates([page])) == [(page, text, {}, 1)]


def test_month_prefix_in_merchant_name_does_not_hide_amount():
    page = dict(document=1, page=1, method='embedded', text='11/16/2026 Market 12.34')
    assert list(candidates([page])) == [(page, page['text'], {}, 1)]


def test_filter_after_splitting_preserves_continuations_and_source_lines():
    page = dict(document=1, page=2, method='embedded', text=(
        'Header\n\n11/15/2026 Contact\nPhone 212-555-0199\n'
        '11/16/2026 Market\nPaid 12.34\n11/17/2026 Notice\nUID 12345'))
    assert list(candidates([page])) == [(page, '11/16/2026 Market\nPaid 12.34', {}, 4)]


def test_csv_candidates_are_not_filtered(settings):
    content = b'Date,Description,Amount\n2026-11-15,Notice,\n2026-11-16,Phone,212-555-0199\n'
    response = post(settings, [(content, 'rows.csv')])
    assert response.status_code == 200, response.json
    assert [row['fields']['Amount'] for row in response.json['candidates']] == ['', '212-555-0199']


def test_filtered_candidates_have_contiguous_ids(settings, tmp_path, monkeypatch):
    from PIL import Image
    from ocr_processor.worker import process

    path = tmp_path / 'receipt.png'
    Image.new('RGB', (30, 30), 'white').save(path)
    monkeypatch.setattr('ocr_processor.documents.recognize', lambda *args:
                        '11/15/2026 Notice\n11/16/2026 Market 12.34\n11/17/2026 Phone 212-555-0199')
    result = process(dict(mode='extract-candidates', files=[str(path)], force_ocr=False), tmp_path, settings)
    row, = result['candidates']
    assert row['id'] == 'candidate_0001' and row['line'] == 2
    assert row['text'] == '11/16/2026 Market 12.34'
