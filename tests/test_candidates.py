from io import BytesIO

import pytest

from ocr_processor.app import create_app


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
