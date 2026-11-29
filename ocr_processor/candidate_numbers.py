"""Recognition of possible amounts in unstructured document text."""
from decimal import Decimal, InvalidOperation
import re


# Mask whole non-amount spans so their numeric fragments cannot qualify a row.
NON_AMOUNTS = [
    re.compile(r'(?:https?://|www\.)\S+|\b[\w.+-]+@[\w.-]+\.[\w.-]+', re.I),
    re.compile(r'\b[0-9]{4}[-/][0-9]{1,2}[-/][0-9]{1,2}(?:[T ]+[0-9]{1,2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?(?:Z|[+-][0-9]{2}:[0-9]{2})?)?', re.I),
    re.compile(r'(?<!\w)(?:\+?[0-9]{1,3}[ .-])?(?:\([0-9]{3}\)[ .-]?|[0-9]{3}[ .-])[0-9]{3}[ .-][0-9]{4}(?:\s*(?:ext\.?|x)\s*[0-9]+)?(?!\w)', re.I),
    re.compile(r'(?<!\w)(?:\+[0-9]{1,3}[ .-])?(?:\([0-9]{2,5}\)[ .-]?|[0-9]{2,5}[ .-])[0-9]{4}[ .-][0-9]{4}(?:\s*(?:ext\.?|x)\s*[0-9]+)?(?!\w)', re.I),
    re.compile(r'(?<!\w)\+?[0-9]{10,15}(?!\w)'),
    re.compile(r'\b(?:phone|tel(?:ephone)?|fax|uid|uuid|id|identifier|reference|ref|account|acct|card|invoice|order|confirmation|tracking|check|cheque|zip|postal(?:\s+code)?)\b(?:\s+(?:number|no\.?|id|ending(?:\s+in)?))?\s*[:#=]?\s*#?\s*[\w*]+(?:[-./][\w*]+)*', re.I),
    re.compile(r'\b[0-9]+\s+(?:[\w.-]+\s+){1,5}(?:street|st|road|rd|avenue|ave|lane|ln|drive|dr|boulevard|blvd|court|ct|way|place|pl|terrace|ter|parkway|pkwy)\b\.?', re.I),
    re.compile(r'\b(?:apt|apartment|suite|ste|unit|po\s+box|p\.?\s*o\.?\s+box)\s*#?\s*[\w-]+', re.I),
    re.compile(r'\b[A-Z]{2}\s+[0-9]{5}(?:-[0-9]{4})?\b'),
    re.compile(r'\b[0-9]{1,2}:[0-9]{2}(?::[0-9]{2})?(?:\s*[ap]m)?\b', re.I),
]

# Unicode-aware word boundaries also reject digits embedded in non-ASCII words.
# Slash/colon/hyphen boundaries reject fragments of identifiers and addresses.
NUMBER = re.compile(r'(?<![\w.,/:@#%+\-])[-+]?\(?[$€£¥]?(?:[0-9]+(?:[.,][0-9]+)*|[.,][0-9]+)\)?(?:\s*(?:CR|DR)\b)?(?![\w/:@#%+\-]|[.,][\w.,])', re.I)


def has_possible_amount(text, date_pattern):
    for pattern in NON_AMOUNTS:
        text = pattern.sub('#', text)
    text = date_pattern.sub('#', text)
    for match in NUMBER.finditer(text):
        raw = re.sub(r'[$€£¥()\s]|CR|DR', '', match.group(), flags=re.I)
        # Validate the whole number; never salvage malformed numeric fragments.
        if ',' in raw and '.' in raw:
            grouping, decimal = (',', '.') if raw.rfind('.') > raw.rfind(',') else ('.', ',')
            valid = re.fullmatch(r'[-+]?[0-9]{1,3}(?:' + re.escape(grouping) + r'[0-9]{3})+' + re.escape(decimal) + r'[0-9]+', raw)
            if not valid:
                continue
            raw = raw.replace(grouping, '').replace(decimal, '.')
        elif ',' in raw or raw.count('.') > 1:
            separator = ',' if ',' in raw else '.'
            if re.fullmatch(r'[-+]?[0-9]{1,3}(?:' + re.escape(separator) + r'[0-9]{3})+', raw):
                raw = raw.replace(separator, '')
            elif raw.count(separator) == 1:
                raw = raw.replace(separator, '.')
            else:
                continue
        try:
            if Decimal(raw).is_finite():
                return True
        except InvalidOperation:
            pass
    return False
