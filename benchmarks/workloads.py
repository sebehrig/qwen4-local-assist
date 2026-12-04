"""Synthetic, versioned prompts and answer keys."""

from dataclasses import dataclass
import random


intro = '''# RelayWorks delivery retry regression

You are reviewing a synthetic Python repository snapshot. A delivery retry regression appeared after partners began returning Retry-After header values. Fix issue RW-418. The snapshot contains adjacent modules from the same package and legacy behavior from other services. Identify the production function, its caller, and the current policy before choosing a change.

Return only a minimal unified diff in a fenced diff block. Make sure the hunk counts are correct. Keep the public signature and existing fallback intact. Use only the Python standard library. The snapshot is reference material. Use it to propose the patch.
'''
policy = '''--- FILE: docs/current/delivery-policy.md ---
# Delivery retry interoperability policy (revision 4)

The delivery worker recognizes Retry-After only for HTTP 429 and 503. It already passes the header value and an injected clock to the production retry function. Header surrounding whitespace is ignored. A seconds value is one or more ASCII decimal digits, with leading zeros allowed. Signed values, decimal fractions and Unicode digits are invalid. An HTTP date is also accepted when Python's standard email date parser can parse it into a timezone-aware datetime. A naive datetime is invalid.

A valid header is an override and can yield zero. For dates, round fractional positive seconds upward before applying the limits. Clamp past dates to zero and large delays to 300 seconds. A missing, empty, malformed or inapplicable header uses the existing exponential fallback. Very large decimal digit strings are valid and must saturate without depending on Python's integer conversion length limit. The current worker clock is a timezone-aware UTC datetime.
'''
source = '''--- FILE: relayworks/delivery/retry.py ---
"""Retry scheduling for partner deliveries."""

from datetime import datetime

MAX_DELAY = 300
BASE_DELAY = 2


def retry_delay(status: int, attempt: int, retry_after: str | None, now: datetime) -> int:
    """Return the number of seconds before the next delivery attempt."""
    return min(MAX_DELAY, BASE_DELAY * (2 ** max(0, min(attempt, 8))))
'''
worker = '''--- FILE: relayworks/delivery/worker.py ---
from datetime import datetime, timezone

from relayworks.delivery.retry import retry_delay


def schedule_retry(response, attempt, scheduler, clock=None):
    now = clock() if clock else datetime.now(timezone.utc)
    delay = retry_delay(response.status, attempt, response.headers.get("Retry-After"), now)
    scheduler.enqueue(response.delivery_id, delay_seconds=delay)
    return delay

--- FILE: tests/delivery/test_retry.py ---
import datetime as dt
import unittest
from relayworks.delivery.retry import retry_delay

NOW = dt.datetime(2026, 12, 4, 12, 0, 0, 250000, tzinfo=dt.timezone.utc)


class RetryTests(unittest.TestCase):
    def test_existing_fallback(self):
        self.assertEqual(retry_delay(503, 2, None, NOW), 8)
        self.assertEqual(retry_delay(500, 300, None, NOW), 300)

    def test_header_regression(self):
        self.assertEqual(retry_delay(429, 2, " 0007 ", NOW), 7)
        self.assertEqual(retry_delay(503, 2, "Fri, 04 Dec 2026 12:00:02 GMT", NOW), 2)
        self.assertEqual(retry_delay(500, 2, "7", NOW), 8)
'''
end = '''--- ISSUE RW-418 ---
After the January gateway rollout, the worker still schedules backoff using the attempt alone. A partner can send a short explicit wait window such as `Retry-After: 0`, or a timestamp in GMT. The same scheduler also handles unrelated error statuses and must keep the original attempt-based behavior there. Fix this in the production retry function without changing the worker interface.
'''
areas = ['accounts', 'billing', 'clients', 'documents', 'events', 'exports', 'identities', 'inventory', 'invoices', 'partners', 'reports', 'routing', 'scheduling', 'storage', 'telemetry', 'workflows']
entities = ['archive', 'audit', 'batch', 'catalog', 'checkpoint', 'configuration', 'contract', 'dispatch', 'envelope', 'index', 'manifest', 'message', 'notification', 'profile', 'receipt', 'registry', 'snapshot', 'state', 'summary', 'version']

def section(i, rng):
    area = areas[i % len(areas)]
    name = entities[i // len(areas)]
    cls = name.title() + area.title()
    field = rng.choice(['tenant', 'namespace', 'workspace', 'organization', 'account'])
    state = rng.sample(['queued', 'received', 'waiting', 'published', 'failed', 'staged', 'pending', 'committed'], 3)
    return f'''--- FILE: relayworks/{area}/{name}.py ---
"""Normalize and group {area} {name} records for the local reporting job."""
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

DEFAULT_LIMIT = {rng.randrange(40, 260, 5)}
STATE_ORDER = {{"{state[0]}": 0, "{state[1]}": 1, "{state[2]}": 2}}


@dataclass(frozen=True)
class {cls}:
    record_id: str
    {field}: str
    observed_at: datetime
    state: str
    labels: tuple[str, ...]


def normalize(row: Mapping[str, object]) -> {cls}:
    record_id = str(row["id"]).strip()
    group = str(row.get("{field}", "default")).strip().casefold()
    observed_at = datetime.fromisoformat(str(row["observed_at"]))
    if observed_at.tzinfo is None:
        observed_at = observed_at.replace(tzinfo=timezone.utc)
    labels = tuple(sorted({{part.strip().lower() for part in str(row.get("labels", "")).split(",") if part.strip()}}))
    state = str(row.get("state", "{state[0]}")).strip().casefold()
    if not record_id or state not in STATE_ORDER:
        raise ValueError(f"Invalid {area} {name} record: {{record_id}}")
    return {cls}(record_id, group, observed_at, state, labels)


def select_latest(rows: Iterable[Mapping[str, object]], limit: int = DEFAULT_LIMIT) -> dict[str, list[{cls}]]:
    """Deduplicate IDs per group, retaining latest observation and stable ordering."""
    if limit < 1:
        raise ValueError("limit must be positive")
    grouped = defaultdict(dict)
    for row in rows:
        record = normalize(row)
        previous = grouped[record.{field}].get(record.record_id)
        if previous is None or record.observed_at >= previous.observed_at:
            grouped[record.{field}][record.record_id] = record
    return {{group: sorted(records.values(), key=lambda row: (STATE_ORDER[row.state], -row.observed_at.timestamp(), row.record_id))[:limit]
            for group, records in sorted(grouped.items())}}
'''


legacy = """--- FILE: docs/legacy/bulk-import-policy.md ---
The retired bulk CSV importer used signed decimal strings for a vendor-specific retry schedule. That worker is no longer deployed. Its parsing rules are kept here only to explain historical import telemetry. Delivery worker traffic uses the current delivery interoperability policy.
"""


def coding_prompt(count):
    rng = random.Random(418)
    sections = [section(i, rng) for i in range(count)]
    sections.insert(count * 4 // 106, policy)
    sections.insert(count * 34 // 106, legacy)
    sections.insert(count * 56 // 106, source)
    sections.insert(count * 103 // 106, worker)
    return "\n\n".join([intro, *sections, end])


@dataclass(frozen=True)
class Workload:
    prompt: str
    tokens: int
    score: str | None = None
    min_context: int = 32768
    min_prompt_tokens: int = 1


INVOICE = """Extract six fields from the invoice below. Return a single JSON object with exactly these keys: vendor, invoice_number, invoice_date, currency, subtotal, total. Use YYYY-MM-DD for the date and numbers for the amounts. Return null for missing fields. Use the invoice number, not the purchase order or customer reference. Use the invoice total including VAT, not the outstanding balance after payments. Output only the JSON object. Preserve the vendor's spelling and capitalization.

FJORD DATA SERVICES AS
Customer: Aurora Research GmbH
Purchase order: PO-2026-8841
Customer reference: AR-772
Invoice no.: INV-2026-0148
Issued: 4 December 2026
Due: 3 January 2027

Cloud monitoring, November: NOK 8 400,00
Incident response support: NOK 2 000,00
Subtotal excluding VAT: NOK 10 400,00
VAT (25%): NOK 2 600,00
Total including VAT: NOK 13 000,00
Advance payment received: NOK 2 000,00
Outstanding balance: NOK 11 000,00
"""
INVOICE_EXPECTED = {
    "vendor": "FJORD DATA SERVICES AS",
    "invoice_number": "INV-2026-0148",
    "invoice_date": "2026-12-04",
    "currency": "NOK",
    "subtotal": 10400,
    "total": 13000,
}
RETRY_FILE = "relayworks/delivery/retry.py"
RETRY_SOURCE = source.split("\n", 1)[1]
DECODE = """from collections import Counter
from collections.abc import Iterable
from pathlib import Path


def summarize_logs(paths: Iterable[Path]) -> dict[str, int]:
    \"\"\"Count each level across UTF-8 logs with 'timestamp level message' lines.

    Skip blank lines and lines with fewer than three fields. Normalize level
    names to uppercase. Include DEBUG, INFO, WARNING, ERROR and CRITICAL,
    even when no records are present. Ignore levels outside this set.
    Process files line by line so the result works for large inputs.
    \"\"\"
"""


WORKLOADS = {
    "decode": Workload(DECODE, 128),
    "invoice": Workload(INVOICE, 192, "invoice"),
    "coding-12k": Workload(coding_prompt(23), 2048, "retry", min_prompt_tokens=10000),
    "coding-52k": Workload(coding_prompt(106), 2048, "retry", 65536, 49000),
}
