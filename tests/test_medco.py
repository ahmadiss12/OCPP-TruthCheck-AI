"""Entirely fictional records. The private workbook is never a test fixture."""
import unittest
from src.medco import MedcoParser
from src.prediction import load_model, review


def example():
    # One charging transaction crosses a connection boundary.
    rows = []

    def add(t, conn='c1'):
        rows.append((len(rows)+2, 'dummy', conn, t))

    def status(stamp, state, conn, info='null'):
        add('StatusNotificationRequest{connectorId='+str(conn)+', status='+state +
            ', timestamp="2024-01-01T'+stamp+'Z", info='+info+'}')
    add('StartTransactionRequest{connectorId=2, meterStart=100, timestamp="2024-01-01T10:00:00Z"}')
    status('10:00:05', 'Charging', 2)
    for i in range(6):
        c = 'c1' if i < 3 else 'c2'
        energy = 100+100*i
        add(
            f'ConnectorId = 2, TransactionId= 17, Timestamp= 2024-01-01T10:0{i}:30Z, EnergyWh= {energy}, begin_ecounter= 100', c)
        add('getSampledValue = SampledValue{value=6000, measurand=Power.Active.Import, unit=W}'
            + f'SampledValue{{value={energy}, measurand=Energy.Active.Import.Register, unit=Wh}}', c)
    add('StopTransactionRequest{timestamp="2024-01-01T10:08:00Z", transactionId=17, meterStop=900, reason=Other}')
    for connector in (0, 1, 2):
        status('12:00:00', 'Faulted', connector, 'Door Open')
        status('12:00:30', 'Available', connector)
    return rows[::-1]


class MedcoTests(unittest.TestCase):
    def test_join_units_and_cutoff(self):
        audit = MedcoParser().parse(example())
        self.assertEqual(audit['eligible'], 1)
        s = audit['sessions'][0]
        self.assertTrue(s['connection_changed'])
        self.assertIsNone(s['label'])
        self.assertEqual(s['sample']['readings'], [['Charging', 100*i, 6] for i in range(5)])

    def test_incidents(self):
        audit = MedcoParser().parse(example())
        self.assertEqual(audit['fault_messages'], 3)
        self.assertEqual(len(audit['incidents']), 1)
        incident = audit['incidents'][0]
        self.assertFalse(incident['overlap'])
        self.assertEqual(incident['recovery_seconds'], 30)

    def test_no_start_excluded(self):
        audit = MedcoParser().parse(example()[:-1])
        self.assertEqual(audit['eligible'], 0)
        self.assertIsNone(audit['sessions'][0]['sample'])

    def test_later_fault_independent(self):
        rows = example()
        old = MedcoParser().parse(rows)['sessions'][0]
        new = MedcoParser().parse([(n, d, s, t.replace('12:00:00', '10:06:00').replace(
            'reason=Other', 'reason=Local')) for n, d, s, t in rows])['sessions'][0]
        self.assertEqual(new['events'], 1)
        self.assertIsNone(new['label'])
        model, _ = load_model()
        self.assertEqual(review(old['sample'], model), review(new['sample'], model))

    def test_missing_power_is_not_zero(self):
        filtered = [r for r in example() if 'value=300,' not in r[3]]
        self.assertEqual(MedcoParser().parse(filtered)['eligible'], 0)

    def test_no_source_identifiers_in_report(self):
        self.assertNotIn('dummy', str(MedcoParser().parse(example())))
