"""Local MEDCO replay. No simulation, persistent storage or weight changes."""
from collections import defaultdict
from datetime import datetime, timezone
import re
from .entities import ChargingSession
from .labeling import SessionLabeler
from .workbook import LogWorkbook


def field(text, key, default=None):
    match = re.search(r'\b'+key+r'\s*=\s*"?([^,}"]+)', text, re.I)
    return match[1].strip() if match else default


def timestamp(text):
    value = datetime.fromisoformat(field(text, 'timestamp').replace('Z', '+00:00'))
    if not value.tzinfo:
        raise ValueError('Missing timezone.')
    return value.astimezone(timezone.utc)


def sampled_pair(text):
    values = {}
    for block in re.findall(r'SampledValue\{([^{}]+)\}', text):
        meas = field(block, 'measurand')
        if meas in ('Energy.Active.Import.Register', 'Power.Active.Import'):
            values[meas] = (float(field(block, 'value')), field(block, 'unit'))
    if len(values) < 2:
        return None
    wh, eu = values['Energy.Active.Import.Register']
    kw, pu = values['Power.Active.Import']
    if eu not in ('Wh', 'kWh') or pu not in ('W', 'kW'):
        return None
    return wh*(1000 if eu == 'kWh' else 1), kw/(1000 if pu == 'W' else 1)


class MedcoParser:
    """Join the two complementary meter rows by register, connection and proximity."""

    def __init__(self):
        self._meters = defaultdict(list)
        self._power = defaultdict(list)
        self._stops = defaultdict(list)
        self._starts = defaultdict(list)
        self._status = defaultdict(list)
        self._faults = defaultdict(list)
        self._devices = set()
        self._rows = 0

    def _read(self, rows):
        for n, device, connection, text in rows:
            self._rows += 1
            self._devices.add(device)
            if text.startswith('getSampledValue'):
                pair = sampled_pair(text)
                if pair:
                    energy, kw = pair
                    self._power[device, connection, energy].append((n, kw))
            elif text.startswith('ConnectorId') and 'EnergyWh' in text:
                tx = field(text, 'TransactionId')
                self._meters[device, tx].append((timestamp(text), n, connection,
                                                 field(text, 'connectorId'), float(
                                                     field(text, 'EnergyWh')),
                                                 float(field(text, 'begin_ecounter'))))
            elif 'StartTransactionRequest{' in text:
                self._starts[device, field(text, 'connectorId')].append(
                    (timestamp(text), float(field(text, 'meterStart'))))
            elif 'StopTransactionRequest{' in text:
                self._stops[device, field(text, 'transactionId')].append(
                    (timestamp(text), field(text, 'reason', 'Unknown'), float(field(text, 'meterStop'))))
            elif 'StatusNotificationRequest{' in text:
                t = timestamp(text)
                connector = field(text, 'connectorId')
                status = field(text, 'status')
                self._status[device, connector].append((t, status))
                if status == 'Faulted':
                    self._faults[device, t, field(text, 'errorCode'),
                                 field(text, 'info')].append(connector)
        for series in self._status.values():
            series.sort()

    def _minutes(self, device, connector, start, meters, count):
        # Only use times strictly before the cutoff. Never backfill from a later state.
        readings = [None]*count
        for t, n, connection, _, energy, base in meters:
            seconds = (t-start).total_seconds()
            if not 0 <= seconds < count*60:
                continue
            candidates = [(abs(i-n), kw) for i, kw in self._power[device, connection, energy]
                          if 0 < abs(i-n) <= 3]
            if not candidates:
                continue
            candidates.sort()
            if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
                continue
            previous = [s for time, s in self._status[device, connector] if start <= time <= t]
            if not previous or previous[-1] not in ('Charging', 'SuspendedEV', 'SuspendedEVSE'):
                continue
            state = 'Charging' if previous[-1] == 'Charging' else 'Paused'
            readings[int(seconds//60)] = [state, energy-base, candidates[0][1]]
        return readings

    def _session(self, key, meters, name):
        device, tx = key
        first, _, _, connector, _, base = meters[0]
        starts = [time for time, wh in self._starts[device, connector]
                  if wh == base and 0 <= (first-time).total_seconds() <= 60]
        stops = self._stops[key]
        item = dict(name=name, source='MEDCO', label=None, sample=None,
                    first=first.isoformat(), reason='Unknown', stop=None)
        if len(stops) == 1:
            end, reason, final = stops[0]
            item.update(stop=end.isoformat(), reason=reason)
        if len(starts) != 1 or len(stops) != 1:
            item['info'] = 'Missing or ambiguous start or stop. Excluded from prediction.'
            return item
        start = starts[0]
        duration = (end-start).total_seconds()
        if (duration <= 300 or meters[-1][0] > end or any(
                m[3] != connector or m[5] != base for m in meters)):
            item['info'] = 'Short session or inconsistent transaction boundaries. Excluded.'
            return item
        if duration > 86400:
            item['info'] = 'Over 24 hours. Outside the supported replay length.'
            return item
        minutes = self._minutes(device, connector, start, meters, int(duration//60))
        item.update(minutes=minutes, start_time=start, end_time=end, first=start.isoformat())
        rows = minutes[:5]
        # A missing Excel join is not necessarily lost charger communication.
        if not all(rows):
            item['info'] = 'Incomplete five-minute window. Excluded from prediction.'
            return item
        sample = dict(name=name, readings=rows)
        try:
            ChargingSession.parse(sample)
        except ValueError:
            item['info'] = 'Invalid or decreasing meter. Excluded from prediction.'
            return item
        events = sum(d == device and start <= time <= end and
                     (connector in conns or '0' in conns)
                     for (d, time, _, _), conns in self._faults.items())
        changed = len({m[2] for m in meters}) > 1
        gap = max(((b[0]-a[0]).total_seconds() for a, b in zip(meters, meters[1:])), default=0)
        energy = (final-base)/1000
        assessment = ('Recorded power interruption. Root cause unverified.' if reason == 'PowerLoss'
                      else SessionLabeler.assess(reason, energy, events, changed))
        info = (f'{energy:.3f} kWh over {duration/60:.1f} min. Stop reason: {reason}. '
                f'Longest reading gap: {gap:g} s. ')
        if changed:
            info += 'Connection ID changed during charging. '
        info += f'{events} matching fault event(s). '+assessment
        item.update(first=start.isoformat(), sample=sample, info=info, energy_kwh=energy,
                    gap_seconds=gap, connection_changed=changed, events=events)
        return item

    def parse(self, rows):
        self._read(rows)
        sessions = []
        ordered = sorted(self._meters.items(), key=lambda pair: min(pair[1])[0])
        for i, (key, values) in enumerate(ordered, 1):
            sessions.append(self._session(key, sorted(values), f'MEDCO {i:02}'))
        incidents = []
        for (device, t, error, info), connectors in sorted(self._faults.items()):
            active = any(d == device and
                         any(start <= t and any(t <= stop for stop, _, _ in self._stops[d, tx])
                             for start, _ in self._starts[d, values[0][3]] if
                             0 <= (min(values)[0]-start).total_seconds() <= 60)
                         for (d, tx), values in self._meters.items())
            available = []
            for connector in set(connectors):
                later = [when for when, state in self._status[device, connector]
                         if when > t and state == 'Available']
                if later:
                    available.append(min(later))
            recovery = (max(available) -
                        t).total_seconds() if len(available) == len(set(connectors)) else None
            incidents.append(dict(time=t.isoformat(), kind=info if info in ('Door Open', 'MCCB Fault', 'EmergencyButtonPressed') else 'Faulted',
                                  messages=len(connectors), overlap=active, recovery_seconds=recovery))
        return dict(rows=self._rows, devices=len(self._devices), sessions=sessions, incidents=incidents,
                    transactions=len(ordered), fault_messages=sum(map(len, self._faults.values())),
                    eligible=sum(bool(r['sample']) for r in sessions))

    @classmethod
    def workbook(cls, data, model=None):
        from .windows import add_scores
        from .prediction import load_model
        if model is None:
            model, _ = load_model()
        # Keep each export independent, even if a transaction ID repeats.
        parts = []
        devices = set()
        for number in (1, 2):
            parser = cls()
            part = parser.parse(LogWorkbook.rows(data, number))
            devices.update(parser._devices)
            for row in part['sessions'] + part['incidents']:
                row['sheet'] = number
            for row in part['sessions']:
                row['name'] = f"S{number} / " + row['name']
                if row['sample']:
                    row['sample']['name'] = row['name']
            parts.append(part)
        audit = {k: sum(p[k] for p in parts)
                 for k in ('rows', 'transactions', 'fault_messages', 'eligible')}
        audit['devices'] = len(devices)
        for key in ('sessions', 'incidents'):
            audit[key] = parts[0][key] + parts[1][key]
        return add_scores(audit, model)
