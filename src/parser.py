"""Parse the public JSON text format. Excel imports use medco.py."""
import json
from collections import Counter
from datetime import datetime
from . import ROOT
from .entities import OcppMessage


def time_of(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


class SessionParser:
    """The challenge logs reuse transaction numbers. Separate each new start."""

    def __init__(self):
        self._pending = {}
        self._active = {}
        self._connector = {}

    def parse(self, path):
        with open(path, encoding='utf8') as f:
            for line in f:
                if ' : [' not in line:
                    continue
                charger, raw = line.split(' : ', 1)
                msg = json.loads(raw)
                request = (charger, msg[1])
                if msg[0] == 3 and request in self._pending:
                    start = self._pending.pop(request)
                    if 'transactionId' in msg[2]:
                        key = (charger, msg[2]['transactionId'])
                        self._active[key] = [start]
                        self._connector[charger, start.payload['connectorId']] = key
                if msg[0] != 2:
                    continue
                kind, p = msg[2:]
                key = (charger, p.get('transactionId'))
                if kind == 'StartTransaction':
                    self._pending[request] = OcppMessage(time_of(p['timestamp']), kind, p)
                elif kind == 'StatusNotification':
                    key = self._connector.get((charger, p['connectorId']))
                    if key in self._active and 'timestamp' in p:
                        self._active[key].append(OcppMessage(time_of(p['timestamp']), kind, p))
                elif kind == 'MeterValues' and key in self._active:
                    for v in p['meterValue']:
                        self._active[key].append(OcppMessage(time_of(v['timestamp']), kind, v))
                elif kind == 'StopTransaction' and key in self._active:
                    messages = self._active.pop(key)
                    messages.append(OcppMessage(time_of(p['timestamp']), kind, p))
                    yield charger, sorted(messages, key=lambda m: m.time)


def summarize(charger, messages):
    start = messages[0]
    end = next(m for m in messages if m.event == 'StopTransaction')
    if start.event != 'StartTransaction' or end.event != 'StopTransaction':
        return
    status = 'Unknown'
    minutes = {}
    for m in messages:
        minute = int((m.time-start.time).total_seconds()//60)
        if m.event == 'StatusNotification':
            status = m.payload['status']
        if m.event != 'MeterValues':
            continue
        readings = {v.get('measurand'): v for v in m.payload['sampledValue']}
        energy = readings.get('Energy.Active.Import.Register')
        power = readings.get('Power.Active.Import')
        if energy and power:
            wh = float(energy['value']) * (1000 if energy.get('unit') == 'kWh' else 1)
            kw = float(power['value']) / (1000 if power.get('unit') == 'W' else 1)
            # Keep the last measurement in each one-minute interval.
            minutes[minute] = [status, round(wh, 2), round(kw, 3)]
    length = int((end.time-start.time).total_seconds()//60)
    if length < 0 or length > 1440:
        return
    return dict(charger=charger, start=start.time.isoformat(), duration=length, seconds=round((end.time-start.time).total_seconds(), 3),
                reason=end.payload.get('reason', 'Unknown'),
                net_wh=end.payload['meterStop']-start.payload['meterStart'],
                minutes=[minutes.get(i) for i in range(length)])


def extract(paths):
    sessions = {}
    for path in paths:
        for charger, msgs in SessionParser().parse(path):
            s = summarize(charger, msgs)
            if s:
                sessions[s['charger'], s['start']] = s
    print(len(sessions), Counter(s['reason'] for s in sessions.values()))
    good = [s for s in sessions.values() if s['duration'] >= 5]
    print('5+ min', len(good), Counter(s['charger'] for s in good))
    print('readings', Counter(v[0] if v else '-' for s in good for v in s['minutes']))
    (ROOT/'data/processed/sessions.json').write_text(json.dumps(list(sessions.values())))
