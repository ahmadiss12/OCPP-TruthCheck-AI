# Project team: Ahmad Ismail and Omar Beainy
"""Explicitly separate exercise labels from observations in field logs."""


class SessionLabeler:
    @staticmethod
    def simulated(kind):
        recovered = {'pause', 'recovery', 'brief loss', 'recovered freeze'}
        return int(kind not in recovered)

    @staticmethod
    def assess(reason, energy, faults, changed):
        # These are review notes, never training labels.
        if faults:
            return 'Review fault timing and stop commands. Causality is unknown.'
        if reason == 'Local' and energy > 0 and not changed:
            return 'Consistent with a routine local stop. Completion is unverified.'
        return 'Review required. The stop cause is not confirmed.'
