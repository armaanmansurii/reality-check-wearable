"""Medication reminders with dose confirmation (rule-based; no AI).

The clinician or user sets dose times. When a dose is due the phone shows a reminder; the user taps
"Taken". A dose not confirmed within `grace_minutes` counts as missed for that day, which the insights
model can relate to episodes ("on days a medication dose was missed").
"""
from datetime import datetime, timedelta


class MedSchedule:
    def __init__(self, times=("08:00",), grace_minutes=120):
        self.times = list(times)
        self.grace = timedelta(minutes=grace_minutes)

    def _dose_time(self, date, hhmm):
        h, m = map(int, hhmm.split(":"))
        return datetime(date.year, date.month, date.day, h, m)

    def due(self, now, confirmed):
        """Doses to remind about right now: time has come, not confirmed, not yet past the grace period.
        confirmed: set of "HH:MM" strings confirmed today."""
        return [t for t in self.times
                if t not in confirmed and self._dose_time(now, t) <= now <= self._dose_time(now, t) + self.grace]

    def day_status(self, now, confirmed):
        """True if every dose so far today was confirmed, False if one was missed, None if none due yet."""
        past = [t for t in self.times if now > self._dose_time(now, t) + self.grace]
        if not past:
            return None if not confirmed else True
        return all(t in confirmed for t in past)
