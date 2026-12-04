"""The coping toolkit: the ONLY strategies Vera may suggest. A clinician turns each one on or off.

Strategies come from CBT for psychosis (CBTp) coping lists, e.g. the BeST Center "Coping Strategies for
Hallucinations" list (humming, music, phoning a support person, reminding yourself others can't hear the
voice) and postponement. Each needs clinician approval for each user before Vera can suggest it.

`needs` says when a strategy can be used right now:
  earbuds    the user has earbuds in (music)
  no_one     the check did NOT detect anyone nearby or anyone else talking (reminder is only true then)
  check_shown the user has chosen to see the check's answer (it's off by default), so a strategy may refer to it
  daytime    not between 10 p.m. and 7 a.m. (postponing to a later time, texting someone)
"""
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path


@dataclass
class Strategy:
    id: str
    title: str
    say: str                       # what the phone shows (and speaks, if voice is on)
    needs: list = field(default_factory=list)
    approved: bool = True          # the clinician's switch
    confirm_before_acting: bool = False   # e.g. texting someone: the user must tap "Send" themselves


DEFAULT_TOOLKIT = [
    Strategy("breathe_more", "Keep breathing", "Keep breathing with the badge for two more minutes."),
    Strategy("hum", "Hum a song", "Try humming your favorite song for one minute."),
    Strategy("grounding", "Grounding", "Let's find five things you can see and three things you can hear."),
    Strategy("music", "Calming playlist", "Starting your calming playlist.", needs=["earbuds"]),
    Strategy("reach_out", "Reach out", "Want to text your support person?", needs=["daytime"],
             confirm_before_acting=True),
    Strategy("postpone", "Postpone the voices", "Tell the voices you'll listen at 6 p.m., not now. "
             "I'll remind you at 6.", needs=["daytime"]),
    Strategy("check_reminder", "Reminder from the check", "The check didn't detect anyone else talking. "
             "You can let this pass.", needs=["no_one", "check_shown"]),
]


class Toolkit:
    def __init__(self, strategies=None):
        # copies, so a clinician's switch never changes the built-in defaults (or another user's toolkit)
        self.strategies = {s.id: replace(s, needs=list(s.needs)) for s in (strategies or DEFAULT_TOOLKIT)}

    @property
    def ids(self):
        return list(self.strategies)

    def allowed(self, situation):
        """Approved strategies usable right now. situation: {"earbuds": bool, "no_one": bool, "daytime": bool}"""
        return [s.id for s in self.strategies.values()
                if s.approved and all(situation.get(n, False) for n in s.needs)]

    def set_approved(self, strategy_id, approved):
        self.strategies[strategy_id].approved = bool(approved)

    def to_list(self):
        return [asdict(s) for s in self.strategies.values()]

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_list(), indent=2))

    @classmethod
    def load(cls, path):
        p = Path(path)
        if not p.exists():
            return cls()
        return cls([Strategy(**s) for s in json.loads(p.read_text())])
