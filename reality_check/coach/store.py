"""Where Vera keeps its small personal log, on the laptop only.

What IS saved: when each episode happened, the context features (time of day, at home, short sleep,
whether the check found anyone), which strategy was suggested, and the user's "did it help?" rating.
Daily entries: sleep hours and whether medication doses were confirmed. The recommender's model.

What is NEVER saved: photos, audio, transcripts, location, or anything the check saw or heard.
The user can delete everything with one call (delete_all), shown in the app's Settings.
"""
import json
import shutil
from pathlib import Path


class Store:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    # ---- episodes ----
    @property
    def _episodes(self):
        return self.folder / "episodes.jsonl"

    def add_episode(self, record):
        with self._episodes.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def episodes(self):
        if not self._episodes.exists():
            return []
        return [json.loads(line) for line in self._episodes.read_text().splitlines() if line.strip()]

    def update_episode(self, episode_id, **fields):
        rows = self.episodes()
        found = None
        for r in rows:
            if r["id"] == episode_id:
                r.update(fields)
                found = r
        if found is not None:
            self._episodes.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return found

    # ---- daily entries (sleep, medication) ----
    @property
    def _days(self):
        return self.folder / "days.json"

    def days(self):
        return json.loads(self._days.read_text()) if self._days.exists() else {}

    def update_day(self, date, **fields):
        days = self.days()
        day = days.setdefault(date, {})
        day.update({k: v for k, v in fields.items() if v is not None})
        self._days.write_text(json.dumps(days, indent=1))
        return day

    # ---- model and toolkit ----
    def load_json(self, name):
        p = self.folder / name
        return json.loads(p.read_text()) if p.exists() else None

    def save_json(self, name, data):
        (self.folder / name).write_text(json.dumps(data))

    def delete_all(self):
        shutil.rmtree(self.folder, ignore_errors=True)
        self.folder.mkdir(parents=True, exist_ok=True)
