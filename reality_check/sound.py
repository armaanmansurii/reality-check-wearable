"""Sound check: is a real person talking nearby? Owned by the audio lead.

The interface is fixed so the rest of the system doesn't change when this is built:

    SoundChecker().check(room_wav_bytes) -> {"answer": "yes" | "no" | "cant_tell" | "tv_or_music",
                                            "reason": str}

Plan from the project doc: Silero VAD finds speech; YAMNet labels the sound (speech vs. TV, music,
doorbell). Until that's built, `PlaceholderSoundChecker` answers "cant_tell" so the app still works
end to end and never gives a false answer about sound.
"""


class PlaceholderSoundChecker:
    def check(self, room_wav_bytes):
        if not room_wav_bytes:
            return {"answer": "cant_tell", "reason": "no room sound was sent"}
        return {"answer": "cant_tell", "reason": "sound check not built yet"}


def load_sound_checker():
    # Audio lead: return your real checker here once it's ready, e.g. `return SileroYamnetChecker()`.
    return PlaceholderSoundChecker()
