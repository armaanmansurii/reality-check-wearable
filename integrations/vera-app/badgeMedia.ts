/**
 * OPTIONAL drop-in for HamzaLovesCoding/Vera: mobile/src/badge/badgeMedia.ts
 *
 * Lets a check-in use the badge's camera and mic instead of the phone's. The badge (badge/vera_ble.py
 * in reality-check-wearable) serves them over Wi-Fi and publishes its address on the Media URL
 * characteristic 7e5a0007-...; the shared BADGE_TOKEN goes in the X-Badge-Token header.
 *
 * Also add to ble.ts (it needs the private `device`):
 *
 *   export const MEDIA_URL_CHAR = '7e5a0007-6c1f-4d6b-9a2e-5b8f3c1d0e01';
 *   export async function readBadgeMediaUrl(): Promise<string | null> {
 *     if (!device) return null;
 *     try {
 *       const ch = await device.readCharacteristicForService(VERA_SERVICE, MEDIA_URL_CHAR);
 *       const url = ch.value ? new TextDecoder().decode(b64StandardDecode(ch.value)) : '';
 *       return url.startsWith('http://') ? url : null;
 *     } catch { return null; }
 *   }
 *
 * Use in checkin.tsx (falls back to the phone when the badge has no media or can't be reached):
 *
 *   const media = await badgeMedia(token);
 *   if (media?.wav) void analyzeAudio(media.wav);      // instead of the phone's rolling buffer
 *   if (media?.jpegB64) void analyzeImage(media.jpegB64);
 *
 * app.json -> ios.infoPlist also needs "NSLocalNetworkUsageDescription" (NSAllowsLocalNetworking is already on).
 * Audio and photo stay in memory only, like the phone path.
 */
import { b64Standard } from '../crypto/e2e';
import { readBadgeMediaUrl } from './ble';

const TIMEOUT_MS = 4000;

async function get(url: string, token: string): Promise<Uint8Array | null> {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), TIMEOUT_MS);
  try {
    const r = await fetch(url, { headers: { 'X-Badge-Token': token }, signal: ctl.signal });
    return r.ok ? new Uint8Array(await r.arrayBuffer()) : null;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/** The last 15 s of badge audio (16 kHz mono WAV) and one camera frame, or null if the badge can't provide them. */
export async function badgeMedia(token: string): Promise<{ wav: Uint8Array | null; jpegB64: string | null } | null> {
  const base = await readBadgeMediaUrl();
  if (!base) return null;
  const [wav, jpeg] = await Promise.all([get(`${base}/room_audio`, token), get(`${base}/frame`, token)]);
  if (!wav && !jpeg) return null;
  return { wav, jpegB64: jpeg ? b64Standard(jpeg) : null };
}
