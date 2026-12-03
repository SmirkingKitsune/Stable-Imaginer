import { api } from './api.js';

export const MAIN_SLOTS = ['model', 'diffusion_model', 'uncond_diffusion_model'];
export const fileName = (path) => (path ? path.split(/[\\/]/).pop() : '');
export const isDecoder = (slot) => /vae|tae/.test(slot);

/** A value typed into a path field that is meant as a Hub reference, not a local path:
 * a URL, an hf:// path, or llama.cpp's owner/name:QUANT. Mirrors hub/refs.py. */
export function looksLikeRef(value) {
  const v = value.trim();
  if (/^(https?:\/\/|hf:\/\/)/.test(v) || /^(www\.)?(huggingface\.co|hf\.co)\//.test(v)) return true;
  return /^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*:[\w.-]+$/.test(v);
}

/** A Hub source as a button says it: its file (or folder) when it names one, else its repo. */
export function sourceLabel(ref) {
  const [path, quant] = ref.replace(/^hf:\/\//, '').split(':');
  const parts = path.split('/');
  return parts.length > 2 ? `${parts[0]}/…/${parts[parts.length - 1]}` : quant ? `${parts[1]}:${quant}` : path;
}

/** A Hub reference's repo, quant and path within the repo (mirrors hub/refs.py loosely). */
export function refParts(ref) {
  let v = ref.trim().replace(/^hf:\/\//, '').replace(/^https?:\/\/(www\.)?(huggingface\.co|hf\.co)\//, '').replace(/^models\//, '');
  const parts = v.split('/');
  let quant = null;
  if (parts[1]?.includes(':')) [parts[1], quant] = parts[1].split(':');
  let path = parts.slice(2);
  if (['resolve', 'blob', 'tree'].includes(path[0])) path = path.slice(2);
  v = parts.slice(0, 2).join('/');
  return { repo: v, quant, path: path.join('/') };
}

/** The variant of a repo a reference names: by its path, else by its quant. */
function variantFor(r, ref) {
  const { quant, path } = refParts(ref);
  return r.variants.find((v) => path && (v.id === path || v.files?.some((f) => f.path === path)))
    ?? r.variants.find((v) => path && v.id.startsWith(`${path}/`))
    ?? r.variants.find((v) => quant && v.quant && v.quant.toLowerCase() === quant.toLowerCase())
    ?? null;
}

/** What a reference downloads, matched to a card's slot when the card is given. */
export async function hubPick(ref, { model = null, slot = null } = {}) {
  const r = await api.hubRepo(ref, null, model);
  let v = null;
  if (model && slot) {
    const role = r.roles.find((x) => x.key === slot);
    const id = role?.suggested ?? role?.candidates?.[0];
    v = r.variants.find((x) => x.id === id) ?? null;
  }
  v ??= variantFor(r, ref);
  return v && { repo: r.id, sha: r.sha ?? null, variant: v.id, name: v.name, size_bytes: v.size_bytes ?? null, local: v.local?.path ?? null };
}

/** What a family must have, as units: a required slot alone, or a group ("vae or tae"). */
export function needUnits(slots, groups, main = null) {
  const grouped = new Set(groups.flat());
  const out = [];
  for (const c of slots) if ((c.required || (c.slot ?? c.id) === main) && !grouped.has(c.slot ?? c.id)) out.push([c]);
  for (const g of groups) {
    const unit = slots.filter((c) => g.includes(c.slot ?? c.id));
    if (unit.length) out.push(unit);
  }
  return out;
}

/** Files already here that can fill any of these slots, its kin's first: cards of the same
 * family group (FLUX.1 dev and schnell share their encoders and VAE). */
export function onDisk(lib, slots, { except = null, family = null } = {}) {
  if (slots.some((s) => MAIN_SLOTS.includes(s))) return [];
  const cards = new Map((lib?.items ?? []).map((i) => [i.id, i]));
  const fams = new Map((lib?.families ?? []).map((f) => [f.id, f]));
  // Kin share the file a slot holds: the same family, or one of its group that labels the
  // slot alike. Qwen-Image's text encoder ("Qwen 2.5 VL 7B") is not Qwen-Image-2.1's.
  const kin = (other, slot) => {
    if (other == null || family == null) return false;
    if (other === family) return true;
    const a = fams.get(other);
    const b = fams.get(family);
    if (a?.group == null || a.group !== b?.group) return false;
    const key = slot === 'llm_vision' ? 'llm' : slot; // a vision projector goes with its encoder
    const la = a.slot_labels?.[key];
    const lb = b.slot_labels?.[key];
    return la != null && la === lb;
  };
  return (lib?.components ?? [])
    .filter((s) => s.exists && s.path !== except && s.slots.some((x) => slots.includes(x)))
    .map((s) => {
      const slot = slots.find((x) => s.slots.includes(x));
      return {
        ...s,
        slot,
        names: s.cards.map((id) => cards.get(id)?.name ?? id),
        same: s.cards.some((id) => kin(cards.get(id)?.family, slot)),
      };
    })
    .sort((a, b) => (b.same - a.same) || (b.cards.length - a.cards.length));
}
