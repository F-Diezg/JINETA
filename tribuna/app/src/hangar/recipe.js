// The drone being built, as data (phase 22): its name and its recipe, as the
// `build` section of a drone file has it (jineta/guarnes/build.py), and what can be
// done to it. No React and no numbers of the simulator here: what a recipe weighs
// or does is Python's to say (estribo/hangar.py).
//
// A part that is carried has a name, its ref: "battery", "load0", "load1"...

export const SHELVES = ["top", "bottom"];

const tidy = (v) => Math.round(v * 1e6) / 1e6 + 0; // (+ 0: no "-0")
const clamp = (v, low, high) => Math.min(Math.max(v, low), high);
export const snap = (v, step) => tidy(step > 0 ? Math.round(v / step) * step : v);

const indexOf = (ref) => (/^load\d+$/.test(ref ?? "") ? Number(ref.slice(4)) : -1);

/** What is carried under a ref: { part, shelf, forward, right, ... }, or null. */
export function carried(recipe, ref) {
  if (ref === "battery") return recipe.battery;
  return recipe.loads[indexOf(ref)] ?? null;
}

/** The recipe with some of a carried part's data changed. */
export function changed(recipe, ref, patch) {
  if (ref === "battery") return { ...recipe, battery: { ...recipe.battery, ...patch } };
  const at = indexOf(ref);
  return { ...recipe, loads: recipe.loads.map((l, i) => (i === at ? { ...l, ...patch } : l)) };
}

/** A carried part moved to [forward, right], its middle kept over the plate
 * ([length, width]) and to a grid. */
export function moved(recipe, ref, [forward, right], [length, width], step = 0) {
  return changed(recipe, ref, {
    forward: tidy(clamp(snap(forward, step), -length / 2, length / 2)),
    right: tidy(clamp(snap(right, step), -width / 2, width / 2)),
  });
}

/** Another frame, motor or battery (which stays where the old one was). */
export function chosen(recipe, group, key) {
  if (group === "batteries") return changed(recipe, "battery", { part: key });
  return { ...recipe, [group === "frames" ? "frame" : "pair"]: key };
}

/** Whether a part of the catalogue is in the drone. */
export function has(recipe, group, key) {
  if (group === "batteries") return recipe.battery.part === key;
  if (group === "loads") return recipe.loads.some((load) => load.part === key);
  return recipe[group === "frames" ? "frame" : "pair"] === key;
}

/** One more load, on the top shelf: [recipe, its ref]. A load of one's own takes
 * the catalogue's numbers to start from; they are then its own. */
export function loaded(recipe, { key, name, mass, size }) {
  const own = key === "own" ? { name, mass, size } : {};
  const load = { part: key, ...own, shelf: "top", forward: 0, right: 0 };
  return [{ ...recipe, loads: [...recipe.loads, load] }, `load${recipe.loads.length}`];
}

/** A copy of a load, 2 cm further forward: [recipe, its ref]. */
export function copied(recipe, ref) {
  const load = recipe.loads[indexOf(ref)];
  if (!load) return [recipe, ref];
  const copy = { ...load, forward: tidy(load.forward + 0.02) };
  return [{ ...recipe, loads: [...recipe.loads, copy] }, `load${recipe.loads.length}`];
}

/** Without a load (a battery is changed, not taken away). */
export function unloaded(recipe, ref) {
  const at = indexOf(ref);
  return { ...recipe, loads: recipe.loads.filter((_, i) => i !== at) };
}

/** The parts of a group that have every word written in the filter. */
export function found(parts, filter) {
  const words = filter.toLowerCase().split(/\s+/).filter(Boolean);
  return parts.filter((part) => {
    const text = `${part.name} ${part.facts}`.toLowerCase();
    return words.every((word) => text.includes(word));
  });
}
