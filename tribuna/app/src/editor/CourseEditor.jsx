// The course editor's screen (phase 21): the 3D scene (EditorScene.jsx) under its
// panels: the palette, what is selected, and what the simulator says of the
// course. The keys act like the buttons.

import {
  ActionIcon,
  Alert,
  Button,
  Group,
  Loader,
  Menu,
  NumberInput,
  ScrollArea,
  Select,
  Slider,
  Stack,
  Text,
  TextInput,
  Tooltip,
} from "@mantine/core";
import {
  IconArrowBackUp,
  IconArrowDown,
  IconArrowForwardUp,
  IconArrowUp,
  IconChevronDown,
  IconCircle,
  IconCompass,
  IconCopy,
  IconCube,
  IconFocus2,
  IconGridDots,
  IconMap2,
  IconPlayerPlay,
  IconPlayerStop,
  IconRotate2,
  IconRotateClockwise2,
  IconTrash,
  IconWaveSine,
} from "@tabler/icons-react";
import { useEffect, useState } from "react";

import { useStore } from "../store.js";
import {
  EMPTY,
  PARTS,
  heightOf,
  heights,
  margin,
  movedPart,
  nameOf,
  partOf,
  placeOf,
  problem,
  raisedPart,
  same,
  turnedPart,
} from "./course.js";
import EditorScene from "./EditorScene.jsx";
import {
  SNAPS,
  TURN,
  actions,
  alter,
  commit,
  connect,
  drawn,
  editor,
  fetchDrone,
  open,
  randomText,
  textNow,
  textOf,
} from "./editor.js";

// The space the panels take round the scene [px].
const FREE = { left: 158, right: 268, top: 62, bottom: 76 };

export const KEYS =
  "Click a part of the palette and then the floor (Shift: keep placing), or drag it there · " +
  "Drag a part to move it, its arrows to raise it, the ball on its ring to turn it (Alt: without the grid) · " +
  "Q and E turn · W and S raise and lower · arrows move · Ctrl+D copies · Delete removes · " +
  "Ctrl+Z and Ctrl+Y undo and redo · Ctrl+S saves · 1 to 9 pick a part · Esc lets go · " +
  "T from above · R the whole room · Space flies the teacher. " +
  "Drag the empty room to orbit, with the right button to pan, scroll to zoom.";

// ---- the palette ---------------------------------------------------------------------

const PICTURES = {
  square: <rect x="6" y="8" width="28" height="24" />,
  round: <circle cx="20" cy="20" r="13" />,
  small: <rect x="11" y="12" width="18" height="16" />,
  wide: <rect x="3" y="11" width="34" height="18" />,
  crate: <path d="M20 6 33 13V27L20 34 7 27V13ZM7 13 20 20 33 13M20 20V34" />,
  column: <path d="M14 8V32a6 3 0 0 0 12 0V8a6 3 0 0 0-12 0a6 3 0 0 0 12 0" />,
  barrel: <path d="M11 13V28a9 4 0 0 0 18 0V13a9 4 0 0 0-18 0a9 4 0 0 0 18 0" />,
  wall: <path d="M6 12 34 5V29L6 36Z" />,
  fence: <path d="M6 24 34 17V27L6 34Z" />,
  beam: <path d="M5 15 33 8V13L5 20ZM33 8 36 10V15L33 13" />,
};

function Palette({ placing }) {
  const tile = (part, k) => (
    <button
      key={part.id}
      type="button"
      className={`tile ${part.kind}`}
      data-on={placing?.id === part.id || undefined}
      title={k < 9 ? `${part.name} (${k + 1})` : part.name}
      onPointerDown={(event) => {
        event.preventDefault();
        actions.pick(placing?.id === part.id ? null : part.id, true);
      }}
      onPointerUp={() => {
        const now = editor.get().placing;
        if (now) editor.set({ placing: { ...now, held: false } }); // a click: in hand
      }}
      onKeyDown={(event) => event.key === "Enter" && actions.pick(part.id)}
    >
      <svg viewBox="0 0 40 40" aria-hidden="true">
        {PICTURES[part.id]}
      </svg>
      {part.name}
    </button>
  );
  return (
    <aside className="panel palette" aria-label="Parts">
      <ScrollArea h="100%" type="auto" scrollbarSize={6}>
        <div className="eyebrow">GATES</div>
        <div className="tiles">
          {PARTS.map((p, k) => p.kind === "gate" && tile(p, k))}
        </div>
        <div className="eyebrow">OBSTACLES</div>
        <div className="tiles">
          {PARTS.map((p, k) => p.kind === "obstacle" && tile(p, k))}
        </div>
      </ScrollArea>
    </aside>
  );
}

// ---- what is selected -------------------------------------------------------------------

/** A number with its slider: the slider shows it live, one step when let go; what
 * is typed counts on Enter or on leaving the field. */
function Field({ label, unit = "m", value, min, max, step = 0.05, set }) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  const keep = () => {
    const number = Number(draft);
    if (draft === "" || !Number.isFinite(number)) return setDraft(value);
    if (number !== value) set(Math.min(Math.max(number, min), max), false);
  };
  return (
    <div className="field">
      <Text size="xs" c="gray.4">
        {label}
      </Text>
      <NumberInput
        size="xs"
        aria-label={label}
        value={draft}
        onChange={setDraft}
        onBlur={keep}
        onKeyDown={(event) => event.key === "Enter" && keep()}
        suffix={unit === "°" ? "°" : ` ${unit}`}
        decimalScale={4}
        hideControls
      />
      <Slider
        className="slider"
        size="xs"
        label={null}
        thumbLabel={label}
        min={min}
        max={Math.max(max, min + step)}
        step={step}
        value={Math.min(Math.max(value, min), max)}
        onChange={(v) => set(v, true)}
        onChangeEnd={(v) => set(v, false)}
      />
    </div>
  );
}

function PartFields({ course, part, selected }) {
  const room = course.room.size;
  const [x, y] = placeOf(part);
  const m = margin(part);
  const put = (change) => (v, live) => alter((p, c) => change(p, v, c.room.size), live);
  // A part keeps its place on the floor (its bottom, a gate its centre) as it grows.
  const size = (key) =>
    put((p, v, r) => {
      const height = heightOf(p);
      return raisedPart(movedPart({ ...p, [key]: v }, placeOf(p), r), height, r);
    });
  const side = (k) =>
    put((p, v, r) => {
      const height = heightOf(p);
      return raisedPart({ ...p, size: p.size.map((s, i) => (i === k ? v : s)) }, height, r);
    });
  const [low, high] = heights(part);
  return (
    <>
      <Field label="North" value={x} min={m} max={room[0] - m} set={put((p, v, r) => movedPart(p, [v, placeOf(p)[1]], r))} />
      <Field label="East" value={y} min={m} max={room[1] - m} set={put((p, v, r) => movedPart(p, [placeOf(p)[0], v], r))} />
      {!part.position && (
        <Field
          label={part.thickness ? "Centre height" : "Above the floor"}
          value={heightOf(part)}
          min={m}
          max={part.thickness ? room[2] - m : room[2] - (high - low)}
          set={put((p, v, r) => raisedPart(p, v, r))}
        />
      )}
      {part.yaw_deg !== undefined && (
        <Field label="Heading" unit="°" value={part.yaw_deg} min={-180} max={180} step={5} set={put((p, v) => turnedPart(p, v))} />
      )}
      {part.width !== undefined && (
        <Field label="Width" value={part.width} min={0.5} max={5} set={size("width")} />
      )}
      {part.radius !== undefined && (
        <Field label="Radius" value={part.radius} min={part.thickness ? 0.3 : 0.05} max={2.5} set={size("radius")} />
      )}
      {part.size && (
        <>
          <Field label="Length" value={part.size[0]} min={0.05} max={room[0]} set={side(0)} />
          <Field label="Width" value={part.size[1]} min={0.05} max={room[1]} set={side(1)} />
          <Field label="Height" value={part.size[2]} min={0.05} max={room[2]} set={side(2)} />
        </>
      )}
      {part.height !== undefined && (
        <Field label="Height" value={part.height} min={part.thickness ? 0.5 : 0.05} max={room[2]} set={size("height")} />
      )}
      {part.thickness !== undefined && (
        <Field label="Frame" value={part.thickness} min={0.02} max={0.3} step={0.01} set={size("thickness")} />
      )}
      <Group gap={6} mt="sm" grow>
        {selected.kind === "gate" && (
          <Tooltip label="Face away from the gate before it">
            <Button size="xs" variant="default" onClick={actions.face} aria-label="Straighten">
              <IconCompass size={16} />
            </Button>
          </Tooltip>
        )}
        {selected.kind !== "start" && (
          <>
            <Tooltip label="Copy (Ctrl+D)">
              <Button size="xs" variant="default" onClick={actions.duplicate} aria-label="Copy">
                <IconCopy size={16} />
              </Button>
            </Tooltip>
            <Tooltip label="Remove (Delete)">
              <Button size="xs" variant="default" c="red.4" onClick={actions.remove} aria-label="Remove">
                <IconTrash size={16} />
              </Button>
            </Tooltip>
          </>
        )}
      </Group>
    </>
  );
}

function RoomFields({ course }) {
  const change = (next, live) =>
    live ? undefined : commit({ ...editor.get().h.now, ...next }, null);
  const side = (k) => (v, live) =>
    change({ room: { size: course.room.size.map((s, i) => (i === k ? v : s)) } }, live);
  return (
    <>
      <Field label="Length (North)" value={course.room.size[0]} min={3} max={40} step={0.5} set={side(0)} />
      <Field label="Width (East)" value={course.room.size[1]} min={3} max={40} step={0.5} set={side(1)} />
      <Field label="Height" value={course.room.size[2]} min={2} max={12} step={0.25} set={side(2)} />
      <Field label="Time limit" unit="s" value={course.time_limit} min={5} max={120} step={5} set={(v, live) => change({ time_limit: v }, live)} />
    </>
  );
}

function Inspector({ course, selected }) {
  const part = partOf(course, selected);
  const row = (ref) => (
    <div className="row" key={`${ref.kind}${ref.index}`} data-on={same(ref, selected) || undefined}>
      <button type="button" onClick={() => actions.select(ref)}>
        {ref.kind === "gate" ? (
          <IconCircle size={14} color="#ff9f1c" />
        ) : (
          <IconCube size={14} color={ref.kind === "start" ? "#e8edf5" : "#6f8fb8"} />
        )}
        {nameOf(course, ref)}
      </button>
      {ref.kind === "gate" && (
        <>
          <ActionIcon size="xs" variant="subtle" color="gray" aria-label={`Fly gate ${ref.index + 1} earlier`} disabled={ref.index === 0} onClick={() => actions.order(ref.index, -1)}>
            <IconArrowUp size={12} />
          </ActionIcon>
          <ActionIcon size="xs" variant="subtle" color="gray" aria-label={`Fly gate ${ref.index + 1} later`} disabled={ref.index === course.gates.length - 1} onClick={() => actions.order(ref.index, 1)}>
            <IconArrowDown size={12} />
          </ActionIcon>
        </>
      )}
    </div>
  );
  return (
    <aside className="panel inspector" aria-label="Selection">
      <ScrollArea h="100%" type="auto" scrollbarSize={6}>
        <div className="eyebrow">{nameOf(course, part ? selected : null).toUpperCase()}</div>
        {part ? (
          <PartFields course={course} part={part} selected={selected} />
        ) : (
          <RoomFields course={course} />
        )}
        <div className="eyebrow">ORDER OF FLIGHT</div>
        {row({ kind: "start", index: 0 })}
        {course.gates.map((_, index) => row({ kind: "gate", index }))}
        {course.obstacles.length > 0 && <div className="eyebrow">OBSTACLES</div>}
        {course.obstacles.map((_, index) => row({ kind: "obstacle", index }))}
      </ScrollArea>
    </aside>
  );
}

// ---- what the simulator says ---------------------------------------------------------------

/** "15 of 16 finish and stop · 5.50 to 6.80 s", of the laps flown. */
export function flightWords(laps) {
  const times = laps.filter((lap) => lap.status === "finished").map((lap) => lap.lap_time);
  const words = `${times.length} of ${laps.length} drones finish and stop`;
  if (!times.length) return words;
  return `${words} · ${Math.min(...times).toFixed(2)} to ${Math.max(...times).toFixed(2)} s`;
}

function Status({ state, course, act }) {
  const { verdict, pace, flight, flying } = state;
  const problems = verdict?.problems ?? [];
  const ready = verdict && !problems.length;
  return (
    <footer className="panel status" data-ready={ready || undefined}>
      <div className="words" role="status">
        {!verdict && <Text size="sm" c="dimmed">Checking…</Text>}
        {ready && (
          <Text size="sm" c={flight ? undefined : "green.4"} lineClamp={2}>
            {flying
              ? `The teacher is flying 16 ${verdict.drone} drones…`
              : flight
                ? flightWords(flight.laps)
                : `Ready to fly${pace && !pace.startsWith("refused") ? ` · ${pace}` : ""}`}
          </Text>
        )}
        {problems.length > 0 && (
          <ScrollArea.Autosize mah={48} type="auto">
            {problems.map((text) => {
              const { refs, words } = problem(course, text);
              return (
                <button type="button" className="problem" key={text} onClick={() => refs[0] && actions.select(refs[0])}>
                  {words}
                </button>
              );
            })}
          </ScrollArea.Autosize>
        )}
      </div>
      <Tooltip label="The drone the course is checked with: choose another">
        <Button size="xs" variant="subtle" color="gray" onClick={() => act("open-drone")}>
          {verdict?.drone ?? "Drone"}
        </Button>
      </Tooltip>
      {flight ? (
        <Button variant="default" leftSection={<IconPlayerStop size={16} />} onClick={actions.land}>
          Stop
        </Button>
      ) : (
        <Button disabled={!ready || flying} leftSection={flying ? <Loader size={14} /> : <IconPlayerPlay size={16} />} onClick={actions.fly}>
          Fly
        </Button>
      )}
      <Button variant="default" leftSection={<IconWaveSine size={16} />} onClick={() => act("Training")}>
        Train
      </Button>
    </footer>
  );
}

// ---- the screen ------------------------------------------------------------------------------

function Icon({ label, children, ...props }) {
  return (
    <Tooltip label={label}>
      <ActionIcon size="lg" variant="default" aria-label={label} {...props}>
        {children}
      </ActionIcon>
    </Tooltip>
  );
}

const LETTERS = {
  q: () => actions.turn(-TURN),
  e: () => actions.turn(TURN),
  w: () => actions.raise(1),
  s: () => actions.raise(-1),
  t: () => actions.view(true),
  r: () => actions.view(),
  " ": () => (editor.get().flight ? actions.land() : actions.fly()),
  Delete: actions.remove,
  Backspace: actions.remove,
  Escape: actions.cancel,
};
const ARROWS = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] };

/** What a key does (null: nothing here). */
function onKey(event, save) {
  if (event.target?.closest?.("input, textarea, [role=dialog], [role=menu], [role=slider]")) return null;
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  if (event.ctrlKey || event.metaKey) {
    if (key === "z") return event.shiftKey ? actions.redo : actions.undo;
    return { y: actions.redo, d: actions.duplicate, s: save }[key] ?? null;
  }
  if (event.altKey) return null;
  if (ARROWS[key]) {
    const [right, up] = ARROWS[key];
    const [n, e] = window.pista?.right() ?? [1, 0];
    // Up on the screen, seen from above: the right turned a quarter to the left.
    return () => actions.nudge(n * right + e * up, e * right - n * up);
  }
  if (/^[1-9]$/.test(key)) return () => actions.pick(PARTS[key - 1]?.id ?? null);
  return LETTERS[key] ?? null;
}

export default function CourseEditor({ state: app, act, setState }) {
  const state = useStore(editor, (s) => s);
  const doc = app.documents?.course;
  const drone = app.documents?.drone;

  useEffect(() => {
    connect((text, dirty) => {
      act("dirty-course", dirty);
      setState((old) => {
        const course = old.documents.course;
        return {
          ...old,
          inspection: null,
          documents: {
            ...old.documents,
            course: { ...course, text, dirty, original: course.original ?? course.text },
          },
        };
      });
    });
  });
  useEffect(() => {
    if (doc) open(doc);
    // The drone too: another one asks for the judgement again.
  }, [doc?.text, doc?.path, doc?.dirty, drone?.text, drone?.path]);
  useEffect(() => {
    if (drone) fetchDrone();
  }, [drone?.text, drone?.path]);

  const save = async () => act("save-course", await textNow());
  useEffect(() => {
    const key = (event) => {
      if (!editor.get().h) return;
      const what = onKey(event, save);
      if (!what) return;
      event.preventDefault();
      document.activeElement?.blur?.(); // Space would press the button used last
      what();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });

  if (!doc) return null;
  if (state.broken) {
    return (
      <Alert m="xl" color="red" title={`${doc.name} cannot be drawn`}>
        <Text style={{ whiteSpace: "pre-wrap" }}>{state.broken}</Text>
        <Group mt="md">
          <Button onClick={() => act("Builder")}>Correct it in Builder</Button>
          <Button variant="default" onClick={() => act("open-course")}>Open another</Button>
        </Group>
      </Alert>
    );
  }
  if (!state.h) return <Loader m="xl" />;
  const course = drawn(state);
  const start = async (text) => act("new-course", await text);
  return (
    <div className="editor">
      <div className="stage" data-placing={state.placing ? true : undefined}>
        <EditorScene free={FREE} />
      </div>
      <header className="panel bar">
        <TextInput
          key={`${doc.path}${course.name}`}
          size="sm"
          className="name"
          aria-label="Course name"
          defaultValue={course.name}
          onBlur={(event) => {
            const name = event.target.value.trim();
            if (name) commit({ ...editor.get().h.now, name });
            else event.target.value = course.name;
          }}
          onKeyDown={(event) => event.key === "Enter" && event.target.blur()}
        />
        <Menu>
          <Menu.Target>
            <Button variant="default" rightSection={<IconChevronDown size={14} />}>New</Button>
          </Menu.Target>
          <Menu.Dropdown>
            <Menu.Item onClick={() => start(textOf(EMPTY))}>Empty room</Menu.Item>
            <Menu.Item onClick={() => start(randomText())}>Random course</Menu.Item>
            <Menu.Item onClick={() => act("new-course")}>Copy of the first course</Menu.Item>
          </Menu.Dropdown>
        </Menu>
        <Button variant="default" onClick={() => act("open-course")}>Open</Button>
        <Button onClick={save} title={doc.path}>{doc.sample ? "Save a copy" : "Save"}{doc.dirty ? " *" : ""}</Button>
        <Icon label="Undo (Ctrl+Z)" disabled={!state.h.past.length} onClick={actions.undo}><IconArrowBackUp size={18} /></Icon>
        <Icon label="Redo (Ctrl+Y)" disabled={!state.h.future.length} onClick={actions.redo}><IconArrowForwardUp size={18} /></Icon>
        <Icon className="wide" label="Turn left (Q)" disabled={!state.selected && !state.placing} onClick={() => actions.turn(-TURN)}><IconRotate2 size={18} /></Icon>
        <Icon className="wide" label="Turn right (E)" disabled={!state.selected && !state.placing} onClick={() => actions.turn(TURN)}><IconRotateClockwise2 size={18} /></Icon>
        <Icon label="From above (T)" onClick={() => actions.view(true)}><IconMap2 size={18} /></Icon>
        <Icon label="The whole room (R)" onClick={() => actions.view()}><IconFocus2 size={18} /></Icon>
        <Select
          w={104}
          aria-label="Grid"
          leftSection={<IconGridDots size={16} />}
          allowDeselect={false}
          data={SNAPS.map((s) => ({ value: String(s), label: s ? `${s} m` : "Free" }))}
          value={String(state.grid)}
          onChange={(v) => actions.grid(Number(v))}
        />
        <Button variant="subtle" color="gray" px={8} onClick={() => act("Course keys")}>Keys</Button>
      </header>
      <Palette placing={state.placing} />
      <Inspector course={course} selected={state.selected} />
      <Status state={state} course={course} act={act} />
      {state.placing && (
        <Text className="hint" size="sm">Click the floor to place it · Q and E turn it · Esc lets it go</Text>
      )}
      {state.notice && (
        <Alert className="hint" color="red" withCloseButton onClose={actions.quiet}>{state.notice}</Alert>
      )}
    </div>
  );
}
