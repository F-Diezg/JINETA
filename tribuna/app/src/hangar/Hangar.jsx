// The hangar's screen (phase 22): a drone put together from parts, in 3D
// (HangarScene.jsx) under its panels: the parts there are, what is selected, what
// the drone weighs and can do, and what is wrong with it.

import {
  Alert,
  Button,
  Group,
  Loader,
  Menu,
  ScrollArea,
  SegmentedControl,
  Select,
  Text,
  TextInput,
  Title,
  Tooltip,
} from "@mantine/core";
import {
  IconArrowBackUp,
  IconArrowForwardUp,
  IconArrowsVertical,
  IconChevronDown,
  IconCopy,
  IconFocus2,
  IconGridDots,
  IconMap2,
  IconPlayerPlay,
  IconTrash,
  IconWaveSine,
} from "@tabler/icons-react";
import { useEffect, useState } from "react";

import { Field, Icon } from "../editor/widgets.jsx";
import { useStore } from "../store.js";
import HangarScene from "./HangarScene.jsx";
import {
  GRIDS,
  actions,
  alter,
  connect,
  drawn,
  fetchParts,
  hangar,
  moveTo,
  open,
  textNow,
  textOf,
} from "./hangar.js";
import { carried, changed, found, has } from "./recipe.js";

// The space the panels take round the scene [px].
const FREE = { left: 236, right: 300, top: 62, bottom: 56 };

export const HANGAR_KEYS =
  "Click a part of the list to put it on the drone (a load: one more) · " +
  "Drag the battery or a load over its shelf (Alt: without the grid) · arrows move it · " +
  "F to the other shelf · Ctrl+D copies a load · Delete removes it · " +
  "Ctrl+Z and Ctrl+Y undo and redo · Ctrl+S saves · Esc lets go · " +
  "T from above · R the whole drone. " +
  "Drag the empty floor to orbit, with the right button to pan, scroll to zoom.";

// ---- the parts there are -------------------------------------------------------------

const GROUPS = [
  ["frames", "Frame"],
  ["pairs", "Motor and propeller"],
  ["batteries", "Battery"],
  ["loads", "Load"],
];

function Shop({ parts, recipe, suits }) {
  const [filter, setFilter] = useState("");
  return (
    <aside className="panel palette" aria-label="Parts">
      <ScrollArea h="100%" type="auto" scrollbarSize={6}>
        <TextInput
          mt={10}
          mr={10}
          placeholder="Filter: 6S, 10 in…"
          aria-label="Filter the parts"
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
        />
        {GROUPS.map(([group, title]) => (
          <div key={group} role="group" aria-label={title}>
            <div className="group">{title}</div>
            {found(parts[group], filter).map((part) => (
              <button
                key={part.key}
                type="button"
                className="item"
                data-on={has(recipe, group, part.key) || undefined}
                data-dim={(suits?.[group] && !suits[group].includes(part.key)) || undefined}
                title={part.source}
                onClick={() => actions.choose(group, part)}
              >
                {part.name}
                <span>{part.facts}</span>
              </button>
            ))}
          </div>
        ))}
      </ScrollArea>
    </aside>
  );
}

// ---- what is selected ------------------------------------------------------------------

const mm = (v) => Math.round(v * 1e4) / 10;

function Carried({ part, selected, verdict, grid }) {
  const [length, width] = verdict.plate;
  const own = part.part === "own";
  const put = (patch) => (v, live) => alter((r, ref) => changed(r, ref, patch(v)), live);
  const size = (k) => put((v) => ({ size: part.size.map((s, i) => (i === k ? v / 1000 : s)) }));
  return (
    <>
      {own && (
        <TextInput
          key={selected + part.name}
          mr={10}
          mb={6}
          aria-label="Load name"
          defaultValue={part.name}
          onBlur={(event) => {
            const name = event.target.value.trim();
            if (name && name !== part.name) put((v) => ({ name: v }))(name, false);
            else event.target.value = part.name;
          }}
          onKeyDown={(event) => event.key === "Enter" && event.target.blur()}
        />
      )}
      <SegmentedControl
        fullWidth
        mr={10}
        mb={8}
        aria-label="Shelf"
        data={[
          { value: "top", label: "On top" },
          { value: "bottom", label: "Underneath" },
        ]}
        value={part.shelf}
        onChange={(shelf) => put((v) => ({ shelf: v }))(shelf, false)}
      />
      <Field label="Forward" unit="mm" value={mm(part.forward)} min={mm(-length / 2)} max={mm(length / 2)} step={grid || 1}
        set={(v, live) => moveTo([v / 1000, part.right], live, true)} />
      <Field label="Right" unit="mm" value={mm(part.right)} min={mm(-width / 2)} max={mm(width / 2)} step={grid || 1}
        set={(v, live) => moveTo([part.forward, v / 1000], live, true)} />
      {own && (
        <>
          <Field label="Weight" unit="g" value={mm(part.mass)} min={1} max={3000} step={5} set={put((v) => ({ mass: v / 1000 }))} />
          <Field label="Length" unit="mm" value={mm(part.size[0])} min={5} max={300} step={5} set={size(0)} />
          <Field label="Width" unit="mm" value={mm(part.size[1])} min={5} max={300} step={5} set={size(1)} />
          <Field label="Height" unit="mm" value={mm(part.size[2])} min={5} max={200} step={5} set={size(2)} />
        </>
      )}
      <Group gap={6} mt="xs" mb={4} grow>
        <Tooltip label="To the other shelf (F)">
          <Button variant="default" onClick={actions.flip} aria-label="Other shelf">
            <IconArrowsVertical size={16} />
          </Button>
        </Tooltip>
        {selected !== "battery" && (
          <>
            <Tooltip label="Copy (Ctrl+D)">
              <Button variant="default" onClick={actions.duplicate} aria-label="Copy">
                <IconCopy size={16} />
              </Button>
            </Tooltip>
            <Tooltip label="Remove (Delete)">
              <Button variant="default" c="red.4" onClick={actions.remove} aria-label="Remove">
                <IconTrash size={16} />
              </Button>
            </Tooltip>
          </>
        )}
      </Group>
    </>
  );
}

/** What the catalogue says of the selected part, and where it is from. */
function About({ part }) {
  return (
    <Text size="xs" c="dimmed" mr={10} mb={6} style={{ overflowWrap: "anywhere" }}>
      {part.facts}. {part.source}
      {part.estimated && `. Estimated: ${part.estimated}`}
    </Text>
  );
}

function Inspector({ state, recipe }) {
  const { parts, selected, verdict, grid } = state;
  const part = carried(recipe, selected);
  const [group, key] = part
    ? [selected === "battery" ? "batteries" : "loads", part.part]
    : { frame: ["frames", recipe.frame], pair: ["pairs", recipe.pair] }[selected] ?? [];
  const about = group && parts[group].find((p) => p.key === key);
  return (
    <aside className="panel inspector" aria-label="Drone">
      <ScrollArea h="100%" type="auto" scrollbarSize={6}>
        {about && (
          <>
            <div className="group">{part?.name ?? about.name}</div>
            {part && <Carried part={part} selected={selected} verdict={verdict} grid={grid} />}
            <About part={about} />
          </>
        )}
        <div className="group">Drone</div>
        <dl className="numbers">
          {verdict.numbers.map(({ label, value, about: means }) => (
            <Tooltip key={label} label={means} multiline w={260} position="left" openDelay={250}>
              <div>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            </Tooltip>
          ))}
        </dl>
        <div className="group">What it weighs</div>
        {verdict.weights.map(({ ref, name, grams }, k) => (
          <div className="row" key={k} data-on={(ref === selected && ref !== "board") || undefined}>
            <button type="button" onClick={() => actions.select(ref === "board" ? null : ref)}>
              <span className="grow">{name}</span>
              <span className="grams">{grams.toFixed(0)} g</span>
            </button>
          </div>
        ))}
        <div className="group">Estimated, not measured</div>
        {verdict.estimated.map((text) => (
          <Text size="xs" c="dimmed" mr={10} mb={4} key={text}>{text}</Text>
        ))}
      </ScrollArea>
    </aside>
  );
}

// ---- what is wrong, and where to go ---------------------------------------------------------

function Status({ state, doc, act }) {
  const { verdict, error } = state;
  const problems = error ? [error] : verdict.problems;
  const notes = error ? [] : verdict.notes; // it flies all the same
  const kept = doc.path && !doc.dirty;
  const why = kept ? null : "Save the drone first";
  const go = (screen, label, Glyph, props) => (
    <Tooltip label={why ?? `${label} with this drone`}>
      <Button data-disabled={!kept || undefined} leftSection={<Glyph size={16} />} {...props}
        onClick={() => kept && act(screen)}>
        {label}
      </Button>
    </Tooltip>
  );
  return (
    <footer className="panel status">
      <div className="words" role="status">
        <ScrollArea.Autosize mah={38} type="auto">
          {problems.map((text) => (
            <Text size="sm" c="red.4" key={text} lh="18px">{text}</Text>
          ))}
          {!problems.length && (
            <Text size="sm" c="green.5" lh="18px">{kept ? "Ready to fly" : "Nothing wrong · save it to fly it"}</Text>
          )}
          {notes.map((text) => (
            <Text size="sm" c="dimmed" key={text} lh="18px">Note: {text}</Text>
          ))}
        </ScrollArea.Autosize>
      </div>
      {go("Course", "Fly", IconPlayerPlay, {})}
      {go("Training", "Train", IconWaveSine, { variant: "default" })}
    </footer>
  );
}

// ---- the screen ------------------------------------------------------------------------------

const LETTERS = {
  f: actions.flip,
  t: () => actions.view(true),
  r: () => actions.view(),
  Delete: actions.remove,
  Backspace: actions.remove,
  Escape: () => actions.select(null),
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
    const [n, e] = window.nave?.right() ?? [0, 1];
    // Up on the screen, seen from above: the right turned a quarter to the left.
    return () => actions.nudge(n * right + e * up, e * right - n * up);
  }
  return LETTERS[key] ?? null;
}

/** The drones to start from. */
function Starts({ parts, start }) {
  return parts.builds.map((build) => (
    <Menu.Item key={build.name} onClick={() => start(build)}>{build.name}</Menu.Item>
  ));
}

export default function Hangar({ state: app, act, setState }) {
  const state = useStore(hangar, (s) => s);
  const doc = app.documents?.drone;
  const { parts, verdict } = state;

  useEffect(() => {
    fetchParts();
  }, []);
  useEffect(() => {
    connect((text, dirty) => {
      act("dirty-drone", dirty);
      setState((old) => {
        const drone = old.documents.drone;
        return {
          ...old,
          inspection: null,
          documents: {
            ...old.documents,
            drone: { ...drone, text, dirty, original: drone.original ?? drone.text },
          },
        };
      });
    });
  });
  useEffect(() => {
    if (doc) open(doc);
  }, [doc?.text, doc?.path, doc?.dirty]);

  const save = async () => act("save-drone", await textNow());
  useEffect(() => {
    const key = (event) => {
      if (!hangar.get().h) return;
      const what = onKey(event, save);
      if (!what) return;
      event.preventDefault();
      document.activeElement?.blur?.();
      what();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });

  if (!doc || !parts) return null;
  const start = async (build) => act("new-drone", await textOf(build));
  if (state.broken || state.foreign) {
    return (
      <div className="desk">
        <Title className="head" order={4}>Hangar</Title>
        {state.broken ? (
          <Alert color="red" title={`${doc.name} cannot be shown`}>
            <Text size="sm" style={{ whiteSpace: "pre-wrap" }}>{state.broken}</Text>
          </Alert>
        ) : (
          <Text size="sm">
            {doc.name} was not built here: it has its numbers, but not the parts they come from.
            It flies and trains all the same.
          </Text>
        )}
        <div className="group">Build one, starting from</div>
        <Group gap={6}>
          {parts.builds.map((build) => (
            <Button key={build.name} variant="default" onClick={() => start(build)}>{build.name}</Button>
          ))}
        </Group>
        <Group gap={6} mt="xl">
          <Button variant="default" onClick={() => act("open-drone")}>Open a drone</Button>
          <Button variant="default" onClick={() => act("Builder")}>See it as text</Button>
        </Group>
      </div>
    );
  }
  if (!state.h || (!verdict && !state.error)) return <Loader m="xl" />;
  if (!verdict) return <Alert m="xl" color="red">{state.error}</Alert>;
  const { name, recipe } = drawn(state);
  return (
    <div className="editor hangar">
      <div className="stage">
        <HangarScene free={FREE} />
      </div>
      <header className="panel bar">
        <TextInput
          key={`${doc.path}${name}`}
          className="name"
          aria-label="Drone name"
          defaultValue={name}
          onBlur={(event) => {
            const text = event.target.value.trim();
            if (text) actions.rename(text);
            else event.target.value = name;
          }}
          onKeyDown={(event) => event.key === "Enter" && event.target.blur()}
        />
        <Menu>
          <Menu.Target>
            <Button variant="default" rightSection={<IconChevronDown size={14} />}>New</Button>
          </Menu.Target>
          <Menu.Dropdown>
            <Starts parts={parts} start={start} />
          </Menu.Dropdown>
        </Menu>
        <Button variant="default" onClick={() => act("open-drone")}>Open</Button>
        <Button onClick={save} title={doc.path}>Save{doc.dirty ? " *" : ""}</Button>
        <Icon label="Undo (Ctrl+Z)" disabled={!state.h.past.length} onClick={actions.undo}><IconArrowBackUp size={18} /></Icon>
        <Icon label="Redo (Ctrl+Y)" disabled={!state.h.future.length} onClick={actions.redo}><IconArrowForwardUp size={18} /></Icon>
        <Icon label="From above (T)" onClick={() => actions.view(true)}><IconMap2 size={18} /></Icon>
        <Icon label="The whole drone (R)" onClick={() => actions.view()}><IconFocus2 size={18} /></Icon>
        <Select
          w={104}
          aria-label="Grid"
          leftSection={<IconGridDots size={16} />}
          allowDeselect={false}
          data={GRIDS.map((g) => ({ value: String(g), label: g ? `${g} mm` : "Free" }))}
          value={String(state.grid)}
          onChange={(v) => actions.grid(Number(v))}
        />
        <Button variant="subtle" color="gray" px={8} onClick={() => act("Hangar keys")}>Keys</Button>
      </header>
      <Shop parts={parts} recipe={recipe} suits={verdict.suits} />
      <Inspector state={state} recipe={recipe} />
      <Status state={state} doc={doc} act={act} />
      {state.byHand.length > 0 && (
        <Alert className="hint" color="yellow" withCloseButton onClose={actions.quiet}>
          Not the parts' numbers in {state.byHand.join(", ")}: changed by hand, or from before
          the catalogue was corrected. It flies as it is; the next change here writes the parts' over it.
        </Alert>
      )}
    </div>
  );
}
