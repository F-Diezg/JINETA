// The panels over the scene (phase 18, Mantine): the bar with the transport
// and the sliders, the laps of the recording being played (a summary on top,
// the list below it scrolls: 64 drones fit), the training's charts, the keys.
// They read the engine's snapshot a few times a second (`useSnapshot`).

import {
  ActionIcon,
  Badge,
  Box,
  Group,
  Kbd,
  Loader,
  Paper,
  ScrollArea,
  Slider,
  Stack,
  Text,
  Title,
  Tooltip,
} from "@mantine/core";
import {
  IconBox,
  IconFocusCentered,
  IconMinus,
  IconRoute,
  IconPlayerPauseFilled,
  IconPlayerPlayFilled,
  IconPlayerSkipBackFilled,
  IconPlayerSkipForwardFilled,
  IconPlayerTrackNextFilled,
  IconPlayerTrackPrevFilled,
  IconPlus,
} from "@tabler/icons-react";
import { useEffect, useState } from "react";

import { COLORS, css } from "../theme.js";

const DOCKED = { background: "var(--over)", borderColor: "var(--line)" };
export const BAR = 52; // [px] the bar on top; the side panels start under it
export const FOOT = 34; // [px] the strip at the bottom
const REFRESH = 125; // [ms] between the panels' readings of the engine

/** The engine's snapshot, read again every REFRESH. */
export function useSnapshot(engine) {
  const [snapshot, setSnapshot] = useState(() => engine.snapshot());
  useEffect(() => {
    const timer = setInterval(() => setSnapshot(engine.snapshot()), REFRESH);
    return () => clearInterval(timer);
  }, [engine]);
  return snapshot;
}

/** A small round mark in a lap ending's colour. */
export function Dot({ state, size = 9 }) {
  const color = COLORS[state] ?? COLORS.timeout;
  return (
    <Box
      component="span"
      w={size}
      h={size}
      style={{ borderRadius: "50%", background: css(color), flex: "none", display: "inline-block" }}
    />
  );
}

function Button({ label, keys, onClick, children }) {
  return (
    <Tooltip label={`${label} (${keys})`} openDelay={400}>
      <ActionIcon variant="subtle" color="gray" size="lg" onClick={onClick} aria-label={label}>
        {children}
      </ActionIcon>
    </Tooltip>
  );
}

/** The bar on top: the name, the transport, the recording and the lap clock. */
export function TopBar({ snapshot, act, preview }) {
  return (
    <Paper id="top" radius={0} h={BAR} px="sm" style={{ ...DOCKED, borderBottom: "1px solid var(--line)" }}>
      <Group gap="lg" wrap="nowrap" h="100%">
        <Group gap={8} wrap="nowrap">
          <Title order={4}>Jineta</Title>
          <Badge variant="light">{preview ? "preview" : "run"}</Badge>
        </Group>
        {preview ? (
          <Group gap={2} wrap="nowrap">
            <Button label="collision spheres" keys="h" onClick={() => act("hitbox")}>
              <IconBox size={18} />
            </Button>
            <Button label="teacher's path" keys="t" onClick={() => act("plan")}>
              <IconRoute size={18} />
            </Button>
            <Button label="whole room" keys="r" onClick={() => act("room")}>
              <IconFocusCentered size={18} />
            </Button>
          </Group>
        ) : (
          <Transport snapshot={snapshot} act={act} />
        )}
      </Group>
    </Paper>
  );
}

function Transport({ snapshot, act }) {
  const { total, index, steps, t, duration, paused, speed } = snapshot;
  return (
    <>
      <Group gap={2} wrap="nowrap">
        <Button label="first recording" keys="Home" onClick={() => act("first")}>
          <IconPlayerSkipBackFilled size={18} />
        </Button>
        <Button label="previous recording" keys="←" onClick={() => act("previous")}>
          <IconPlayerTrackPrevFilled size={18} />
        </Button>
        <Button label={paused ? "play" : "pause"} keys="space" onClick={() => act("pause")}>
          {paused ? <IconPlayerPlayFilled size={20} /> : <IconPlayerPauseFilled size={20} />}
        </Button>
        <Button label="next recording" keys="→" onClick={() => act("next")}>
          <IconPlayerTrackNextFilled size={18} />
        </Button>
        <Button label="newest recording" keys="End" onClick={() => act("newest")}>
          <IconPlayerSkipForwardFilled size={18} />
        </Button>
        <Button label="slower" keys="k" onClick={() => act("slower")}>
          <IconMinus size={16} />
        </Button>
        <Badge variant="outline" color="gray" w={52} data-testid="speed">
          x{speed}
        </Badge>
        <Button label="faster" keys="l" onClick={() => act("faster")}>
          <IconPlus size={16} />
        </Button>
      </Group>
      <Stack gap={2} style={{ flex: 1, minWidth: 160 }}>
        <Text size="xs" c="dimmed">
          recording{" "}
          <b data-testid="recording-label">
            {total ? `${index + 1} / ${total} · ${Math.round(steps).toLocaleString("en")} steps` : "–"}
          </b>
        </Text>
        <Slider
          size="sm"
          min={0}
          max={Math.max(total - 1, 0)}
          step={1}
          value={index}
          label={null}
          onChange={(value) => act("goTo", value)}
          disabled={total < 2}
        />
      </Stack>
      <Stack gap={2} style={{ flex: 1, minWidth: 160 }}>
        <Text size="xs" c="dimmed">
          lap clock{" "}
          <b>
            {t.toFixed(2)} / {duration.toFixed(2)} s
          </b>
        </Text>
        <Slider
          size="sm"
          min={0}
          max={Math.max(duration, 0.01)}
          step={0.01}
          value={Math.min(t, Math.max(duration, 0.01))}
          label={null}
          onChange={(value) => act("seek", value)}
        />
      </Stack>
    </>
  );
}

/** The laps of the recording being played: the words, a summary of how they
 * ended, and every lap in a list that scrolls. */
export function LapPanel({ snapshot }) {
  const { lines, counts, meanTime, laps, loading, errors } = snapshot;
  return (
    <Paper
      id="hud"
      radius={0}
      p="sm"
      pos="fixed"
      left={0}
      top={BAR}
      bottom={FOOT}
      w={310}
      style={{ ...DOCKED, borderRight: "1px solid var(--line)", display: "flex", flexDirection: "column" }}
    >
      <Stack gap={2} mb="xs">
        {lines.map((line) => (
          <Text key={line} size="xs" ff="monospace" c="gray.3">
            {line}
          </Text>
        ))}
      </Stack>
      {counts.length > 0 && (
        <Group gap={6} mb="xs" data-testid="summary">
          {counts.map(({ state, n, words }) => (
            <Badge
              key={state}
              variant="light"
              color="gray"
              tt="none"
              leftSection={<Dot state={state} size={8} />}
              data-state={state}
              data-count={n}
            >
              {n} {words}
            </Badge>
          ))}
          {meanTime !== null && (
            <Badge variant="outline" color="green" tt="none">
              mean {meanTime.toFixed(2)} s
            </Badge>
          )}
        </Group>
      )}
      <ScrollArea style={{ flex: 1 }} type="auto" offsetScrollbars data-testid="lap-list">
        <Stack gap={0}>
          {laps.map((lap, k) => (
            <Group
              key={`${k}-${lap.label}`}
              gap={8}
              wrap="nowrap"
              py={3}
              px={6}
              data-lap={lap.state}
              style={{
                background: k === 0 ? "var(--field)" : undefined,
              }}
            >
              <Dot state={lap.state} />
              <Text size="xs" ff="monospace" style={{ flex: 1 }} truncate fw={k === 0 ? 700 : 400}>
                {lap.label}
              </Text>
              <Text size="xs" ff="monospace" c="dimmed">
                {lap.result}
              </Text>
            </Group>
          ))}
          {loading && (
            <Group gap={8} p={6}>
              <Loader size="xs" />
              <Text size="xs">loading the laps…</Text>
            </Group>
          )}
        </Stack>
      </ScrollArea>
      {errors.length > 0 && (
        <Text size="xs" c="red.4" mt="xs" style={{ whiteSpace: "pre-line" }}>
          {errors.join("\n")}
        </Text>
      )}
    </Paper>
  );
}

const PLAY_KEYS = [
  ["space", "pause"],
  ["← →", "recording"],
  ["Home End", "first / newest"],
  ["k l", "slower / faster"],
  ["c", "next course"],
];
const VIEW_KEYS = [
  ["g", "follow the drone"],
  ["h", "collision spheres"],
  ["t", "the teacher's path"],
  ["r", "whole room"],
  ["p", "panels"],
];

export function Help({ preview }) {
  const keysShown = preview ? VIEW_KEYS : [...PLAY_KEYS, ...VIEW_KEYS];
  return (
    <Group
      id="help"
      gap="xs"
      pos="fixed"
      bottom={0}
      left={0}
      right={0}
      h={FOOT}
      px="sm"
      wrap="nowrap"
      style={{ ...DOCKED, borderTop: "1px solid var(--line)", overflow: "hidden", whiteSpace: "nowrap" }}
    >
      {keysShown.map(([keys, words]) => (
        <Group key={keys} gap={4} wrap="nowrap">
          {keys.split(" ").map((key) => (
            <Kbd key={key} size="xs">
              {key}
            </Kbd>
          ))}
          <Text size="xs" c="dimmed">
            {words}
          </Text>
        </Group>
      ))}
      <Text size="xs" c="dimmed">
        mouse: turn, right: move, wheel: zoom
      </Text>
    </Group>
  );
}

export function Waiting() {
  return (
    <Paper
      withBorder
      px="lg"
      py="md"
      pos="fixed"
      top="45%"
      left="50%"
      style={{ ...DOCKED, transform: "translate(-50%, -50%)" }}
    >
      <Group gap="sm">
        <Loader size="sm" />
        <Text>Waiting for the first recording…</Text>
      </Group>
    </Paper>
  );
}
