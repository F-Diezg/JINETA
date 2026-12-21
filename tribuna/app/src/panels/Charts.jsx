// The training's charts (phase 13, drawn with Recharts in phase 18): how the
// episodes of each update ended, and the lap time, against the steps run; a
// dot for every recording, a dashed line at the one being played. A click on
// a chart plays the recording nearest there. Only what can be averaged is
// charted (shares of endings, mean lap times); trajectories never are.

import { Paper, Text } from "@mantine/core";
import { useMemo } from "react";
import {
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { progress } from "../playback.js";
import { COLORS, css } from "../theme.js";
import { Dot } from "./Panels.jsx";

const NAMES = {
  finished: "finished",
  crashed: "crashed",
  overran: "crashed after the finish",
  timeout: "out of time",
  meanLap: "lap time (mean)",
  recordedFinished: "recorded laps finished",
  recordedLap: "recorded first lap [s]",
};
const AXIS = { fontSize: 10, fill: "#8b96a8", fontFamily: "Cascadia Mono, Consolas, monospace" };

/** Steps as the axis writes them: 600k, 1.2M. */
export function short(steps) {
  if (steps >= 1e6) return `${+(steps / 1e6).toFixed(1)}M`;
  if (steps >= 1e3) return `${+(steps / 1e3).toFixed(0)}k`;
  return `${+steps.toPrecision(6)}`;
}

/** The rows the charts draw: the log's updates and the recordings, on one
 * axis of steps (each row has the fields of what it is). */
export function chartRows(log, entries, positions, course) {
  const rows = [];
  if (log) {
    log.steps.forEach((steps, i) => {
      rows.push({
        steps,
        finished: log.finished[i],
        crashed: log.crashed[i],
        overran: log.crashed_after_finish?.[i] ?? null,
        timeout: log.timeout[i],
        meanLap: Number.isFinite(log.mean_lap_time[i]) ? log.mean_lap_time[i] : null,
      });
    });
  }
  for (const point of progress(entries, positions, course)) {
    rows.push({
      steps: point.steps,
      recording: point.index,
      recordedFinished: point.finished,
      recordedLap: point.firstLapTime,
    });
  }
  return rows.sort((a, b) => a.steps - b.steps);
}

function Chart({ rows, now, height, domainY, lines, dots, onPick, testId }) {
  return (
    <div style={{ height, cursor: "pointer" }} data-testid={testId}>
      <ResponsiveContainer width="100%" height="100%">
        {/* A quick click needs the pointer's step even when the next
            animation frame is still busy drawing the swarm. */}
        <ComposedChart
          throttledEvents={[]}
          data={rows}
          margin={{ top: 6, right: 8, bottom: 0, left: 0 }}
          onClick={(state) => {
            if (state && state.activeLabel !== undefined) onPick(Number(state.activeLabel));
          }}
        >
          <CartesianGrid stroke="rgba(255,255,255,0.07)" vertical={false} />
          <XAxis
            dataKey="steps"
            type="number"
            domain={[0, "dataMax"]}
            tickFormatter={short}
            tick={AXIS}
            stroke="#3a4454"
          />
          <YAxis domain={domainY} tick={AXIS} stroke="#3a4454" width={34} />
          {/* Hovering shows the numbers there; Recharts says which point a
              click is nearest only to a chart with a tooltip. */}
          <Tooltip
            isAnimationActive={false}
            cursor={{ stroke: "rgba(255,255,255,0.25)" }}
            labelFormatter={(steps) => `${Math.round(steps).toLocaleString("en")} steps`}
            formatter={(value, name) => [Number(value).toFixed(2), NAMES[name] ?? name]}
            contentStyle={{
              background: "rgba(14, 19, 27, 0.95)",
              border: "1px solid #2c3442",
              borderRadius: 8,
              fontSize: 11,
            }}
          />
          {lines.map(({ key, color }) => (
            <Line
              key={key}
              dataKey={key}
              stroke={css(color)}
              strokeWidth={1.8}
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
          ))}
          {dots && (
            <Scatter dataKey={dots} fill="#ffffff" isAnimationActive={false} shape="circle" />
          )}
          {now !== null && (
            <ReferenceLine x={now} stroke="rgba(255,255,255,0.75)" strokeDasharray="4 4" />
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}

function Key({ items }) {
  return (
    <Text size="xs" c="dimmed" component="span" style={{ display: "inline-flex", gap: 8, flexWrap: "wrap" }}>
      {items.map(([state, words]) => (
        <span key={words} style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
          <Dot state={state} size={8} />
          {words}
        </span>
      ))}
    </Text>
  );
}

export default function Charts({ feed, snapshot, onPick }) {
  const { version, index, course } = snapshot;
  const rows = useMemo(
    () => chartRows(feed.log, feed.player.entries, feed.positions, course),
    // `version` goes up whenever the recordings or the log change.
    [feed, version, course],
  );
  const now = feed.player.entries.length
    ? (feed.positions[index] ?? feed.player.entries[index].steps)
    : null;
  const pick = (steps) => {
    let best = null;
    for (const row of rows) {
      if (row.recording === undefined) continue;
      if (best === null || Math.abs(row.steps - steps) < Math.abs(best.steps - steps)) best = row;
    }
    if (best) onPick(best.recording);
  };
  const times = rows.flatMap((r) => [r.meanLap, r.recordedLap]).filter(Number.isFinite);
  const top = times.length ? Math.ceil(Math.max(...times) * 1.15) : 10;
  return (
    <Paper
      id="charts"
      withBorder
      shadow="md"
      p="sm"
      pos="fixed"
      right={12}
      top={84}
      w={400}
      style={{ backdropFilter: "blur(10px)", background: "rgba(14, 19, 27, 0.82)" }}
    >
      <Text size="xs" fw={600}>
        how the episodes of each update ended
      </Text>
      <Key
        items={[
          ["finished", "finished"],
          ["crashed", "crashed"],
          ["overran", "of them, after the finish"],
          ["timeout", "out of time"],
          ["standing", "recorded laps"],
        ]}
      />
      <Chart
        testId="chart-endings"
        rows={rows}
        now={now}
        height={150}
        domainY={[0, 1]}
        lines={[
          { key: "timeout", color: COLORS.timeout },
          { key: "crashed", color: COLORS.crashed },
          { key: "overran", color: COLORS.overran },
          { key: "finished", color: COLORS.finished },
        ]}
        dots="recordedFinished"
        onPick={pick}
      />
      <Text size="xs" fw={600} mt="sm">
        lap time [s]
      </Text>
      <Key
        items={[
          ["flying", "training (mean)"],
          ["standing", "recorded (first lap)"],
        ]}
      />
      <Chart
        testId="chart-times"
        rows={rows}
        now={now}
        height={150}
        domainY={[0, top]}
        lines={[{ key: "meanLap", color: COLORS.flying }]}
        dots="recordedLap"
        onPick={pick}
      />
      <Text size="xs" c="dimmed" mt={4}>
        steps run · click a chart to play the recording there
      </Text>
    </Paper>
  );
}
