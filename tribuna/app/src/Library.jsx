// The library's screen (phase 23): the real drones that come with Jineta, up to three
// side by side. Every number comes from Python with its origin (taller/library.py);
// the page only puts them in columns.

import { Alert, Button, Group, Modal, Text, Title, Tooltip } from "@mantine/core";
import { useEffect, useState } from "react";

import { createStore, useStore } from "./store.js";

// Kept while other screens are seen.
const shelf = createStore({ drones: null, most: 3, chosen: [], error: null });

async function fetchDrones() {
  if (shelf.get().drones) return;
  const reply = await window.pywebview.api.call("library:list", null);
  if (reply.error) return shelf.set({ error: reply.error });
  shelf.set({ ...reply, error: null, chosen: reply.drones.slice(0, reply.most).map((d) => d.key) });
}

/** Take a drone in or out of the comparison: one stays at least; one too many takes
 * the place of the one chosen first. */
export function toggled(chosen, key, most) {
  if (chosen.includes(key)) return chosen.length > 1 ? chosen.filter((k) => k !== key) : chosen;
  return [...chosen, key].slice(-most);
}

function Sources({ drone, close }) {
  return (
    <Modal opened={!!drone} onClose={close} size="lg" title={drone && `${drone.name}: where its numbers come from`}
      closeButtonProps={{ "aria-label": "Close" }}>
      {drone && (
        <>
          <Text size="sm" mb="sm" style={{ overflowWrap: "anywhere", userSelect: "text" }}>{drone.page}</Text>
          {drone.sources.map(({ section, text }) => (
            <div key={section}>
              <Title order={6} tt="capitalize">{section}</Title>
              <Text size="sm" c="gray.4" mb="sm" style={{ overflowWrap: "anywhere", userSelect: "text" }}>{text}</Text>
            </div>
          ))}
        </>
      )}
    </Modal>
  );
}

export default function Library({ state: app, act }) {
  const { drones, chosen, most, error } = useStore(shelf, (s) => s);
  const [asked, setAsked] = useState(null);
  useEffect(() => {
    fetchDrones();
  }, []);
  if (error) return <Alert color="red">{error}</Alert>;
  if (!drones) return null;
  const doc = app.documents?.drone;
  const inUse = (drone) => doc?.sample && !doc.dirty && doc.name === `${drone.key}.yaml`;
  const shown = chosen.map((key) => drones.find((d) => d.key === key));
  // `go`: on to the screen where it is seen, the hangar or Builder.
  const take = (drone, go = false) => act("library-drone", { key: drone.key, go });
  return (
    <div className="library">
      <section aria-label="Drones">
        <div className="group" style={{ marginTop: 0 }}>Up to {most} to compare</div>
        {drones.map((drone) => (
          <button key={drone.key} type="button" className="item" aria-pressed={chosen.includes(drone.key)}
            data-on={chosen.includes(drone.key) || undefined}
            onClick={() => shelf.set({ chosen: toggled(chosen, drone.key, most) })}>
            {drone.name}
            <span>{drone.use}{inUse(drone) && " · in use"}</span>
          </button>
        ))}
      </section>
      <section aria-label="Comparison">
        <table>
          <colgroup><col />{shown.map((d) => <col key={d.key} />)}</colgroup>
          <thead>
            <tr><td />{shown.map((d) => <th key={d.key} scope="col">{d.name}</th>)}</tr>
          </thead>
          <tbody>
            <tr>
              <td />
              {shown.map((d) => (
                <td key={d.key}>
                  <Group gap={4} justify="flex-end">
                    <Button disabled={inUse(d)} aria-label={`Use the ${d.name}`} onClick={() => take(d)}>
                      {inUse(d) ? "In use" : "Use"}
                    </Button>
                    <Button variant="default" aria-label={`Open the ${d.name}`}
                      onClick={() => take(d, true)}>
                      {d.hangar ? "As text" : "Hangar"}
                    </Button>
                    <Button variant="subtle" color="gray" px={6} aria-label={`Sources of the ${d.name}`}
                      onClick={() => setAsked(d)}>Sources</Button>
                  </Group>
                </td>
              ))}
            </tr>
            {shown[0].rows.map(({ about }, i) => (
              <tr key={i}>
                <Tooltip label={about} multiline w={260} position="right" openDelay={250}>
                  <th scope="row">{shown[0].rows[i].label}</th>
                </Tooltip>
                {shown.map((d) => (
                  <td key={d.key}>
                    {d.rows[i].value}
                    <span className="origin" data-origin={d.rows[i].origin}>{d.rows[i].origin}</span>
                  </td>
                ))}
              </tr>
            ))}
            <tr>
              <th scope="row">Worth knowing</th>
              {shown.map((d) => <td key={d.key} className="words">{d.note}</td>)}
            </tr>
            <tr>
              <th scope="row">In the hangar</th>
              {shown.map((d) => (
                <td key={d.key} className="words">{d.hangar ? `Not there: ${d.hangar}` : "Made of its parts"}</td>
              ))}
            </tr>
          </tbody>
        </table>
      </section>
      <Sources drone={asked} close={() => setAsked(null)} />
    </div>
  );
}
