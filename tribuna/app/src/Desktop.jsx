import { AppShell, Button, Group, Modal, NavLink, Stack, Text, Title } from "@mantine/core";
import { IconBook, IconChevronRight, IconDrone, IconFileCode, IconFolder, IconHome,
  IconPlayerPlay, IconRoute, IconStack2, IconWaveSine } from "@tabler/icons-react";
import { useEffect, useRef, useState } from "react";
import Training, { defaults } from "./Training.jsx";
import Builder from "./Builder.jsx";
import App from "./App.jsx";
import CourseEditor, { KEYS } from "./editor/CourseEditor.jsx";
import { view } from "./store.js";
import "./desktop.css";

const screens = { Home: IconHome, Course: IconStack2, Builder: IconFileCode, Preview: IconRoute,
  Training: IconWaveSine, Run: IconPlayerPlay };
const help = {
  Guide: "Start in Course: take gates and obstacles from the palette, put them in the room and press Fly to see the teacher try it. Builder has the same course, and the drone, as text. Save your changes, then check the pair and inspect the planned path in Preview. In Training, choose a budget and start a run. Open the run to watch laps and compare the final policy with the teacher.",
  Controls: "Drag to orbit · Scroll to zoom · R to frame the room · G to follow · H for collision spheres · T for the plan · P for panels. In Run, press Space to pause, arrows to change recording, C for the next course, K or L to change speed, Home or End to jump.",
  "Course keys": KEYS.replaceAll(" · ", "\n"),
  About: "Jineta · Indoor drone simulator\nBuild courses, train a policy and replay flights locally.\n© 2026 F-Diezg · MIT",
};
const current = () => Object.keys(screens).find(k => "#/" + k.toLowerCase() === location.hash) || "Home";
function navigate(name) {
  location.hash = "/" + name.toLowerCase();
}

function Home({ state, act }) {
  return <Stack gap="xl">
    <section className="hangar">
      <svg viewBox="0 0 360 200" aria-hidden="true">
        <path d="M12 142 C70 144 64 46 132 46 S186 160 249 148 S265 40 347 42"
          fill="none" stroke="#f5f1d6" strokeWidth="2" strokeDasharray="5 6" />
        {[[65,103,30],[135,46,-7],[223,147,-15],[291,83,27]].map(([x,y,a]) =>
          <g key={x} transform={"translate("+x+" "+y+") rotate("+a+") skewY(-21)"}>
            <rect x="-14" y="-25" width="31" height="50" fill="#ff9f1c15" stroke="#ff9f1c" strokeWidth="4"/>
          </g>)}
        <circle cx="12" cy="142" r="6" fill="#4fb3ff"/><circle cx="347" cy="42" r="6" fill="#3ddc84"/>
      </svg>
      <div className="eyebrow">INDOOR FLIGHT LAB</div>
      <Title order={1} size={34} mt="xs">Plan your next flight</Title>
      <Text c="gray.4" mt="xs">Build a course and see a drone fly it.</Text>
      <Group mt="xl"><Button onClick={() => act("Course")}>Build a course</Button>
        <Button variant="default" onClick={() => act("Builder")}>Open Builder</Button>
        <Button variant="default" onClick={() => act("open")}>Open run</Button></Group>
    </section>
    <div><Group justify="space-between" mb="md"><Title order={3}>Recent files</Title>
      <Button variant="subtle" color="gray" leftSection={<IconFolder size={17}/>}
        title={state.root} onClick={() => act("workspace")}>Choose workspace</Button></Group>
      {state.recent?.length ? state.recent.map((file,i) =>
        <NavLink key={i} label={file.name} description={file.kind + (file.exists ? "" : " · missing")}
          rightSection={<IconChevronRight size={16}/>} onClick={() => act("recent", i)}/>)
        : <Text className="sheet" c="dimmed">Courses, drones and runs you open will appear here.</Text>}
      <Text mt="md" size="xs" c="dimmed">{state.root}</Text>
    </div>
  </Stack>;
}

// Menus and buttons take the same route through Python. Queue native dialogs.
export default function Desktop() {
  const [screen,setScreen] = useState(current);
  const [state,setState] = useState({});
  const [dialog,setDialog] = useState(null);
  const queue = useRef(Promise.resolve());
  function act(action, arg = null) {
    if (action==="start") arg=state.settings??defaults;
    if (screens[action]) return navigate(action);
    if (help[action]) return setDialog([action,help[action]]);
    queue.current = queue.current.then(async () => {
      const result = await window.pywebview.api.call(action === "Licences" ? "licences" : action, arg);
      if (result.error) return setDialog(["Cannot complete action", result.error]);
      setState(old => {
        const next={ ...old,...result };
        if (result.document) {
          next.kind=result.document.kind;
          next.documents={...old.documents,[next.kind]:result.document};
        }
        return next;
      });
      if (result.text) setDialog([action, result.text]);
      // Course and Builder show the same pair: a file opened from one stays
      // there (a new drone is text to write: Builder).
      const doc=result.document;
      const stay=doc && ["Course","Builder"].includes(current()) &&
        (doc.kind==="course" || doc.path);
      if (result.screen && !stay) navigate(result.screen);
    }).catch(error => setDialog(["Desktop connection", String(error)]));
    return queue.current;
  }
  const command = useRef(act);
  command.current = act;
  useEffect(() => {
    const menu = event => command.current(event.detail);
    const change = () => setScreen(current());
    const ready = () => command.current("state");
    if (window.pywebview?.api) ready();
    window.addEventListener("pywebviewready",ready);
    window.addEventListener("jineta",menu);
    window.addEventListener("hashchange",change);
    return () => {
      window.removeEventListener("pywebviewready",ready);
      window.removeEventListener("jineta",menu);
      window.removeEventListener("hashchange",change);
    };
  },[]);
  useEffect(()=>{
    if(!state.job?.active) return;
    let cancelled=false, timer;
    function poll() {
      command.current("status").finally(()=>{
        if(!cancelled) timer=setTimeout(poll,750);
      });
    }
    timer=setTimeout(poll,500);
    return ()=>{cancelled=true; clearTimeout(timer);};
  },[state.job?.active]);
  const props = { state, act, setState };
  return <>
    <Modal opened={!!dialog} onClose={() => setDialog(null)} title={dialog?.[0]} size="lg"
      closeButtonProps={{"aria-label":"Close"}}>
      <Text style={{whiteSpace:"pre-wrap",overflowWrap:"anywhere"}}>{dialog?.[1]}</Text>
    </Modal>
    {screen === state.view ? <Viewer key={state.revision} {...props}/> :
    <AppShell navbar={{ width:190, breakpoint:0 }} className="desktop">
      <AppShell.Navbar p="md" bg="#101620">
        <Group mb={36} mt="xs" gap="xs"><IconDrone color="#ff9f1c" size={30}/><Title order={2}>Jineta</Title></Group>
        {Object.entries(screens).map(([name,Icon]) => <NavLink key={name}
          active={screen===name} label={name} leftSection={<Icon size={20}/>} onClick={() => act(name)}/>)}
        <NavLink mt="auto" leftSection={<IconBook size={20}/>} label="Guide" onClick={() => act("Guide")}/>
      </AppShell.Navbar>
      <AppShell.Main>{screen==="Course" ? <CourseEditor {...props}/> : <div className="desk">
        <Title mb="xl" order={2}>{screen}</Title>
        {screen==="Training" && <Training {...props}/>}
        {screen==="Builder" && <Builder {...props}/>}
        {screen==="Home" && <Home {...props}/>}
        {screen==="Run" && <Button onClick={() => act("open")}>Open run</Button>}
        {screen==="Preview" && <Button onClick={() => act("preview")}>Preview course</Button>}
      </div>}</AppShell.Main>
    </AppShell>}
  </>;
}

function Viewer({ act,state }) {
  useEffect(() => () => {
    view.set({ course:null, panels:true, charts:false, follow:false, hitbox:false, plan:true });
  },[]);
  return <>
    <App desktop/>
    <Group className="viewer-links" gap={4}>
      <Button variant="default" size="xs" onClick={() => act("Home")}>Home</Button>
      <Button variant="default" size="xs" onClick={() => act("Builder")}>Builder</Button>
      <Button variant="default" size="xs" onClick={() => act("Training")}>Training</Button>
      <Button variant="default" size="xs" onClick={()=>act("Controls")}>Keys</Button>
      {state.job?.active && <Text size="xs" c="orange" bg="#101620" p={5}>
        {state.job.stage==="ppo" ? "PPO "+state.job.updates+"/"+state.job.total_updates : state.job.stage}
      </Text>}
      {state.view==="Run" && state.hasRun &&
        <Button variant="default" size="xs" onClick={()=>act("report","opened")}>Report</Button>}
    </Group>
  </>;
}
